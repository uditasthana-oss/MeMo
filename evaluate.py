"""Resumable evaluation suite for MeMo (Sec. 5, App. I, App. J.2 Table 16).

Modes:
  - none              Closed-book baseline (no context, App. I)
  - bm25              Lexical retrieval with adaptive top-k backoff from k=9 down (Sec. 5)
  - gold              Perfect Retrieval oracle using item["sources"] (App. I)
  - memo              Full 3-stage structured protocol (Sec. 4.4)
  - memo_single_turn  Single-turn MeMo ablation (App. J.2)
  - memo_unstructured Unstructured multi-turn MeMo ablation (App. J.2)

Uses a SEPARATE `judge` model config with the paper's 6-step GEval binary rubric
(supports single or multi-answer reference lists, and optional DeepEval adapter).

Examples:
    python evaluate.py --config configs/gpu_single.json
    python evaluate.py --config configs/gpu_single.json --modes memo --checkpoint checkpoints/memory/epoch-2
    python evaluate.py --config configs/gpu_single.json --runs 3
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

from config import Config
from data_conversion import read_chunks
from infer import MeMo, render_prompt
from llm import LLM, extract_json_value

VALID_MODES = ("none", "bm25", "gold", "memo", "memo_single_turn", "memo_unstructured")


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.texts = texts
        self.k1 = k1
        self.b = b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.average = (sum(self.lengths) / len(self.docs)) if self.docs else 1.0
        self.df = Counter(w for d in self.docs for w in d)

    def search(self, query: str, k: int = 9) -> list[str]:
        q_terms = set(tokenize(query))
        n_docs = len(self.docs)

        def score(i: int) -> float:
            doc = self.docs[i]
            total = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * self.lengths[i] / self.average)
            for w in q_terms:
                if w in doc:
                    idf = math.log(1.0 + (n_docs - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    total += idf * doc[w] * (self.k1 + 1.0) / (doc[w] + norm)
            return total

        ranked = sorted(range(n_docs), key=score, reverse=True)[:k]
        return [self.texts[i] for i in ranked]


def fit_passages_with_backoff(passages: list[str], max_words: int) -> tuple[str, int]:
    """Adaptive backoff (paper Sec. 5): drop trailing passages until context fits."""
    kept = list(passages)
    while kept:
        joined = "\n\n".join(kept)
        if len(joined.split()) <= max_words:
            return joined, len(kept)
        kept.pop()
    if passages:
        # Even the single top passage exceeds max_words: trim it cleanly.
        trimmed = " ".join(passages[0].split()[:max_words])
        return trimmed, 1
    return "", 0


def answer_with_context(executive: LLM, question: str, passages: list[str], max_words: int, temp: float) -> tuple[str, int]:
    context, k_used = fit_passages_with_backoff(passages, max_words)
    prompt = f"CONTEXT:\n{context}\n\n" if context else ""
    prompt += f"Answer briefly and accurately.\nQUESTION: {question}"
    return executive.generate([prompt], temperature=temp)[0], k_used


def format_expected(reference: Any) -> tuple[str, str]:
    if isinstance(reference, list):
        formatted = "\n".join(f"Answer {i + 1}: {a}" for i, a in enumerate(reference))
        return formatted, "ANY ONE of the reference answers"
    return str(reference), "the expected output"


def judge_answer(judge_llm: LLM, config: Config, item: dict[str, Any], actual: str) -> tuple[int, str]:
    """Grade factual correctness with paper's 6-step GEval binary rubric (0 or 1)."""
    reference = item["answer"]
    expected_str, match_target = format_expected(reference)

    if config.judge.backend == "deepeval":
        try:
            from deepeval.metrics import GEval
            from deepeval.models import DeepEvalBaseLLM
            from deepeval.test_case import LLMTestCase, LLMTestCaseParams
        except ImportError as exc:
            raise SystemExit(
                "judge.backend='deepeval' requires `deepeval` to be installed. "
                "Install it or set judge.backend='api'."
            ) from exc

        class _Adapter(DeepEvalBaseLLM):
            def load_model(self):
                return judge_llm
            def generate(self, prompt: str) -> str:
                return judge_llm.generate([prompt], temperature=0.0)[0]
            async def a_generate(self, prompt: str) -> str:
                return self.generate(prompt)
            def get_model_name(self) -> str:
                return config.judge.name

        metric = GEval(
            name="Correctness",
            criteria="Determine whether the actual output is factually correct based on the expected output.",
            evaluation_steps=[
                "Treat fuller or more complete forms of the expected answer as correct when the core answer is unambiguous.",
                "Ignore capitalization, punctuation, articles, or minor grammatical differences.",
                "Verify essential qualifiers (rank, category, year, suffix) are present; otherwise score 0.",
                "Direct contradictions score 0; non-contradictory extra context is acceptable.",
                "Score 1 if factually consistent with expected output (or any reference answer); 0 otherwise.",
                "Full sentences and short phrases are both acceptable.",
            ],
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
            model=_Adapter(),
            strict_mode=True,
        )
        tc = LLMTestCase(input=item["question"], actual_output=actual, expected_output=expected_str)
        metric.measure(tc)
        return (1 if (metric.score or 0.0) >= 1.0 else 0), str(metric.reason or "")

    # Direct OpenAI-compatible / local API call using the identical 6-step rubric
    prompt = render_prompt(
        config.executive.prompt_dir,
        "judge_geval",
        {
            "question": item["question"],
            "expected": expected_str,
            "actual": actual,
            "match_target": match_target,
        },
    )
    raw = judge_llm.generate([prompt], temperature=config.judge.temperature, max_new_tokens=config.judge.max_new_tokens)[0]
    parsed = extract_json_value(raw, dict)
    if isinstance(parsed, dict) and "score" in parsed:
        try:
            score = 1 if int(parsed["score"]) >= 1 else 0
        except (TypeError, ValueError):
            score = 0
        return score, str(parsed.get("reason", ""))
    # Fallback regex extraction (matching ref repo deepeval_utils.py)
    m = re.search(r'"?score"?\s*:\s*([01])', raw, re.IGNORECASE)
    if m:
        return int(m.group(1)), raw[:300]
    return 0, f"Unparseable judge output: {raw[:300]}"


def load_questions(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise SystemExit(f"Questions file not found: {path}")
    items = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not items:
        raise SystemExit(f"Questions file is empty: {path}")
    return items


def run_eval(
    config: Config,
    questions_path: Path | None = None,
    modes: list[str] | None = None,
    checkpoint: str | None = None,
    num_runs: int | None = None,
    output_dir: Path | None = None,
    executive_llm: LLM | None = None,
    memory_llm: LLM | None = None,
    judge_llm: LLM | None = None,
) -> dict[str, Any]:
    ec = config.eval
    q_path = questions_path or Path(ec.questions_file)
    active_modes = list(modes or ec.modes)
    for m in active_modes:
        if m not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{m}'. Choose from {VALID_MODES}.")
    runs = max(1, num_runs if num_runs is not None else ec.num_runs)
    out_dir = output_dir or Path(ec.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_file = out_dir / "results.jsonl"
    traces_file = out_dir / "traces.jsonl"

    items = load_questions(q_path)
    raw_root = Path(config.generator.input_dir)
    if "gold" in active_modes:
        missing = []
        for idx, item in enumerate(items, 1):
            for s in item.get("sources", []):
                if not (raw_root / s).exists():
                    missing.append((idx, str(raw_root / s)))
        if missing:
            raise SystemExit(f"Missing gold source file(s): {missing[:5]}")

    if config.judge.name == config.executive.name and config.judge.api_base == config.executive.api_base:
        print(
            "WARNING: judge and executive point to the same model/endpoint. "
            "For unbiased evaluation (paper Sec. 5), configure a separate judge model."
        )

    exec_llm = executive_llm if executive_llm is not None else LLM(config.executive)
    jdg_llm = judge_llm if judge_llm is not None else LLM(config.judge)

    bm25_index = None
    if "bm25" in active_modes:
        bm25_cfg = replace(
            config.generator,
            chunk_words=ec.bm25_chunk_words,
            overlap_words=ec.bm25_overlap_words,
        )
        bm25_index = BM25([c["text"] for c in read_chunks(bm25_cfg, limit=None)])

    memo = None
    if any(m.startswith("memo") for m in active_modes):
        memo = MeMo(config, checkpoint=checkpoint, executive_llm=exec_llm, memory_llm=memory_llm)

    # Load prior results for resumption
    completed: dict[tuple[int, str, int], dict[str, Any]] = {}
    if results_file.exists():
        for line in results_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                completed[(r["run"], r["mode"], r["question_idx"])] = r

    mode_to_proto = {
        "memo": "structured",
        "memo_single_turn": "single_turn",
        "memo_unstructured": "unstructured",
    }

    all_rows: list[dict[str, Any]] = []
    with results_file.open("a", encoding="utf-8") as rf, traces_file.open("a", encoding="utf-8") as tf:
        for run_idx in range(1, runs + 1):
            for q_idx, item in enumerate(items, 1):
                q = item["question"]
                for mode in active_modes:
                    key = (run_idx, mode, q_idx)
                    if key in completed:
                        all_rows.append(completed[key])
                        continue
                    print(f"[eval] run {run_idx}/{runs} q {q_idx}/{len(items)} mode={mode}")
                    k_used = None
                    if mode == "none":
                        ans, k_used = answer_with_context(exec_llm, q, [], ec.max_context_words, ec.answer_temperature)
                    elif mode == "bm25":
                        passages = bm25_index.search(q, k=ec.bm25_top_k)
                        ans, k_used = answer_with_context(exec_llm, q, passages, ec.max_context_words, ec.answer_temperature)
                    elif mode == "gold":
                        passages = [(raw_root / s).read_text(encoding="utf-8") for s in item.get("sources", [])]
                        ans, k_used = answer_with_context(exec_llm, q, passages, ec.max_context_words, ec.answer_temperature)
                    else:
                        ans, trace = memo.answer(q, protocol=mode_to_proto[mode])
                        tf.write(json.dumps({"run": run_idx, "mode": mode, "question_idx": q_idx, "trace": trace}, ensure_ascii=False) + "\n")
                        tf.flush()

                    score, reason = judge_answer(jdg_llm, config, item, ans)
                    rec = {
                        "run": run_idx,
                        "mode": mode,
                        "question_idx": q_idx,
                        "question": q,
                        "reference": item["answer"],
                        "answer": ans,
                        "score": score,
                        "reason": reason,
                        "k_used": k_used,
                    }
                    rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    rf.flush()
                    completed[key] = rec
                    all_rows.append(rec)

    # Aggregate mean ± std across runs
    per_mode_run: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for r in all_rows:
        per_mode_run[r["mode"]][r["run"]].append(int(r["score"]))

    summary: dict[str, Any] = {"num_questions": len(items), "num_runs": runs, "modes": {}}
    for mode in active_modes:
        run_accs = [
            sum(per_mode_run[mode][ri]) / max(1, len(per_mode_run[mode][ri]))
            for ri in range(1, runs + 1)
            if per_mode_run[mode].get(ri)
        ]
        mean_acc = statistics.mean(run_accs) if run_accs else 0.0
        std_acc = statistics.stdev(run_accs) if len(run_accs) > 1 else 0.0
        summary["modes"][mode] = {
            "mean_accuracy": round(mean_acc, 6),
            "std_accuracy": round(std_acc, 6),
            "per_run_accuracy": [round(a, 6) for a in run_accs],
        }
        print(f"{mode:18s} {mean_acc * 100:6.2f}% ± {std_acc * 100:5.2f}% (runs={len(run_accs)})")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    config.save(out_dir / "eval_config.json")
    print(f"[eval] Details: {results_file} | Summary: {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="Path to JSON config file")
    parser.add_argument("--questions", type=Path, default=None, help="Override eval questions JSONL")
    parser.add_argument("--modes", nargs="+", choices=VALID_MODES, default=None)
    parser.add_argument("--checkpoint", type=str, default=None, help="Override Memory checkpoint path")
    parser.add_argument("--runs", type=int, default=None, help="Override number of runs")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output directory")
    args = parser.parse_args()

    config = Config.load(args.config)
    run_eval(
        config,
        questions_path=args.questions,
        modes=args.modes,
        checkpoint=args.checkpoint,
        num_runs=args.runs,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
