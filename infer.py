"""MeMo inference protocols (Sec. 4.4, App. J.1 Table 14-15, App. J.2 Table 16).

Protocols:
  - structured (default): 3-stage Grounding -> Entity Identification -> Answer Seeking + Synthesis
    with all Table 15 helpers (IDK streak tracker, dead-end tracker, deterministic
    best-candidate selector, entity pivot correction marking replacement unconfirmed).
  - unstructured: App. J.2 naive multi-turn loop baseline.
  - single_turn: App. J.2 single-turn decomposition + synthesis baseline.

Examples:
    python infer.py --config configs/gpu_single.json "Who is Linda to Earl?"
    python infer.py --config configs/gpu_single.json --questions data/eval/questions.jsonl
    python infer.py --config configs/gpu_single.json --protocol unstructured "..."
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from config import Config
from llm import LLM, extract_json_value, is_idk


# ---------------------------------------------------------------------------
# Template & state helpers (paper App. J.1 Table 15 & ref repo)
# ---------------------------------------------------------------------------

def render_prompt(prompt_dir: str | Path, name: str, mapping: dict[str, str]) -> str:
    path = Path(prompt_dir) / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing executive prompt template: {path}")
    text = path.read_text(encoding="utf-8")
    for k, v in mapping.items():
        text = text.replace("{" + k + "}", v)
    return text


def render_facts_by_entity(facts: list[Any]) -> str:
    grouped: dict[str, list[str]] = {}
    for f in facts:
        if isinstance(f, dict):
            ent = str(f.get("entity") or "unknown")
            fact = str(f.get("fact") or "")
        else:
            ent = "unknown"
            fact = str(f)
        if fact:
            grouped.setdefault(ent, []).append(fact)
    lines = []
    for ent, ent_facts in grouped.items():
        lines.append(f"  [{ent}]:")
        for fact in ent_facts:
            lines.append(f"    - {fact}")
    return "\n".join(lines)


def compute_dead_ends(history: list[dict[str, Any]], threshold: int) -> list[str]:
    """Questions that received an abstention ('I don't know') >= threshold times."""
    counts: dict[str, int] = {}
    for entry in history:
        for qa in entry.get("sm_responses", []):
            if is_idk(qa.get("answer", "")):
                q = qa.get("question", "")
                counts[q] = counts.get(q, 0) + 1
    return [q for q, c in counts.items() if c >= threshold]


def compute_candidate_idk_streaks(history: list[dict[str, Any]]) -> dict[str, int]:
    """Table 15 helper: count targeted Stage 2 questions per candidate returning IDK."""
    streaks: dict[str, int] = {}
    for entry in history:
        if entry.get("phase") != "entity_pinning":
            continue
        ans_map = {r.get("question", ""): r.get("answer", "") for r in entry.get("sm_responses", [])}
        for sq in entry.get("sub_questions_raw", []):
            target = sq.get("targets_candidate")
            if not target:
                continue
            if is_idk(ans_map.get(sq.get("question", ""), "")):
                streaks[target] = streaks.get(target, 0) + 1
    return streaks


def pick_best_candidate(candidate_entities: list[dict[str, Any]]) -> tuple[str | None, bool]:
    """Table 15 helper: pick highest-ranked candidate, breaking ties by order produced."""
    if not candidate_entities:
        return None, False
    # Python sort is stable, so ties preserve the original production order.
    ranked = sorted(
        candidate_entities,
        key=lambda c: c.get("rank") if isinstance(c.get("rank"), (int, float)) else 999,
    )
    top = ranked[0]
    rank1 = [c for c in candidate_entities if c.get("rank") == 1]
    return top.get("name"), len(rank1) > 1


def filter_memory_responses(responses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in responses if not is_idk(r.get("answer", ""))]


def format_history(history: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for i, entry in enumerate(history):
        is_latest = (i == len(history) - 1)
        suffix = " (most recent)" if is_latest else ""
        lines.append(f"--- Round {entry['round']} ({entry.get('phase', 'unknown')}){suffix} ---")
        raw_lm = entry.get("raw_lm_response")
        if raw_lm:
            lines.append("  [NOTE: Previous Executive response was not valid JSON; raw text follows:]")
            lines.append(f"  {raw_lm.strip()}")
        for qa in entry.get("sm_responses", []):
            ans = "I DON'T KNOW" if is_idk(qa.get("answer", "")) else qa.get("answer", "")
            lines.append(f"  Q: {qa.get('question', '')}\n  A: {ans}")
        lines.append("")
    return "\n".join(lines).strip()


def format_candidates(candidates: list[dict[str, Any]]) -> str:
    ranked = sorted(
        candidates,
        key=lambda c: c.get("rank") if isinstance(c.get("rank"), (int, float)) else 999,
    )
    return "\n".join(
        f"  - [{c.get('rank', '?')}] {c.get('name', '?')} — {c.get('confidence_note', '')}"
        for c in ranked
    )


def normalize_sub_questions(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for i, item in enumerate(raw):
        if isinstance(item, str) and item.strip():
            out.append({"question": item.strip(), "paraphrases": [], "question_type": "single", "clue_indices": [i]})
        elif isinstance(item, dict) and isinstance(item.get("question"), str) and item["question"].strip():
            out.append(item)
    return out


# ---------------------------------------------------------------------------
# Main MeMo runner
# ---------------------------------------------------------------------------

class MeMo:
    def __init__(
        self,
        config: Config,
        checkpoint: str | None = None,
        executive_llm: LLM | None = None,
        memory_llm: LLM | None = None,
    ):
        self.config = config
        self.cfg = config.executive
        self.executive = executive_llm if executive_llm is not None else LLM(self.cfg)
        mem_path = str(checkpoint or config.memory.checkpoint_dir)
        self.memory = memory_llm if memory_llm is not None else LLM(config.memory, model_path=mem_path)

    def _ask_exec(self, prompt: str, temperature: float) -> str:
        return self.executive.generate([prompt], temperature=temperature)[0]

    def _format_mem_query(self, question: str) -> str:
        if self.cfg.memory_query_mode == "abstention_json":
            return render_prompt(self.cfg.prompt_dir, "memory_query", {"question": question})
        return question

    def _parse_mem_answer(self, raw: str) -> str:
        if self.cfg.memory_query_mode == "abstention_json":
            val = extract_json_value(raw, dict)
            if isinstance(val, dict) and isinstance(val.get("answer"), str):
                return val["answer"].strip()
        return raw.strip()

    def _ask_memory(self, sub_questions: list[dict[str, Any]], temperature: float) -> list[dict[str, Any]]:
        """Query Memory model for each sub-question (optionally with paraphrase majority vote)."""
        if not sub_questions:
            return []
        if not self.cfg.use_majority_vote:
            prompts = [self._format_mem_query(sq["question"]) for sq in sub_questions]
            raws = self.memory.generate(prompts, temperature=temperature)
            return [
                {"question": sq["question"], "answer": self._parse_mem_answer(r), "votes": 1}
                for sq, r in zip(sub_questions, raws)
            ]

        # Opt-in paraphrase majority voting
        results: list[dict[str, Any]] = []
        for sq in sub_questions:
            variants = [sq["question"]] + [
                p for p in sq.get("paraphrases", []) if isinstance(p, str) and p.strip()
            ][:3]
            prompts = [self._format_mem_query(v) for v in variants]
            raws = self.memory.generate(prompts, temperature=temperature)
            answers = [self._parse_mem_answer(r) for r in raws]
            non_idk = [a for a in answers if not is_idk(a)]
            if not non_idk:
                chosen = "I don't know"
            else:
                norm_counts = Counter(a.casefold().strip() for a in non_idk)
                best_norm = norm_counts.most_common(1)[0][0]
                chosen = next(a for a in non_idk if a.casefold().strip() == best_norm)
            results.append({"question": sq["question"], "answer": chosen, "votes": len(answers), "all_answers": answers})
        return results

    def _synthesize(
        self,
        question: str,
        all_responses: list[dict[str, Any]],
        known_facts: list[Any],
        known_entities: list[str],
    ) -> tuple[str, str]:
        filtered = filter_memory_responses(all_responses)
        qa_history = "\n\n".join(f"Q: {r['question']}\nA: {r['answer']}" for r in filtered) or "(No confident answers retrieved.)"
        facts_section = (
            f"\n### Established Facts:\n{render_facts_by_entity(known_facts)}\n"
            if known_facts else ""
        )
        entities_section = (
            "\n### Identified Entities:\n" + "\n".join(f"  - {e}" for e in known_entities) + "\n"
            if known_entities else ""
        )
        prompt = render_prompt(
            self.cfg.prompt_dir,
            "final_synthesis",
            {
                "question": question,
                "known_facts_section": facts_section,
                "known_entities_section": entities_section,
                "qa_history": qa_history,
            },
        )
        raw = self._ask_exec(prompt, self.cfg.final_exec_temp)
        parsed = extract_json_value(raw, dict)
        if isinstance(parsed, dict) and isinstance(parsed.get("final_answer"), str):
            return parsed["final_answer"].strip(), str(parsed.get("justification", "")).strip()
        return raw.strip(), "(raw non-JSON synthesis)"

    def answer(self, question: str, protocol: str | None = None) -> tuple[str, dict[str, Any]]:
        proto = protocol or self.cfg.protocol
        if proto == "single_turn":
            return self._answer_single_turn(question)
        if proto == "unstructured":
            return self._answer_unstructured(question)
        if proto == "structured":
            return self._answer_structured(question)
        raise ValueError(f"Unknown protocol '{proto}'. Use structured, unstructured, or single_turn.")

    def _answer_single_turn(self, question: str) -> tuple[str, dict[str, Any]]:
        raw = self._ask_exec(
            render_prompt(self.cfg.prompt_dir, "single_turn", {"question": question}),
            self.cfg.grounding_exec_temp,
        )
        parsed = extract_json_value(raw, dict) or {}
        req_mem = parsed.get("requires_memory_bank", True)
        subs = normalize_sub_questions(parsed.get("sub_questions", []))
        if not req_mem and isinstance(parsed.get("final_answer"), str) and parsed["final_answer"].strip():
            ans = parsed["final_answer"].strip()
            return ans, {"protocol": "single_turn", "question": question, "requires_memory_bank": False, "responses": [], "final_answer": ans}
        responses = self._ask_memory(subs or [{"question": question}], self.cfg.grounding_mem_temp)
        ans, just = self._synthesize(question, responses, [], [])
        return ans, {"protocol": "single_turn", "question": question, "requires_memory_bank": True, "responses": responses, "final_answer": ans, "justification": just}

    def _answer_unstructured(self, question: str) -> tuple[str, dict[str, Any]]:
        history: list[dict[str, Any]] = []
        all_resp: list[dict[str, Any]] = []
        turns = max(1, self.cfg.unstructured_turns)
        for turn in range(turns):
            rem = turns - turn - 1
            warning = (
                f"IMPORTANT: {rem} turn(s) remaining. If 0, you MUST set decision='answer'."
                if rem <= 1 else f"You have {rem} turn(s) remaining."
            )
            prompt = render_prompt(
                self.cfg.prompt_dir,
                "unstructured",
                {"question": question, "history": format_history(history) or "(none yet)", "turns_warning": warning},
            )
            raw = self._ask_exec(prompt, self.cfg.answer_exec_temp)
            parsed = extract_json_value(raw, dict)
            if not isinstance(parsed, dict):
                history.append({"round": turn, "phase": "unstructured", "sm_responses": [], "raw_lm_response": raw})
                continue
            subs = normalize_sub_questions(parsed.get("sub_questions", []))
            if parsed.get("decision") == "answer" or not subs:
                break
            resps = self._ask_memory(subs, self.cfg.answer_mem_temp)
            history.append({"round": turn, "phase": "unstructured", "sm_responses": resps})
            all_resp.extend(resps)
        ans, just = self._synthesize(question, all_resp, [], [])
        return ans, {"protocol": "unstructured", "question": question, "history": history, "all_responses": all_resp, "final_answer": ans, "justification": just}

    def _answer_structured(self, question: str) -> tuple[str, dict[str, Any]]:
        history: list[dict[str, Any]] = []
        all_resp: list[dict[str, Any]] = []
        known_facts: list[Any] = []
        candidates: list[dict[str, Any]] = []

        # Stage 1: Grounding
        g_raw = self._ask_exec(
            render_prompt(self.cfg.prompt_dir, "grounding", {"question": question}),
            self.cfg.grounding_exec_temp,
        )
        g_parsed = extract_json_value(g_raw, dict)
        if isinstance(g_parsed, dict) and isinstance(g_parsed.get("grounding_questions"), list):
            g_subs = normalize_sub_questions(g_parsed["grounding_questions"])
        else:
            g_list = extract_json_value(g_raw, list)
            g_subs = normalize_sub_questions(g_list)
        if not g_subs:
            g_subs = [{"question": question, "paraphrases": [], "question_type": "single", "clue_indices": [0]}]

        g_resps = self._ask_memory(g_subs, self.cfg.grounding_mem_temp)
        history.append({"round": 0, "phase": "grounding", "sm_responses": g_resps})
        all_resp.extend(g_resps)

        # Stage 2: Entity Identification (Table 15: IDK streaks + deterministic best candidate)
        confirmed_entity: str | None = None
        entity_was_confirmed = False
        entity_history: list[dict[str, Any]] = []

        max_e = 0 if self.cfg.skip_entity_pinning else max(0, self.cfg.entity_turns)
        for e_turn in range(max_e):
            rem = max_e - e_turn - 1
            warning = (
                f"IMPORTANT: {rem} turn(s) remaining in entity identification. If 0, set decision='exhaust'."
                if rem <= 1 else f"You have {rem} turn(s) remaining in entity identification."
            )
            facts_sec = f"\n---\nKNOWN FACTS:\n{render_facts_by_entity(known_facts)}\n" if known_facts else ""
            if candidates:
                cand_sec = f"\n---\nCURRENT CANDIDATE ENTITIES:\n{format_candidates(candidates)}\n"
            elif e_turn == 0:
                cand_sec = "\n---\nCURRENT CANDIDATE ENTITIES: None yet. Extract provisional candidates from Round 0 responses.\n"
            else:
                cand_sec = ""
            dead_ends = compute_dead_ends(history, self.cfg.dead_end_threshold)
            dead_sec = ("\n---\nDEAD ENDS (do NOT re-ask):\n" + "\n".join(f"  - {q}" for q in dead_ends) + "\n") if dead_ends else ""
            streaks = compute_candidate_idk_streaks(history)
            streak_sec = (
                "\n---\nCANDIDATE IDK STREAKS:\n"
                + "\n".join(f"  - {name}: {cnt} targeted IDK(s)" for name, cnt in sorted(streaks.items(), key=lambda x: -x[1]))
                + "\n"
            ) if streaks else ""

            prompt = render_prompt(
                self.cfg.prompt_dir,
                "entity_pinning",
                {
                    "question": question,
                    "history": format_history(history),
                    "turns_warning": warning,
                    "known_facts_section": facts_sec,
                    "candidates_section": cand_sec,
                    "dead_end_section": dead_sec,
                    "candidate_streak_section": streak_sec,
                },
            )
            raw = self._ask_exec(prompt, self.cfg.entity_exec_temp)
            parsed = extract_json_value(raw, dict)
            if not isinstance(parsed, dict):
                # Recover cleanly instead of silently dropping out of Stage 2.
                history.append({"round": len(history), "phase": "entity_pinning", "sm_responses": [], "raw_lm_response": raw})
                entity_history.append({"turn": e_turn + 1, "parse_error": True})
                continue

            if isinstance(parsed.get("known_facts"), list):
                known_facts = parsed["known_facts"]
            if isinstance(parsed.get("candidate_entities"), list):
                candidates = parsed["candidate_entities"]
            entity_confirmed_flag = bool(parsed.get("entity_confirmed", False))
            confirmed_name = parsed.get("confirmed_entity")
            decision = parsed.get("decision", "exhaust")
            subs = normalize_sub_questions(parsed.get("sub_questions", []))

            round_meta: dict[str, Any] = {
                "turn": e_turn + 1,
                "entity_confirmed": entity_confirmed_flag,
                "confirmed_entity": confirmed_name,
                "primary_candidate": parsed.get("primary_candidate"),
                "ambiguous": bool(parsed.get("ambiguous", False)),
                "eliminated_candidates": parsed.get("eliminated_candidates", []),
                "decision": decision,
                "candidate_idk_streaks": streaks,
            }

            if entity_confirmed_flag and isinstance(confirmed_name, str) and confirmed_name.strip():
                confirmed_entity = confirmed_name.strip()
                entity_was_confirmed = True
                entity_history.append(round_meta)
                break

            if decision == "exhaust" or not subs:
                confirmed_entity, ambiguous_exit = pick_best_candidate(candidates)
                entity_was_confirmed = False
                round_meta["decision"] = "exhaust"
                round_meta["ambiguous_at_exit"] = ambiguous_exit
                entity_history.append(round_meta)
                break

            e_resps = self._ask_memory(subs, self.cfg.entity_mem_temp)
            history.append({"round": len(history), "phase": "entity_pinning", "sm_responses": e_resps, "sub_questions_raw": subs})
            all_resp.extend(e_resps)
            round_meta["sm_responses"] = e_resps
            entity_history.append(round_meta)
        else:
            confirmed_entity, _ = pick_best_candidate(candidates)
            entity_was_confirmed = False

        # Stage 3: Answer Seeking & Synthesis (skipped if Stage 2 ran and found no candidate)
        answer_history: list[dict[str, Any]] = []
        should_seek = (confirmed_entity is not None) or self.cfg.skip_entity_pinning
        if should_seek:
            for a_turn in range(max(0, self.cfg.answer_turns)):
                rem = max(0, self.cfg.answer_turns) - a_turn - 1
                warning = (
                    f"IMPORTANT: {rem} turn(s) remaining. If 0, set decision='answer'."
                    if rem <= 1 else f"You have {rem} turn(s) remaining."
                )
                target = confirmed_entity or "(unknown)"
                if entity_was_confirmed:
                    preamble = f'The entity has been confirmed as: {target}\nEmbed "{target}" verbatim in every sub-question.'
                else:
                    preamble = f'Best unconfirmed candidate: {target}\nTreat as working hypothesis; pivot via entity_pivot if repeatedly contradicted or IDK.'
                facts_sec = f"\n---\nKNOWN FACTS:\n{render_facts_by_entity(known_facts)}\n" if known_facts else ""
                cand_sec = f"\n---\nALTERNATIVE CANDIDATES:\n{format_candidates(candidates)}\n" if candidates else ""
                dead_ends = compute_dead_ends(history, self.cfg.dead_end_threshold)
                dead_sec = ("\n---\nDEAD ENDS (do NOT re-ask):\n" + "\n".join(f"  - {q}" for q in dead_ends) + "\n") if dead_ends else ""

                prompt = render_prompt(
                    self.cfg.prompt_dir,
                    "answer_seeking",
                    {
                        "question": question,
                        "history": format_history(history),
                        "turns_warning": warning,
                        "entity_preamble": preamble,
                        "confirmed_entity": target,
                        "known_facts_section": facts_sec,
                        "candidates_section": cand_sec,
                        "dead_end_section": dead_sec,
                    },
                )
                raw = self._ask_exec(prompt, self.cfg.answer_exec_temp)
                parsed = extract_json_value(raw, dict)
                if not isinstance(parsed, dict):
                    history.append({"round": len(history), "phase": "answer_seeking", "sm_responses": [], "raw_lm_response": raw})
                    answer_history.append({"turn": a_turn + 1, "parse_error": True})
                    continue

                if isinstance(parsed.get("known_facts"), list):
                    known_facts = parsed["known_facts"]
                pivot = parsed.get("entity_pivot")
                if isinstance(pivot, str) and pivot.strip() and pivot.strip() != confirmed_entity:
                    # Table 15 helper: entity pivot correction marks replacement unconfirmed
                    confirmed_entity = pivot.strip()
                    entity_was_confirmed = False
                decision = parsed.get("decision", "answer")
                subs = normalize_sub_questions(parsed.get("sub_questions", []))

                round_meta = {
                    "turn": a_turn + 1,
                    "entity_role": parsed.get("entity_role"),
                    "answer_subject": parsed.get("answer_subject"),
                    "entity_pivot": pivot,
                    "confirmed_entity": confirmed_entity,
                    "entity_was_confirmed": entity_was_confirmed,
                    "decision": decision,
                }
                if decision == "answer" or not subs:
                    answer_history.append(round_meta)
                    break

                a_resps = self._ask_memory(subs, self.cfg.answer_mem_temp)
                history.append({"round": len(history), "phase": "answer_seeking", "sm_responses": a_resps, "sub_questions_raw": subs})
                all_resp.extend(a_resps)
                round_meta["sm_responses"] = a_resps
                answer_history.append(round_meta)

        final_answer, justification = self._synthesize(
            question,
            all_resp,
            known_facts,
            [confirmed_entity] if confirmed_entity else [],
        )
        trace = {
            "protocol": "structured",
            "question": question,
            "grounding_responses": g_resps,
            "entity_phase_history": entity_history,
            "confirmed_entity": confirmed_entity,
            "entity_was_confirmed": entity_was_confirmed,
            "answer_phase_history": answer_history,
            "all_responses": all_resp,
            "filtered_responses": filter_memory_responses(all_resp),
            "known_facts": known_facts,
            "final_answer": final_answer,
            "justification": justification,
        }
        return final_answer, trace


def run_batch(config: Config, questions_path: Path, out_path: Path, checkpoint: str | None = None, protocol: str | None = None) -> list[dict[str, Any]]:
    lines = [l.strip() for l in questions_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    items = [json.loads(l) for l in lines]
    done: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["question"]] = rec

    memo = MeMo(config, checkpoint=checkpoint)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    with out_path.open("a", encoding="utf-8") as f:
        for i, item in enumerate(items, 1):
            q = item["question"]
            if q in done:
                print(f"[{i}/{len(items)}] cached: {q[:60]}")
                results.append(done[q])
                continue
            print(f"[{i}/{len(items)}] answering: {q[:60]}")
            ans, trace = memo.answer(q, protocol=protocol)
            rec = {"index": i, "question": q, "answer": ans, "trace": trace}
            if "answer" in item:
                rec["reference"] = item["answer"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            results.append(rec)
    print(f"[infer] Saved {len(results)} trace(s) to {out_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="Single question to answer")
    parser.add_argument("--config", type=Path, default=None, help="Path to JSON config file")
    parser.add_argument("--checkpoint", type=str, default=None, help="Override Memory checkpoint path")
    parser.add_argument("--protocol", choices=("structured", "unstructured", "single_turn"), default=None)
    parser.add_argument("--questions", type=Path, default=None, help="JSONL file for resumable batch inference")
    parser.add_argument("--output", type=Path, default=None, help="Output JSONL trace file (batch or single)")
    args = parser.parse_args()

    config = Config.load(args.config)
    out_path = args.output or Path(config.executive.output_file)

    if args.questions:
        run_batch(config, args.questions, out_path, checkpoint=args.checkpoint, protocol=args.protocol)
        return

    if not args.question:
        parser.error("Provide a question string or --questions <file.jsonl>.")

    answer, trace = MeMo(config, checkpoint=args.checkpoint).answer(args.question, protocol=args.protocol)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace, ensure_ascii=False) + "\n")
    print(f"ANSWER: {answer}")
    print(f"TRACE SAVED: {out_path}")


if __name__ == "__main__":
    main()
