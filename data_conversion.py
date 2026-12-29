"""Faithful 5-step MeMo reflection QA synthesis pipeline (Sec. 4.1, Alg. 1, App. D).

Every step can run independently, resumes after interruption, and writes an
inspectable JSONL artifact under `generator.steps_dir`:

  extract_direct   -> <steps_dir>/direct.jsonl
  extract_indirect -> <steps_dir>/indirect.jsonl
  consolidate      -> <steps_dir>/consolidated.jsonl   (Q_raw U Q_mrg)
  verify           -> <steps_dir>/verified.jsonl       (per-pair check + iterative fix loop)
  entity           -> <steps_dir>/entity.jsonl         (full-doc/chunk aggregation)
  cross            -> <steps_dir>/cross.jsonl          (anchor vs all other docs in group)
  assemble         -> <output_file>                    (dedup + leak filter + stats)

Examples:
    python data_conversion.py --config configs/gpu_single.json
    python data_conversion.py --config configs/gpu_single.json --step extract_direct
    python data_conversion.py --config configs/gpu_single.json --step verify
    python data_conversion.py --config configs/gpu_single.json --limit 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from config import Config, GeneratorConfig
from llm import LLM, extract_json_value

STEPS = (
    "extract_direct",
    "extract_indirect",
    "consolidate",
    "verify",
    "entity",
    "cross",
    "assemble",
)

DOC_REF_PATTERN = re.compile(
    r"\b("
    r"the document states|according to the (?:document|article|passage|text|report)|"
    r"in the (?:document|article|passage|above text)|"
    r"as (?:mentioned|stated|noted|described) (?:above|earlier|in the text)|"
    r"the author (?:notes|states|writes|mentions)"
    r")\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Helpers: corpus loading, metadata, JSONL I/O, leak check
# ---------------------------------------------------------------------------

def extract_doc_metadata_date(text: str) -> str:
    """Extract document date from simple `key: value` header lines (matches ref repo)."""
    matches = re.findall(r"^(\w+):\s*(.+)$", text, flags=re.MULTILINE)
    metadata = {k.lower(): v.strip() for k, v in matches}
    return metadata.get("date", "No date provided in document")


def read_chunks(cfg: GeneratorConfig, limit: int | None = None) -> list[dict[str, Any]]:
    """Read `.txt`/`.md` files from `cfg.input_dir` and segment with sliding window.

    Files inside the same subfolder share a `group` for Step 5 cross-document
    synthesis. Multi-chunk documents also share a group across their chunks.
    """
    root = Path(cfg.input_dir)
    if not root.exists():
        raise SystemExit(f"Input directory not found: {root}")
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".md"})
    if not files:
        raise SystemExit(f"No .txt or .md files found in {root}/")
    step = cfg.chunk_words - cfg.overlap_words
    if step <= 0:
        raise SystemExit("overlap_words must be smaller than chunk_words")

    chunks: list[dict[str, Any]] = []
    for path in files[:limit]:
        raw_text = path.read_text(encoding="utf-8")
        doc_date = extract_doc_metadata_date(raw_text) if cfg.extract_metadata_date else "No date provided in document"
        words = raw_text.split()
        rel = path.relative_to(root)
        group = str(rel.parent if rel.parent != Path(".") else rel)
        if not words:
            continue
        for idx, start in enumerate(range(0, len(words), step)):
            chunk_text = " ".join(words[start:start + cfg.chunk_words])
            chunks.append({
                "id": f"{rel}#{idx}",
                "doc_id": str(rel),
                "group": group,
                "doc_date": doc_date,
                "text": chunk_text,
            })
            if start + cfg.chunk_words >= len(words):
                break
    return chunks


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def render_template(prompt_dir: str | Path, name: str, mapping: dict[str, str]) -> str:
    """Load `prompts/<name>.txt` and substitute `{key}` placeholders safely."""
    path = Path(prompt_dir) / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing prompt template: {path}")
    text = path.read_text(encoding="utf-8")
    for key, val in mapping.items():
        text = text.replace("{" + key + "}", val)
    return text


def has_doc_reference_leak(question: str, answer: str) -> bool:
    return bool(DOC_REF_PATTERN.search(question) or DOC_REF_PATTERN.search(answer))


def parse_qa_list(reply: str, preferred_keys: tuple[str, ...]) -> list[dict[str, Any]] | None:
    """Parse QA pairs from JSON object or array. Returns None only on total parse failure."""
    val = extract_json_value(reply, (dict, list))
    if val is None:
        return None
    raw_items: list[Any] | None = None
    if isinstance(val, list):
        raw_items = val
    elif isinstance(val, dict):
        for k in preferred_keys:
            if isinstance(val.get(k), list):
                raw_items = val[k]
                break
        if raw_items is None and "question" in val and "answer" in val:
            raw_items = [val]
    if raw_items is None:
        return None

    out: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        q = item.get("question")
        a = item.get("answer")
        if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
            cleaned = dict(item)
            cleaned["question"] = q.strip()
            cleaned["answer"] = a.strip()
            out.append(cleaned)
    return out


def format_pairs_numbered(pairs: list[dict[str, Any]]) -> str:
    lines = []
    for idx, p in enumerate(pairs, 1):
        lines.append(f"{idx}. Q: {p['question']}\n   A: {p['answer']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Cached Generator wrapper
# ---------------------------------------------------------------------------

class CachedGenerator:
    """Calls the generator LLM with content-hashed disk caching."""

    def __init__(self, cfg: GeneratorConfig, llm: LLM | None = None):
        self.cfg = cfg
        self.llm = llm if llm is not None else LLM(cfg)
        self.cache_dir = Path(cfg.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.parse_failures = 0

    def _cache_path(self, step: str, prompt: str) -> Path:
        key_src = f"{step}|{self.cfg.name}|{self.cfg.temperature}|{self.cfg.max_new_tokens}|{prompt}"
        return self.cache_dir / f"{hashlib.sha256(key_src.encode('utf-8')).hexdigest()}.txt"

    def call_batch(self, step: str, prompts: list[str], use_cache: bool = True) -> list[str]:
        if not prompts:
            return []
        paths = [self._cache_path(step, p) for p in prompts]
        results: list[str | None] = [None] * len(prompts)
        todo: list[int] = []
        for i, p in enumerate(paths):
            if use_cache and p.exists():
                results[i] = p.read_text(encoding="utf-8")
            else:
                todo.append(i)

        if todo:
            fresh = self.llm.generate([prompts[i] for i in todo], temperature=self.cfg.temperature)
            for idx, reply in zip(todo, fresh):
                results[idx] = reply
                if use_cache and reply.strip():
                    paths[idx].write_text(reply, encoding="utf-8")

        return [r if r is not None else "" for r in results]

    def cache_invalidate(self, step: str, prompt: str) -> None:
        p = self._cache_path(step, prompt)
        if p.exists():
            p.unlink()


# ---------------------------------------------------------------------------
# Step state tracking helpers
# ---------------------------------------------------------------------------

def step_path(cfg: GeneratorConfig, filename: str) -> Path:
    return Path(cfg.steps_dir) / filename


def state_path(cfg: GeneratorConfig, step_name: str) -> Path:
    return Path(cfg.steps_dir) / f".done_{step_name}.json"


def load_done_keys(cfg: GeneratorConfig, step_name: str) -> set[str]:
    p = state_path(cfg, step_name)
    if not p.exists():
        return set()
    data = json.loads(p.read_text(encoding="utf-8"))
    return set(data.get("done", []))


def save_done_keys(cfg: GeneratorConfig, step_name: str, done: set[str]) -> None:
    p = state_path(cfg, step_name)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"done": sorted(done)}, indent=2), encoding="utf-8")
    tmp.replace(p)


# ---------------------------------------------------------------------------
# Step 1a & 1b: Direct and indirect fact extraction
# ---------------------------------------------------------------------------

def run_extract(cfg: GeneratorConfig, chunks: list[dict[str, Any]], gen: CachedGenerator, kind: str) -> Path:
    """kind is 'direct' or 'indirect'."""
    step_name = f"extract_{kind}"
    out_file = step_path(cfg, f"{kind}.jsonl")
    done = load_done_keys(cfg, step_name)

    jobs: list[tuple[str, int, dict[str, Any], str]] = []
    for epoch in range(1, max(1, cfg.num_sampling_epochs) + 1):
        for c in chunks:
            key = f"{c['id']}@ep{epoch}"
            if key in done:
                continue
            prompt = render_template(cfg.prompt_dir, kind, {"text": c["text"], "doc_date": c["doc_date"]})
            jobs.append((key, epoch, c, prompt))

    print(f"[{step_name}] {len(jobs)} pending / {len(chunks) * max(1, cfg.num_sampling_epochs)} total (done={len(done)})")
    if not jobs:
        return out_file

    bs = max(1, cfg.batch_size)
    for start in range(0, len(jobs), bs):
        batch = jobs[start:start + bs]
        replies = gen.call_batch(step_name, [j[3] for j in batch], use_cache=(cfg.num_sampling_epochs == 1))
        rows_to_add = []
        for (key, epoch, c, prompt), reply in zip(batch, replies):
            parsed = parse_qa_list(reply, ("qa_pairs",))
            if parsed is None:
                gen.parse_failures += 1
                gen.cache_invalidate(step_name, prompt)
                print(f"  WARNING: [{step_name}] parse failed for {key}; will retry on rerun.")
                continue
            for pair in parsed:
                rows_to_add.append({
                    "question": pair["question"],
                    "answer": pair["answer"],
                    "step": kind,
                    "chunk_id": c["id"],
                    "doc_id": c["doc_id"],
                    "group": c["group"],
                    "sources": [c["id"]],
                    "sampling_epoch": epoch,
                })
            done.add(key)
        append_jsonl(out_file, rows_to_add)
        save_done_keys(cfg, step_name, done)
    return out_file


# ---------------------------------------------------------------------------
# Step 2: Consolidation (Q_con = Q_raw U Q_mrg)
# ---------------------------------------------------------------------------

def run_consolidate(cfg: GeneratorConfig, chunks: list[dict[str, Any]], gen: CachedGenerator) -> Path:
    step_name = "consolidate"
    out_file = step_path(cfg, "consolidated.jsonl")
    done = load_done_keys(cfg, step_name)

    raw_by_chunk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for src_name in ("direct.jsonl", "indirect.jsonl"):
        for row in read_jsonl(step_path(cfg, src_name)):
            raw_by_chunk[row["chunk_id"]].append(row)

    chunk_map = {c["id"]: c for c in chunks}
    jobs = []
    for cid, c in chunk_map.items():
        if cid in done:
            continue
        raw_pairs = raw_by_chunk.get(cid, [])
        jobs.append((cid, c, raw_pairs))

    print(f"[{step_name}] {len(jobs)} pending / {len(chunks)} chunks (done={len(done)})")
    if not jobs:
        return out_file

    for cid, c, raw_pairs in jobs:
        new_rows = list(raw_pairs)  # Q_con always retains Q_raw = Q_dir U Q_indir
        if len(raw_pairs) >= cfg.consolidate_min_pairs:
            # By default (consolidate_max_pairs_per_call == 0), send ALL pairs for the
            # chunk/doc at once so no cross-pair combinations are missed (Alg. 1).
            window = cfg.consolidate_max_pairs_per_call
            if window and window > 0 and len(raw_pairs) > window:
                print(
                    f"  NOTE: [{step_name}] {cid} has {len(raw_pairs)} pairs > "
                    f"consolidate_max_pairs_per_call={window}; splitting into windows."
                )
                batches = [raw_pairs[i:i + window] for i in range(0, len(raw_pairs), window)]
            else:
                batches = [raw_pairs]

            prompts = [
                render_template(
                    cfg.prompt_dir,
                    "consolidate",
                    {"pairs": format_pairs_numbered(b), "doc_date": c["doc_date"]},
                )
                for b in batches
            ]
            replies = gen.call_batch(step_name, prompts)
            failed_any = False
            for prompt, reply in zip(prompts, replies):
                parsed = parse_qa_list(reply, ("consolidated_qa_pairs", "qa_pairs"))
                if parsed is None:
                    gen.parse_failures += 1
                    gen.cache_invalidate(step_name, prompt)
                    failed_any = True
                    print(f"  WARNING: [{step_name}] parse failed for {cid}; will retry on rerun.")
                    continue
                for pair in parsed:
                    row = {
                        "question": pair["question"],
                        "answer": pair["answer"],
                        "step": "consolidated",
                        "chunk_id": cid,
                        "doc_id": c["doc_id"],
                        "group": c["group"],
                        "sources": [cid],
                    }
                    for meta_k in ("combined_from", "commonality", "combination_size"):
                        if meta_k in pair:
                            row[meta_k] = pair[meta_k]
                    new_rows.append(row)
            if failed_any:
                continue

        append_jsonl(out_file, new_rows)
        done.add(cid)
        save_done_keys(cfg, step_name, done)
    return out_file


# ---------------------------------------------------------------------------
# Step 3: Self-containment verification & iterative rewriting (per QA pair)
# ---------------------------------------------------------------------------

def _parse_self_contained(reply: str) -> bool | None:
    val = extract_json_value(reply, dict)
    if isinstance(val, dict) and isinstance(val.get("is_self_contained"), bool):
        return val["is_self_contained"]
    low = reply.strip().lower()
    if '"is_self_contained": true' in low or '"is_self_contained":true' in low:
        return True
    if '"is_self_contained": false' in low or '"is_self_contained":false' in low:
        return False
    return None


def _parse_fixed_pair(reply: str) -> tuple[str, str] | None:
    val = extract_json_value(reply, dict)
    if isinstance(val, dict):
        q, a = val.get("question"), val.get("answer")
        if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
            return q.strip(), a.strip()
    return None


def run_verify(cfg: GeneratorConfig, chunks: list[dict[str, Any]], gen: CachedGenerator) -> Path:
    step_name = "verify"
    out_file = step_path(cfg, "verified.jsonl")
    done = load_done_keys(cfg, step_name)
    source_rows = read_jsonl(step_path(cfg, "consolidated.jsonl"))
    chunk_map = {c["id"]: c for c in chunks}

    if not cfg.verify:
        print(f"[{step_name}] verify=False -> passing through {len(source_rows)} unverified pairs.")
        out_rows = [{**r, "step": "unverified", "verified": False} for r in source_rows]
        write_jsonl(out_file, out_rows)
        save_done_keys(cfg, step_name, {f"idx:{i}" for i in range(len(source_rows))})
        return out_file

    stats = {"kept": 0, "rewritten": 0, "dropped": 0, "parse_failed": 0}
    pending = [(i, r) for i, r in enumerate(source_rows) if f"idx:{i}" not in done]
    print(f"[{step_name}] {len(pending)} pending / {len(source_rows)} pairs (done={len(done)}, max_fix_attempts={cfg.max_fix_attempts})")

    for idx, row in pending:
        key = f"idx:{idx}"
        chunk = chunk_map.get(row["chunk_id"])
        if chunk is None:
            done.add(key)
            save_done_keys(cfg, step_name, done)
            continue

        cur_q, cur_a = row["question"], row["answer"]
        passed = False
        rewritten = False
        parse_err = False

        for attempt in range(max(0, cfg.max_fix_attempts) + 1):
            check_prompt = render_template(
                cfg.prompt_dir, "verify_check", {"question": cur_q, "answer": cur_a}
            )
            check_reply = gen.call_batch("verify_check", [check_prompt])[0]
            verdict = _parse_self_contained(check_reply)
            if verdict is None:
                gen.parse_failures += 1
                gen.cache_invalidate("verify_check", check_prompt)
                parse_err = True
                break
            if verdict:
                passed = True
                break
            if attempt == cfg.max_fix_attempts:
                break
            fix_prompt = render_template(
                cfg.prompt_dir,
                "verify_fix",
                {
                    "text": chunk["text"],
                    "doc_date": chunk["doc_date"],
                    "question": cur_q,
                    "answer": cur_a,
                },
            )
            fix_reply = gen.call_batch("verify_fix", [fix_prompt])[0]
            fixed = _parse_fixed_pair(fix_reply)
            if fixed is None:
                gen.parse_failures += 1
                gen.cache_invalidate("verify_fix", fix_prompt)
                parse_err = True
                break
            cur_q, cur_a = fixed
            rewritten = True

        if parse_err:
            stats["parse_failed"] += 1
            print(f"  WARNING: [{step_name}] parse failed for {key}; will retry on rerun.")
            continue

        if passed:
            out_row = dict(row)
            out_row["question"] = cur_q
            out_row["answer"] = cur_a
            out_row["step"] = "verified"
            out_row["verified"] = True
            out_row["rewritten"] = rewritten
            out_row["original_step"] = row.get("step", "unknown")
            append_jsonl(out_file, [out_row])
            stats["rewritten" if rewritten else "kept"] += 1
        else:
            stats["dropped"] += 1

        done.add(key)
        save_done_keys(cfg, step_name, done)

    print(f"[{step_name}] stats: {stats}")
    return out_file


# ---------------------------------------------------------------------------
# Step 4: Entity surfacing (aggregates ALL verified pairs per chunk/doc)
# ---------------------------------------------------------------------------

def run_entity(cfg: GeneratorConfig, chunks: list[dict[str, Any]], gen: CachedGenerator) -> Path:
    step_name = "entity"
    out_file = step_path(cfg, "entity.jsonl")
    done = load_done_keys(cfg, step_name)

    verified_by_chunk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(step_path(cfg, "verified.jsonl")):
        verified_by_chunk[row["chunk_id"]].append(row)

    chunk_map = {c["id"]: c for c in chunks}
    jobs = [(cid, c, verified_by_chunk.get(cid, [])) for cid, c in chunk_map.items() if cid not in done]
    print(f"[{step_name}] {len(jobs)} pending / {len(chunks)} chunks (done={len(done)})")
    if not jobs:
        return out_file

    for cid, c, vpairs in jobs:
        if len(vpairs) < cfg.entity_min_pairs:
            done.add(cid)
            save_done_keys(cfg, step_name, done)
            continue

        # Aggregate ALL verified QA pairs for this chunk/doc in ONE call (Alg. 1 L13).
        prompt = render_template(
            cfg.prompt_dir,
            "entity",
            {"pairs": format_pairs_numbered(vpairs), "doc_date": c["doc_date"]},
        )
        reply = gen.call_batch(step_name, [prompt])[0]
        parsed = parse_qa_list(reply, ("entity_surfacing_qa_pairs", "qa_pairs"))
        if parsed is None:
            gen.parse_failures += 1
            gen.cache_invalidate(step_name, prompt)
            print(f"  WARNING: [{step_name}] parse failed for {cid}; will retry on rerun.")
            continue

        rows_to_add = []
        for pair in parsed:
            row = {
                "question": pair["question"],
                "answer": pair["answer"],
                "step": "entity",
                "chunk_id": cid,
                "doc_id": c["doc_id"],
                "group": c["group"],
                "sources": [cid],
            }
            for meta_k in ("entity", "complexity", "facts_used"):
                if meta_k in pair:
                    row[meta_k] = pair[meta_k]
            rows_to_add.append(row)

        append_jsonl(out_file, rows_to_add)
        done.add(cid)
        save_done_keys(cfg, step_name, done)
    return out_file


# ---------------------------------------------------------------------------
# Step 5: Cross-document synthesis (anchor vs all other docs in group)
# ---------------------------------------------------------------------------

def _format_anchor(qa: dict[str, Any], cid: str) -> str:
    return f"[Doc {cid}]\nQ: {qa['question']}\nA: {qa['answer']}"


def _format_candidates(batch: list[tuple[str, dict[str, Any]]]) -> str:
    lines: list[str] = []
    cur = None
    idx = 0
    for cid, qa in batch:
        if cid != cur:
            if cur is not None:
                lines.append("")
            lines.append(f"[Doc {cid}]")
            cur = cid
            idx = 1
        lines.append(f"  {idx}. Q: {qa['question']}\n     A: {qa['answer']}")
        idx += 1
    return "\n".join(lines)


def run_cross(cfg: GeneratorConfig, chunks: list[dict[str, Any]], gen: CachedGenerator) -> Path:
    step_name = "cross"
    out_file = step_path(cfg, "cross.jsonl")
    done = load_done_keys(cfg, step_name)

    # Combine BOTH Q_ver and Q_ent for every chunk/doc (Alg. 1 L17).
    pool_by_chunk: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fname in ("verified.jsonl", "entity.jsonl"):
        for row in read_jsonl(step_path(cfg, fname)):
            pool_by_chunk[row["chunk_id"]].append(row)

    groups: dict[str, list[str]] = defaultdict(list)
    for c in chunks:
        if pool_by_chunk.get(c["id"]):
            groups[c["group"]].append(c["id"])

    # Build deterministic anchor x candidate-batch jobs (no random 40-pair truncation).
    jobs: list[tuple[str, str, str, int, int, dict[str, Any], list[tuple[str, dict[str, Any]]]]] = []
    batch_sz = max(1, cfg.cross_max_other_qa_per_batch)
    for group, cids in sorted(groups.items()):
        if len(cids) < cfg.cross_min_docs_with_qa:
            continue
        for anchor_cid in cids:
            others: list[tuple[str, dict[str, Any]]] = [
                (ocid, qa) for ocid in cids if ocid != anchor_cid for qa in pool_by_chunk[ocid]
            ]
            if not others:
                continue
            for qa_idx, anchor_qa in enumerate(pool_by_chunk[anchor_cid]):
                for b_idx, start in enumerate(range(0, len(others), batch_sz)):
                    key = f"{group}|{anchor_cid}|{qa_idx}|{b_idx}"
                    if key in done:
                        continue
                    jobs.append((key, group, anchor_cid, qa_idx, b_idx, anchor_qa, others[start:start + batch_sz]))

    print(f"[{step_name}] {len(jobs)} pending anchor-batch jobs (done={len(done)})")
    if not jobs:
        return out_file

    for key, group, anchor_cid, qa_idx, b_idx, anchor_qa, cand_batch in jobs:
        other_ids = sorted({cid for cid, _ in cand_batch})
        prompt = render_template(
            cfg.prompt_dir,
            "cross",
            {
                "anchor": _format_anchor(anchor_qa, anchor_cid),
                "other_doc_list": ", ".join(f"Doc {d}" for d in other_ids),
                "candidates": _format_candidates(cand_batch),
            },
        )
        reply = gen.call_batch(step_name, [prompt])[0]
        parsed = parse_qa_list(reply, ("crossdoc_qa_pairs", "qa_pairs"))
        if parsed is None:
            gen.parse_failures += 1
            gen.cache_invalidate(step_name, prompt)
            print(f"  WARNING: [{step_name}] parse failed for {key}; will retry on rerun.")
            continue

        rows_to_add = []
        for pair in parsed:
            src_ids = pair.get("source_doc_ids")
            if not isinstance(src_ids, list) or len(src_ids) < 2:
                src_ids = [anchor_cid] + other_ids
            # Never keep cross-doc items claimed to come from a single doc
            if len(set(src_ids)) < 2:
                continue
            rows_to_add.append({
                "question": pair["question"],
                "answer": pair["answer"],
                "step": "cross",
                "type": pair.get("type", "crossdoc"),
                "group": group,
                "anchor_doc_id": anchor_cid,
                "sources": sorted(set(str(s) for s in src_ids)),
            })

        append_jsonl(out_file, rows_to_add)
        done.add(key)
        save_done_keys(cfg, step_name, done)
    return out_file


# ---------------------------------------------------------------------------
# Assemble final Q_final = Q_ver U Q_ent U Q_cross (dedup + leak filter)
# ---------------------------------------------------------------------------

def run_assemble(cfg: GeneratorConfig, config: Config) -> Path:
    all_rows: list[dict[str, Any]] = []
    if cfg.include_source_qa_pairs:
        all_rows.extend(read_jsonl(step_path(cfg, "verified.jsonl")))
        all_rows.extend(read_jsonl(step_path(cfg, "entity.jsonl")))
    all_rows.extend(read_jsonl(step_path(cfg, "cross.jsonl")))

    unique: dict[tuple[str, str], dict[str, Any]] = {}
    leaked = 0
    dupes = 0
    for row in all_rows:
        if cfg.drop_doc_references and has_doc_reference_leak(row["question"], row["answer"]):
            leaked += 1
            continue
        key = (row["question"].casefold().strip(), row["answer"].casefold().strip())
        if key in unique:
            dupes += 1
            continue
        unique[key] = row

    out_path = Path(cfg.output_file)
    write_jsonl(out_path, list(unique.values()))
    config.save(out_path.with_suffix(".config.json"))

    counts: dict[str, int] = defaultdict(int)
    for row in unique.values():
        counts[row.get("step", "unknown")] += 1
    summary = {
        "total_input_rows": len(all_rows),
        "dropped_doc_reference_leaks": leaked,
        "dropped_exact_duplicates": dupes,
        "final_pairs": len(unique),
        "by_step": dict(counts),
    }
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[assemble] Wrote {len(unique)} pairs to {out_path}")
    print(f"[assemble] Summary: {summary}")
    return out_path


def run_pipeline(config: Config, step: str = "all", limit: int | None = None, llm: LLM | None = None) -> Path:
    cfg = config.generator
    chunks = read_chunks(cfg, limit=limit)
    print(f"Loaded {len(chunks)} chunks from {cfg.input_dir}")

    if step == "assemble":
        return run_assemble(cfg, config)

    gen = CachedGenerator(cfg, llm=llm)
    if step in ("extract_direct", "all"):
        run_extract(cfg, chunks, gen, "direct")
    if step in ("extract_indirect", "all"):
        run_extract(cfg, chunks, gen, "indirect")
    if step in ("consolidate", "all"):
        run_consolidate(cfg, chunks, gen)
    if step in ("verify", "all"):
        run_verify(cfg, chunks, gen)
    if step in ("entity", "all"):
        run_entity(cfg, chunks, gen)
    if step in ("cross", "all"):
        run_cross(cfg, chunks, gen)
    out = Path(cfg.output_file)
    if step == "all":
        out = run_assemble(cfg, config)
    if gen.parse_failures:
        print(f"WARNING: {gen.parse_failures} reply parse failure(s) occurred. Rerun to retry failed items.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="Path to JSON config file")
    parser.add_argument("--step", choices=("all",) + STEPS, default="all", help="Run a single step or all steps")
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N source files")
    parser.add_argument("--no-verify", action="store_true", help="Override config to skip Step 3 verification (cf. App. E.1 NarrativeQA)")
    args = parser.parse_args()

    config = Config.load(args.config)
    if args.no_verify:
        config.generator.verify = False
    run_pipeline(config, step=args.step, limit=args.limit)


if __name__ == "__main__":
    main()
