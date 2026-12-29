"""Turn raw text into MeMo "reflection" QnA pairs.

    python data_conversion.py --limit 2     # trial run on two files
    python data_conversion.py               # everything

Layout: files in the same subfolder of data/raw/ count as related and are
combined in step 5. A file directly in data/raw/ is its own group.
Put prompts/<step>.txt files in place to override the default prompts.
"""
import argparse
import hashlib
import json
import random
from itertools import combinations
from pathlib import Path

from config import Config
from llm import LLM

FORMAT = ('\n\nReply with only a JSON array: [{"question": "...", '
          '"answer": "..."}]. Reply [] if there is nothing suitable.')

PROMPTS = {
    "direct": "Write question-answer pairs covering every fact explicitly "
              "stated in the text. Name things in full.\n\nTEXT:\n{text}",
    "indirect": "Write question-answer pairs that need inference or synthesis "
                "from the text. Each answer must be fully supported by it."
                "\n\nTEXT:\n{text}",
    "consolidate": "Combine pairs that share an entity, time period or "
                   "relationship into pairs that need several facts at once. "
                   "Add no new facts.\n\nPAIRS:\n{pairs}",
    "verify": "Check each pair against the source. A question must make sense "
              "without the source: no unresolved pronouns or 'the above'. "
              "Rewrite pairs that fail. Drop pairs that are unsupported or "
              "stay ambiguous. Return every pair you keep.\n\n"
              "SOURCE:\n{text}\n\nPAIRS:\n{pairs}",
    "entity": "For each named entity, write questions that describe it by its "
              "attributes and relationships WITHOUT naming it. The answer is "
              "the entity's name. Use one fact in some, several in others."
              "\n\nPAIRS:\n{pairs}",
    "cross": "These facts come from two related passages. Write pairs that "
             "need BOTH: complementary clues about one entity, or a property "
             "shared by different entities.\n\nPASSAGE A:\n{a}\n\n"
             "PASSAGE B:\n{b}",
}


def read_chunks(cfg, limit: int | None) -> list[dict]:
    root = cfg.input_dir
    files = sorted(p for p in root.rglob("*") if p.suffix in {".txt", ".md"})
    if not files:
        raise SystemExit(f"No .txt or .md files found in {root}/")
    step = cfg.chunk_words - cfg.overlap_words
    if step <= 0:
        raise SystemExit("overlap_words must be smaller than chunk_words")
    chunks = []
    for path in files[:limit]:
        words = path.read_text(encoding="utf-8").split()
        name = path.relative_to(root)
        group = str(name.parent if name.parent != Path(".") else name)
        for n, start in enumerate(range(0, len(words), step)):
            chunks.append({
                "id": f"{name}#{n}", "group": group,
                "text": " ".join(words[start:start + cfg.chunk_words]),
            })
            if start + cfg.chunk_words >= len(words):
                break
    return chunks


def parse_pairs(reply: str) -> list[dict]:
    """Collect every complete {question, answer} object, even if cut off."""
    decoder, pairs, i = json.JSONDecoder(), [], reply.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(reply, i)
        except json.JSONDecodeError:
            end = i + 1
        else:
            q, a = obj.get("question"), obj.get("answer")
            if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
                pairs.append({"question": q.strip(), "answer": a.strip()})
        i = reply.find("{", end)
    return pairs


class Generator:
    """Calls the model and caches each reply, so reruns skip finished work."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.llm = LLM(cfg)
        self.cache = cfg.output_file.parent / "cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.failed = 0

    def template(self, step: str) -> str:
        custom = self.cfg.prompt_dir / f"{step}.txt"
        body = custom.read_text(encoding="utf-8") if custom.exists() else PROMPTS[step]
        return body

    def run(self, step: str, fields: list[dict]) -> list[list[dict]]:
        template = self.template(step)
        prompts = [template.format(**f) + FORMAT for f in fields]
        settings = f"{self.cfg.name}|{self.cfg.temperature}|{self.cfg.max_new_tokens}"
        paths = [self.cache / (hashlib.sha256(f"{settings}|{p}".encode()).hexdigest() + ".txt")
                 for p in prompts]
        todo = [i for i, path in enumerate(paths) if not path.exists()]
        print(f"{step}: {len(prompts)} calls, {len(prompts) - len(todo)} cached")
        fresh = {}
        for start in range(0, len(todo), self.llm.batch_size):
            batch = todo[start:start + self.llm.batch_size]
            for i, reply in zip(batch, self.llm.generate([prompts[i] for i in batch])):
                fresh[i] = reply
                if parse_pairs(reply) or reply.strip() == "[]":
                    paths[i].write_text(reply, encoding="utf-8")
                else:
                    self.failed += 1   # not cached, so a rerun retries it
        return [parse_pairs(fresh[i] if i in fresh else paths[i].read_text(encoding="utf-8"))
                for i in range(len(prompts))]


def dump(pairs: list[dict]) -> str:
    return json.dumps([{"question": p["question"], "answer": p["answer"]}
                       for p in pairs], ensure_ascii=False)


def per_chunk(gen, step, chunks, pairs_by_chunk, size=30) -> dict:
    """Run a pair-based step over each chunk's pairs, a few at a time."""
    jobs = [(c, pairs_by_chunk[c["id"]][i:i + size])
            for c in chunks for i in range(0, len(pairs_by_chunk[c["id"]]), size)]
    results = gen.run(step, [{"text": c["text"], "pairs": dump(p)} for c, p in jobs])
    out = {c["id"]: [] for c in chunks}
    for (chunk, _), result in zip(jobs, results):
        out[chunk["id"]] += result
    return out


def tag(pairs, step, group, sources):
    return [{**p, "step": step, "group": group, "sources": sources} for p in pairs]


def build(cfg, chunks: list[dict], seed: int, gen: Generator) -> list[dict]:
    texts = [{"text": c["text"]} for c in chunks]
    # Steps 1 and 2: extract, then consolidate
    direct = gen.run("direct", texts)
    indirect = gen.run("indirect", texts)
    pairs = {c["id"]: d + i for c, d, i in zip(chunks, direct, indirect)}
    merged = per_chunk(gen, "consolidate", chunks, pairs)
    pairs = {k: v + merged[k] for k, v in pairs.items()}
    # Step 3: verify and rewrite
    if cfg.verify:
        pairs = per_chunk(gen, "verify", chunks, pairs, size=15)
    # Step 4: entity surfacing
    entities = per_chunk(gen, "entity", chunks, pairs)

    final = []
    for c in chunks:
        final += tag(pairs[c["id"]], "verified" if cfg.verify else "unverified",
                     c["group"], [c["id"]])
        final += tag(entities[c["id"]], "entity", c["group"], [c["id"]])

    # Step 5: cross-document synthesis, over every pair of chunks in a group
    rng = random.Random(seed)
    groups = {}
    for c in chunks:
        groups.setdefault(c["group"], []).append(c["id"])

    def sample(cid):
        pool = pairs[cid] + entities[cid]
        return dump(rng.sample(pool, min(40, len(pool))))

    jobs = [(g, a, b) for g, ids in groups.items() for a, b in combinations(ids, 2)
            if pairs[a] and pairs[b]]
    results = gen.run("cross", [{"a": sample(a), "b": sample(b)} for _, a, b in jobs])
    for (group, a, b), result in zip(jobs, results):
        final += tag(result, "cross", group, [a, b])
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="only use the first N files")
    args = parser.parse_args()

    config = Config()
    cfg = config.generator
    chunks = read_chunks(cfg, args.limit)
    print(f"{len(chunks)} chunks")
    gen = Generator(cfg)
    rows = build(cfg, chunks, config.seed, gen)

    unique = {}
    for row in rows:   # drop exact repeats of the same question and answer
        key = (row["question"].casefold(), row["answer"].casefold())
        unique.setdefault(key, row)

    cfg.output_file.parent.mkdir(parents=True, exist_ok=True)
    with cfg.output_file.open("w", encoding="utf-8") as f:
        for row in unique.values():
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    config.save(cfg.output_file.with_suffix(".config.json"))
    print(f"Wrote {len(unique)} pairs to {cfg.output_file}")
    if gen.failed:
        print(f"WARNING: {gen.failed} replies had no usable JSON. Rerun to retry.")


if __name__ == "__main__":
    main()