"""Compare MeMo with baselines on questions you wrote yourself.

    python evaluate.py
    python evaluate.py --modes memo --checkpoint checkpoints/memory/epoch-2

data/eval/questions.jsonl, one per line ("sources" are paths inside data/raw):
    {"question": "...", "answer": "...", "sources": ["project_x/spec.txt"]}
"""
import argparse
import json
import math
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

from config import Config
from data_conversion import read_chunks
from infer import MeMo
from llm import LLM

MAX_CONTEXT_WORDS = 12000


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.texts, self.k1, self.b = texts, k1, b
        self.docs = [Counter(tokens(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.average = sum(self.lengths) / len(self.docs) or 1
        self.df = Counter(w for d in self.docs for w in d)

    def search(self, query: str, k: int = 9) -> list[str]:
        def score(i):
            doc, total = self.docs[i], 0.0
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average)
            for w in set(tokens(query)):
                if w in doc:
                    idf = math.log(1 + (len(self.docs) - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    total += idf * doc[w] * (self.k1 + 1) / (doc[w] + norm)
            return total
        best = sorted(range(len(self.docs)), key=score, reverse=True)[:k]
        return [self.texts[i] for i in best]


def with_context(executive, question: str, passages: list[str]) -> str:
    words = " ".join(passages).split()
    if len(words) > MAX_CONTEXT_WORDS:
        print(f"  note: context cut from {len(words)} words")
    context = " ".join(words[:MAX_CONTEXT_WORDS])
    prompt = f"CONTEXT:\n{context}\n\n" if context else ""
    prompt += f"Answer briefly.\nQUESTION: {question}"
    return executive.generate([prompt], temperature=0.3)[0]


def judge(executive, item: dict, answer: str) -> bool:
    verdict = executive.generate([
        "Does the response give the same answer as the reference? Reply with "
        f"only YES or NO.\n\nQuestion: {item['question']}\n"
        f"Reference: {item['answer']}\nResponse: {answer}"], temperature=0.0)[0]
    return verdict.strip().upper().startswith("YES")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=Path("data/eval/questions.jsonl"))
    parser.add_argument("--modes", nargs="+", default=["none", "bm25", "gold", "memo"],
                        choices=["none", "bm25", "gold", "memo"])
    parser.add_argument("--checkpoint")
    args = parser.parse_args()

    config = Config()
    lines = args.questions.read_text(encoding="utf-8").splitlines()
    items = [json.loads(line) for line in lines if line.strip()]
    if not items:
        raise SystemExit("The questions file is empty.")
    executive = LLM(config.executive)
    if "bm25" in args.modes:   # smaller chunks than data conversion uses
        small = replace(config.generator, chunk_words=500, overlap_words=50)
        index = BM25([c["text"] for c in read_chunks(small, None)])
    if "memo" in args.modes:
        memo = MeMo(config, args.checkpoint)

    results, correct = [], Counter()
    for n, item in enumerate(items, 1):
        print(f"question {n}/{len(items)}")
        q = item["question"]
        for mode in args.modes:
            if mode == "none":
                answer = with_context(executive, q, [])
            elif mode == "bm25":
                answer = with_context(executive, q, index.search(q))
            elif mode == "gold":
                root = config.generator.input_dir
                answer = with_context(executive, q, [
                    (root / s).read_text(encoding="utf-8") for s in item["sources"]])
            else:
                answer, _ = memo.answer(q)
            ok = judge(executive, item, answer)
            correct[mode] += ok
            results.append({"mode": mode, "question": q, "answer": answer,
                            "reference": item["answer"], "correct": ok})

    out = args.questions.with_name("results.jsonl")
    with out.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    for mode in args.modes:
        print(f"{mode:6s} {correct[mode]}/{len(items)} = {correct[mode] / len(items):.1%}")
    print(f"Details in {out}")


if __name__ == "__main__":
    main()