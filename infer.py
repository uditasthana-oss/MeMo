"""Answer a question: the Executive interrogates the Memory model.

    python infer.py "Who is Linda to Earl?"
    python infer.py "..." --checkpoint checkpoints/memory/epoch-2
"""
import argparse
import json

from config import Config
from llm import LLM


def first_json(reply: str, kind: type):
    """Return the first JSON value of the wanted type in a reply, or None."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(reply):
        if ch in "[{":
            try:
                value, _ = decoder.raw_decode(reply, i)
            except json.JSONDecodeError:
                continue
            if isinstance(value, kind):
                return value
    return None


class MeMo:
    def __init__(self, config: Config, checkpoint=None):
        self.cfg = config.executive
        self.executive = LLM(self.cfg)
        self.memory = LLM(config.memory,
                          model_path=str(checkpoint or config.memory.checkpoint_dir))

    def ask_executive(self, prompt: str, temperature: float) -> str:
        return self.executive.generate([prompt], temperature=temperature)[0]

    def ask_memory(self, questions: list[str], temperature: float) -> list[str]:
        answers = self.memory.generate(questions, temperature=temperature)
        return [f"Q: {q}\nA: {a}" for q, a in zip(questions, answers)]

    def answer(self, question: str) -> tuple[str, list[str]]:
        # Stage 1: grounding
        reply = self.ask_executive(
            "Break this question into short, self-contained sub-questions, one "
            "per clue. Reply with only a JSON array of strings.\n\n"
            f"QUESTION: {question}", 0.4)
        subs = [s for s in (first_json(reply, list) or []) if isinstance(s, str)]
        log = self.ask_memory(subs or [question], 0.1)

        def context():
            return f"QUESTION: {question}\n\nNOTES:\n" + "\n".join(log)

        # Stage 2: entity identification
        entity, confirmed = None, False
        for _ in range(self.cfg.entity_turns):
            step = first_json(self.ask_executive(
                context() + "\n\nThe notes come from an imperfect memory. Find "
                "the main entity the question is about. Reply with only JSON: "
                '{"question": "..."} to check a candidate, {"entity": "..."} '
                'once you are sure, or {"none": true} if there is no such entity.',
                0.4), dict) or {}
            if step.get("entity"):
                entity, confirmed = step["entity"], True
                break
            if not step.get("question"):
                break
            log += self.ask_memory([str(step["question"])], 0.1)
        else:   # budget used up: take a best guess
            step = first_json(self.ask_executive(
                context() + '\n\nReply with only {"entity": "..."}, your best guess.',
                0.4), dict) or {}
            entity = step.get("entity")

        # Stage 3: answer seeking (skipped if there is no candidate)
        if entity:
            for _ in range(self.cfg.answer_turns):
                status = "confirmed" if confirmed else "an unconfirmed guess"
                step = first_json(self.ask_executive(
                    context() + f"\n\nEntity: {entity} ({status}). Reply with only "
                    'JSON: {"question": "..."} to get a missing fact, or '
                    '{"done": true}. If the entity is wrong, add "entity" with '
                    "the replacement.", 1.0), dict) or {}
                if step.get("entity") and step["entity"] != entity:
                    entity, confirmed = step["entity"], False
                if not step.get("question"):
                    break
                log += self.ask_memory([str(step["question"])], 0.3)

        final = self.ask_executive(
            context() + "\n\nAnswer the question briefly from the notes. If they "
            "are not enough or contradict each other, say so.", 0.3)
        return final, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    answer, log = MeMo(Config(), args.checkpoint).answer(args.question)
    print("\n".join(log))
    print(f"\nANSWER: {answer}")


if __name__ == "__main__":
    main()