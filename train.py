"""Fine-tune the Memory model on the QnA pairs (single GPU).

    python train.py
Saves checkpoints/memory/epoch-1, epoch-2, ... and the last one in
checkpoints/memory itself.
"""
import json

from config import Config


def encode(row: dict, tokenizer, max_len: int):
    """Return (input_ids, labels). Only the answer contributes to the loss."""
    user = {"role": "user", "content": row["question"]}
    reply = {"role": "assistant", "content": row["answer"]}
    prompt = tokenizer.apply_chat_template([user], tokenize=False,
                                           add_generation_prompt=True)
    full = tokenizer.apply_chat_template([user, reply], tokenize=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    if ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("This chat template needs its own encoding.")
    if len(ids) > max_len:
        return None   # skip rather than train on a cut-off answer
    labels = [-100] * len(prompt_ids) + ids[len(prompt_ids):]
    return ids, labels


def main():
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    config = Config()
    mem, t = config.memory, config.memory.train
    set_seed(config.seed)
    if t.optimizer != "adamw_torch_fused" or t.precision != "bf16":
        raise SystemExit("train.py only implements fused AdamW with bf16.")

    tokenizer = AutoTokenizer.from_pretrained(mem.name)
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id

    with config.generator.output_file.open(encoding="utf-8") as f:
        examples = [encode(json.loads(line), tokenizer, t.max_seq_length) for line in f]
    total = len(examples)
    examples = [e for e in examples if e]
    print(f"{len(examples)} examples ({total - len(examples)} too long, skipped)")
    if not examples:
        raise SystemExit("Nothing to train on.")

    def collate(batch):
        ids = pad_sequence([torch.tensor(i) for i, _ in batch], batch_first=True,
                           padding_value=pad)
        labels = pad_sequence([torch.tensor(l) for _, l in batch], batch_first=True,
                              padding_value=-100)
        mask = pad_sequence([torch.ones(len(i), dtype=torch.long) for i, _ in batch],
                            batch_first=True)
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}

    loader = DataLoader(examples, batch_size=t.batch_size, shuffle=True,
                        collate_fn=collate)

    # Weights stay in fp32; the forward pass runs in bf16.
    model = AutoModelForCausalLM.from_pretrained(
        mem.name, torch_dtype=torch.float32, attn_implementation=t.attention
    ).to("cuda")
    model.config.use_cache = False
    if t.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=t.learning_rate,
                                  weight_decay=t.weight_decay, fused=True)
    updates_per_epoch = -(-len(loader) // t.grad_accum)
    warmup = max(1, int(t.warmup_ratio * updates_per_epoch * t.epochs))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warmup))

    for epoch in range(1, t.epochs + 1):
        running = 0.0
        for n, batch in enumerate(loader, 1):
            batch = {k: v.to("cuda") for k, v in batch.items()}
            group_start = (n - 1) // t.grad_accum * t.grad_accum
            group_size = min(t.grad_accum, len(loader) - group_start)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            (loss / group_size).backward()
            running += loss.item()
            if n % t.grad_accum == 0 or n == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), t.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            if n % 50 == 0 or n == len(loader):
                print(f"epoch {epoch} batch {n}/{len(loader)} loss {running / n:.4f}")
        out = mem.checkpoint_dir / f"epoch-{epoch}"
        model.save_pretrained(out)
        tokenizer.save_pretrained(out)

    model.save_pretrained(mem.checkpoint_dir)
    tokenizer.save_pretrained(mem.checkpoint_dir)
    config.save(mem.checkpoint_dir / "run_config.json")


if __name__ == "__main__":
    main()