"""Supervised Fine-Tuning (SFT) of the MeMo Memory model (Sec. 4.2, App. F, App. O).

Supports:
  - Full SFT (default, matches paper App. F Table 10-11)
  - Optional LoRA SFT (matches paper App. O Table 18-19)
  - Answer-only cross-entropy loss masking (paper Sec. 4.2)
  - Validation split + JSONL metrics log (<output_dir>/metrics.jsonl)
  - Full checkpoint resume (model, optimizer, scheduler, RNG, epoch, step)
  - CPU (fp32, adamw_torch), single GPU (bf16/fp16, fused AdamW), and
    multi-GPU DDP / DeepSpeed ZeRO-2 via `accelerate launch`

Examples:
    # CPU smoke test
    python train.py --config configs/smoke_cpu.json

    # Single local GPU
    python train.py --config configs/gpu_single.json

    # Multi-GPU DeepSpeed ZeRO-2 (paper setup)
    accelerate launch --config_file configs/accelerate_zero2.yaml \\
        train.py --config configs/gpu_multi_deepspeed.json

    # Resume after interruption
    python train.py --config configs/gpu_single.json --resume latest
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any

from config import Config, TrainConfig


# ---------------------------------------------------------------------------
# Tokenization & answer-only loss masking (paper Sec. 4.2)
# ---------------------------------------------------------------------------

def encode_qa(row: dict[str, Any], tokenizer, max_len: int) -> tuple[list[int], list[int]] | None:
    """Return (input_ids, labels) where ONLY answer tokens contribute to the loss."""
    q = row["question"]
    a = row["answer"]
    if getattr(tokenizer, "chat_template", None):
        user = {"role": "user", "content": q}
        reply = {"role": "assistant", "content": a}
        prompt_text = tokenizer.apply_chat_template(
            [user], tokenize=False, add_generation_prompt=True
        )
        full_text = tokenizer.apply_chat_template(
            [user, reply], tokenize=False, add_generation_prompt=False
        )
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        if full_ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError(
                "Chat template tokenization prefix mismatch: prompt_ids is not a prefix "
                "of full_ids. Check tokenizer chat_template or add custom encoding."
            )
    else:
        # Fallback for tokenizers without a chat template (e.g. tiny synthetic CPU models).
        prompt_text = f"USER: {q}\nASSISTANT: "
        answer_text = f"{a}{tokenizer.eos_token or ''}"
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
        full_ids = prompt_ids + answer_ids

    if len(full_ids) <= len(prompt_ids):
        return None
    if len(full_ids) > max_len:
        return None

    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return full_ids, labels


def load_examples(data_path: Path, tokenizer, t: TrainConfig) -> tuple[list[tuple[list[int], list[int]]], dict[str, int]]:
    if not data_path.exists():
        raise SystemExit(f"Training data file not found: {data_path}")
    seen: set[tuple[str, str]] = set()
    examples: list[tuple[list[int], list[int]]] = []
    stats = {"total": 0, "skipped_type": 0, "skipped_dedup": 0, "skipped_len_or_empty": 0, "kept": 0}

    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            stats["total"] += 1
            if t.crossdoc_only and row.get("step") != "cross" and row.get("type") != "crossdoc":
                stats["skipped_type"] += 1
                continue
            q = (row.get("question") or "").strip()
            a = (row.get("answer") or "").strip()
            if not q or not a:
                stats["skipped_len_or_empty"] += 1
                continue
            if t.deduplicate_questions:
                key = (row.get("doc_id", ""), q.casefold())
                if key in seen:
                    stats["skipped_dedup"] += 1
                    continue
                seen.add(key)
            enc = encode_qa({"question": q, "answer": a}, tokenizer, t.max_seq_length)
            if enc is None:
                stats["skipped_len_or_empty"] += 1
                continue
            examples.append(enc)

    stats["kept"] = len(examples)
    return examples, stats


# ---------------------------------------------------------------------------
# Helpers: scheduler, RNG, checkpoints, metrics
# ---------------------------------------------------------------------------

def make_scheduler(optimizer, total_steps: int, warmup_steps: int, kind: str):
    import torch

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if kind == "constant_with_warmup":
            return 1.0
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        if kind == "linear":
            return max(0.0, 1.0 - progress)
        if kind == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        raise ValueError(f"Unknown lr_scheduler '{kind}'. Use constant_with_warmup, cosine, or linear.")

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def resolve_latest_checkpoint(output_dir: Path) -> Path | None:
    if not output_dir.exists():
        return None
    candidates = []
    for p in output_dir.iterdir():
        if p.is_dir() and (p / "trainer_state.json").exists():
            state = json.loads((p / "trainer_state.json").read_text(encoding="utf-8"))
            # Break ties on global_step by preferring step-*/epoch-* over best/.
            tie_break = 0 if p.name == "best" else 1
            candidates.append((state.get("global_step", -1), tie_break, p))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1], x[2].name))
    return candidates[-1][2]


def save_rng_state(path: Path) -> None:
    import torch
    state = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    torch.save(state, path)


def load_rng_state(path: Path) -> None:
    import torch
    if not path.exists():
        return
    state = torch.load(path, map_location="cpu", weights_only=False)
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def append_metric(metrics_file: Path, record: dict[str, Any]) -> None:
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with metrics_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def prune_step_checkpoints(output_dir: Path, keep_last: int) -> None:
    if keep_last <= 0:
        return
    step_dirs = []
    for p in output_dir.iterdir():
        if p.is_dir() and p.name.startswith("step-"):
            try:
                step_dirs.append((int(p.name.split("-", 1)[1]), p))
            except ValueError:
                continue
    step_dirs.sort(key=lambda x: x[0])
    for _, old in step_dirs[:-keep_last]:
        shutil.rmtree(old, ignore_errors=True)


def evaluate_loss(model, loader, device, amp_dtype, is_cuda: bool) -> float:
    import torch
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            active = (batch["labels"] != -100).sum().item()
            if active == 0:
                continue
            if amp_dtype is not None and is_cuda:
                with torch.autocast("cuda", dtype=amp_dtype):
                    loss = model(**batch).loss
            else:
                loss = model(**batch).loss
            total_loss += loss.item() * active
            total_tokens += active
    model.train()
    return total_loss / max(1, total_tokens)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(config: Config) -> dict[str, Any]:
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    mem = config.memory
    t = mem.train
    data_path = Path(t.data_file or config.generator.output_file)
    output_dir = Path(t.output_dir or mem.checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = output_dir / "metrics.jsonl"

    # Optional Accelerate / DDP / DeepSpeed ZeRO-2 integration
    accelerator = None
    if t.use_accelerate:
        from accelerate import Accelerator
        mixed = "no" if t.precision == "fp32" else t.precision
        accelerator = Accelerator(
            gradient_accumulation_steps=t.grad_accum,
            mixed_precision=mixed,
        )
        device = accelerator.device
        is_main = accelerator.is_main_process
        is_cuda = device.type == "cuda"
    else:
        if mem.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(mem.device)
        is_main = True
        is_cuda = device.type == "cuda"

    if t.optimizer == "adamw_torch_fused" and not is_cuda:
        raise SystemExit(
            "adamw_torch_fused requires CUDA. Set memory.train.optimizer='adamw_torch' "
            "and precision='fp32' (e.g. use --config configs/smoke_cpu.json)."
        )
    if t.precision == "bf16" and is_cuda and not torch.cuda.is_bf16_supported():
        raise SystemExit("CUDA device does not support bf16; set precision='fp16' or 'fp32'.")

    amp_dtype = None
    if t.precision == "bf16" and is_cuda:
        amp_dtype = torch.bfloat16
    elif t.precision == "fp16" and is_cuda:
        amp_dtype = torch.float16

    set_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(mem.name, trust_remote_code=mem.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    examples, data_stats = load_examples(data_path, tokenizer, t)
    if is_main:
        print(f"[train] Data stats from {data_path}: {data_stats}")
    if not examples:
        raise SystemExit("No usable training examples found.")

    # Deterministic train/val split
    rng = random.Random(config.seed)
    indices = list(range(len(examples)))
    rng.shuffle(indices)
    if t.val_split > 0 and len(examples) >= 2:
        val_count = max(1, int(round(len(examples) * t.val_split)))
        val_count = min(val_count, len(examples) - 1)
        val_examples = [examples[i] for i in indices[:val_count]]
        train_examples = [examples[i] for i in indices[val_count:]]
    else:
        val_examples = []
        train_examples = [examples[i] for i in indices]

    if is_main:
        print(f"[train] Split: {len(train_examples)} train / {len(val_examples)} val")

    def collate(batch):
        ids = pad_sequence([torch.tensor(i, dtype=torch.long) for i, _ in batch], batch_first=True, padding_value=pad_id)
        labels = pad_sequence([torch.tensor(l, dtype=torch.long) for _, l in batch], batch_first=True, padding_value=-100)
        mask = pad_sequence([torch.ones(len(i), dtype=torch.long) for i, _ in batch], batch_first=True, padding_value=0)
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}

    train_loader = DataLoader(
        train_examples, batch_size=t.batch_size, shuffle=True,
        collate_fn=collate, num_workers=t.num_workers,
    )
    val_loader = (
        DataLoader(val_examples, batch_size=t.batch_size, shuffle=False, collate_fn=collate)
        if val_examples else None
    )

    # Load model: keep master weights in fp32 for non-accelerate single-GPU autocast,
    # or match bf16 under accelerate/DeepSpeed to reduce VRAM.
    model_dtype = torch.float32 if not t.use_accelerate else (amp_dtype or torch.float32)
    load_kwargs: dict[str, Any] = {
        "trust_remote_code": mem.trust_remote_code,
        "attn_implementation": t.attention,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(mem.name, dtype=model_dtype, **load_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(mem.name, torch_dtype=model_dtype, **load_kwargs)

    model.config.use_cache = False
    if t.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Optional LoRA (paper App. O)
    effective_lr = t.learning_rate
    if t.lora.enabled:
        from peft import LoraConfig, get_peft_model
        lora_cfg = LoraConfig(
            r=t.lora.r,
            lora_alpha=t.lora.alpha,
            lora_dropout=t.lora.dropout,
            bias=t.lora.bias,
            target_modules=t.lora.target_modules,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        effective_lr = t.lora.learning_rate
        if is_main:
            model.print_trainable_parameters()

    if accelerator is None:
        model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=effective_lr,
        weight_decay=t.weight_decay,
        fused=(t.optimizer == "adamw_torch_fused"),
    )

    updates_per_epoch = max(1, math.ceil(len(train_loader) / max(1, t.grad_accum)))
    total_steps = updates_per_epoch * t.epochs
    warmup_steps = max(1, int(round(t.warmup_ratio * total_steps))) if t.warmup_ratio > 0 else 0
    scheduler = make_scheduler(optimizer, total_steps, warmup_steps, t.lr_scheduler)

    if accelerator is not None:
        model, optimizer, train_loader, scheduler = accelerator.prepare(
            model, optimizer, train_loader, scheduler
        )
        if val_loader is not None:
            val_loader = accelerator.prepare(val_loader)

    # Resolve resume checkpoint
    start_epoch = 1
    start_batch = 0
    global_step = 0
    best_val_loss = float("inf")
    resume_path: Path | None = None
    if t.resume_from:
        if t.resume_from.lower() == "latest":
            resume_path = resolve_latest_checkpoint(output_dir)
            if is_main and resume_path is None:
                print("[train] --resume latest: no prior checkpoint found, starting fresh.")
        else:
            resume_path = Path(t.resume_from)
            if not resume_path.exists():
                raise SystemExit(f"Resume checkpoint not found: {resume_path}")

    if resume_path is not None:
        state_file = resume_path / "trainer_state.json"
        if not state_file.exists():
            raise SystemExit(f"Checkpoint {resume_path} is missing trainer_state.json for resumption.")
        state = json.loads(state_file.read_text(encoding="utf-8"))
        start_epoch = int(state["epoch"])
        start_batch = int(state["batch_in_epoch"])
        global_step = int(state["global_step"])
        best_val_loss = float(state.get("best_val_loss", float("inf")))
        if start_batch >= len(train_loader):
            start_epoch += 1
            start_batch = 0

        if accelerator is not None and (resume_path / "accelerate_state").exists():
            accelerator.load_state(str(resume_path / "accelerate_state"))
        else:
            # Restore weights, optimizer, scheduler, RNG
            if t.lora.enabled:
                from peft import set_peft_model_state_dict
                from safetensors.torch import load_file
                adapter_file = resume_path / "adapter_model.safetensors"
                if adapter_file.exists():
                    set_peft_model_state_dict(model, load_file(str(adapter_file), device=str(device)))
            else:
                reloaded = AutoModelForCausalLM.from_pretrained(str(resume_path), trust_remote_code=mem.trust_remote_code)
                model.load_state_dict(reloaded.state_dict())
                del reloaded
            opt_file = resume_path / "optimizer.pt"
            sch_file = resume_path / "scheduler.pt"
            if opt_file.exists():
                optimizer.load_state_dict(torch.load(opt_file, map_location=device, weights_only=False))
            if sch_file.exists():
                scheduler.load_state_dict(torch.load(sch_file, map_location="cpu", weights_only=False))
            load_rng_state(resume_path / "rng_state.pt")

        if is_main:
            print(
                f"[train] Resumed from {resume_path}: next epoch={start_epoch}, "
                f"batch={start_batch}, global_step={global_step}"
            )

    def save_checkpoint(tag: str, epoch: int, batch_in_epoch: int) -> Path:
        ckpt_dir = output_dir / tag
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if accelerator is not None:
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                unwrapped = accelerator.unwrap_model(model)
                unwrapped.save_pretrained(str(ckpt_dir))
                tokenizer.save_pretrained(str(ckpt_dir))
            accelerator.save_state(str(ckpt_dir / "accelerate_state"))
        else:
            model.save_pretrained(str(ckpt_dir))
            tokenizer.save_pretrained(str(ckpt_dir))
            torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")
            torch.save(scheduler.state_dict(), ckpt_dir / "scheduler.pt")
            save_rng_state(ckpt_dir / "rng_state.pt")

        if is_main:
            state = {
                "epoch": epoch,
                "batch_in_epoch": batch_in_epoch,
                "global_step": global_step,
                "best_val_loss": best_val_loss,
                "lora_enabled": t.lora.enabled,
                "timestamp": time.time(),
            }
            (ckpt_dir / "trainer_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        return ckpt_dir

    # Training loop
    model.train()
    last_train_loss = None
    last_val_loss = None
    for epoch in range(start_epoch, t.epochs + 1):
        running = 0.0
        batches_seen = 0
        skip_batches = start_batch if epoch == start_epoch else 0

        for n, batch in enumerate(train_loader, 1):
            if n <= skip_batches:
                continue
            if accelerator is not None:
                with accelerator.accumulate(model):
                    outputs = model(**batch)
                    loss = outputs.loss
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(trainable_params, t.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    step_done = accelerator.sync_gradients
                loss_val = loss.detach().item()
            else:
                batch = {k: v.to(device) for k, v in batch.items()}
                group_start = ((n - 1) // t.grad_accum) * t.grad_accum
                group_size = min(t.grad_accum, len(train_loader) - group_start)
                if amp_dtype is not None and is_cuda:
                    with torch.autocast("cuda", dtype=amp_dtype):
                        loss = model(**batch).loss
                else:
                    loss = model(**batch).loss
                (loss / group_size).backward()
                loss_val = loss.detach().item()
                step_done = (n % t.grad_accum == 0 or n == len(train_loader))
                if step_done:
                    torch.nn.utils.clip_grad_norm_(trainable_params, t.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            running += loss_val
            batches_seen += 1
            last_train_loss = running / batches_seen

            if step_done:
                global_step += 1
                if is_main and (global_step % max(1, t.log_every) == 0 or n == len(train_loader)):
                    lr_now = scheduler.get_last_lr()[0]
                    rec = {
                        "type": "train",
                        "epoch": epoch,
                        "batch": n,
                        "total_batches": len(train_loader),
                        "global_step": global_step,
                        "loss": round(last_train_loss, 6),
                        "lr": lr_now,
                    }
                    append_metric(metrics_file, rec)
                    print(
                        f"epoch {epoch}/{t.epochs} batch {n}/{len(train_loader)} "
                        f"step {global_step}/{total_steps} loss {last_train_loss:.4f} lr {lr_now:.2e}"
                    )
                if t.save_every_steps > 0 and global_step % t.save_every_steps == 0 and n < len(train_loader):
                    save_checkpoint(f"step-{global_step}", epoch, n)
                    if is_main:
                        prune_step_checkpoints(output_dir, t.keep_last_step_checkpoints)

        # Validation at end of epoch
        if val_loader is not None:
            val_loss = evaluate_loss(model, val_loader, device, amp_dtype, is_cuda)
            last_val_loss = val_loss
            if is_main:
                append_metric(metrics_file, {
                    "type": "eval",
                    "epoch": epoch,
                    "global_step": global_step,
                    "val_loss": round(val_loss, 6),
                })
                print(f"epoch {epoch}/{t.epochs} val_loss {val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint("best", epoch, len(train_loader))

        save_checkpoint(f"epoch-{epoch}", epoch, len(train_loader))

    # Save final weights at output_dir root (compatible with baseline infer.py path)
    if accelerator is not None:
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            unwrapped = accelerator.unwrap_model(model)
            unwrapped.save_pretrained(str(output_dir))
            tokenizer.save_pretrained(str(output_dir))
    else:
        model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

    summary = {
        "model_name": mem.name,
        "data_file": str(data_path),
        "data_stats": data_stats,
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "epochs": t.epochs,
        "global_step": global_step,
        "final_train_loss": last_train_loss,
        "final_val_loss": last_val_loss,
        "best_val_loss": None if best_val_loss == float("inf") else best_val_loss,
        "lora_enabled": t.lora.enabled,
        "device": str(device),
        "precision": t.precision,
        "optimizer": t.optimizer,
    }
    if is_main:
        config.save(output_dir / "run_config.json")
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[train] Finished. Summary: {summary}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="Path to JSON config file")
    parser.add_argument("--data", type=str, default=None, help="Override training JSONL path")
    parser.add_argument("--output-dir", type=str, default=None, help="Override checkpoint output directory")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint dir or 'latest'")
    parser.add_argument("--use-lora", action="store_true", help="Enable LoRA SFT (App. O)")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per-device batch size")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override grad accumulation steps")
    args = parser.parse_args()

    config = Config.load(args.config)
    t = config.memory.train
    if args.data:
        t.data_file = args.data
    if args.output_dir:
        t.output_dir = args.output_dir
    if args.resume:
        t.resume_from = args.resume
    if args.use_lora:
        t.lora.enabled = True
    if args.epochs is not None:
        t.epochs = args.epochs
    if args.lr is not None:
        if t.lora.enabled:
            t.lora.learning_rate = args.lr
        else:
            t.learning_rate = args.lr
    if args.batch_size is not None:
        t.batch_size = args.batch_size
    if args.grad_accum is not None:
        t.grad_accum = args.grad_accum

    train(config)


if __name__ == "__main__":
    main()
