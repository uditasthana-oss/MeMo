"""Continual knowledge integration via model merging (Sec. 4.3, App. H.1 Tab. 12).

Implements all 6 paper methods strictly against the paper's task-vector definition:
    tau_i = phi_i - phi_0
    phi_merged = Merge(phi_0, {tau_i}_{i=1}^K; Theta)

NOTE: This fixes a bug in the authors' released `model_merging_scripts/model_merge/model.py`
where `base_dict` was loaded but NOT passed into `TaskArithmetic.merge_tensor()`, causing
source model 0 to be treated as the base model instead of `phi_0`.

Examples:
    # Single merge (paper best: TIES, rho=0.3)
    python merge.py --config configs/gpu_single.json \\
        --base Qwen/Qwen2.5-14B-Instruct \\
        --models ckpt_a ckpt_b \\
        --method ties --density 0.3

    # Full 14-configuration sweep from paper Table 12 (resumable)
    python merge.py --config configs/gpu_single.json \\
        --base Qwen/Qwen2.5-14B-Instruct \\
        --models ckpt_a ckpt_b --sweep
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil
from pathlib import Path
from typing import Any

from config import Config


# ---------------------------------------------------------------------------
# Pure tensor merge operations (float32 math, dtype-preserving return)
# ---------------------------------------------------------------------------

def _normalize_weights(n: int, weights: list[float] | None) -> list[float]:
    if weights is None:
        return [1.0 / n] * n
    if len(weights) != n:
        raise ValueError(f"Expected {n} weights, got {len(weights)}.")
    total = sum(weights)
    if total == 0:
        raise ValueError("Merge weights cannot sum to zero.")
    return [w / total for w in weights]


def _slerp(t: float, v0, v1, dot_threshold: float = 0.9995):
    import torch
    eps = 1e-8
    n0 = torch.linalg.norm(v0)
    n1 = torch.linalg.norm(v1)
    u0 = v0 / (n0 + eps)
    u1 = v1 / (n1 + eps)
    dot = (u0 * u1).sum()
    if dot.abs() > dot_threshold:
        return (1.0 - t) * v0 + t * v1
    theta_0 = torch.arccos(dot.clamp(-1.0, 1.0))
    sin_0 = torch.sin(theta_0)
    theta_t = theta_0 * t
    s0 = torch.sin(theta_0 - theta_t) / (sin_0 + eps)
    s1 = torch.sin(theta_t) / (sin_0 + eps)
    return s0 * v0 + s1 * v1


def _trim_magnitude(delta, density: float):
    import torch
    if density >= 1.0:
        return delta
    if density <= 0.0:
        return torch.zeros_like(delta)
    k = max(1, int(round(density * delta.numel())))
    flat = delta.reshape(-1)
    _, idx = torch.topk(flat.abs(), k=k, sorted=False)
    out = torch.zeros_like(flat)
    out[idx] = flat[idx]
    return out.reshape(delta.shape)


def _dare_sparsify(delta, density: float, generator=None):
    import torch
    if density >= 1.0:
        return delta
    if density <= 0.0:
        return torch.zeros_like(delta)
    probs = torch.full_like(delta, fill_value=density, dtype=torch.float32)
    mask = torch.bernoulli(probs, generator=generator)
    return (delta * mask) / density


def _elect_consensus_mask(deltas, method: str):
    import torch
    signs = deltas.sign()
    if method == "sum":
        # Magnitude-weighted majority vote (paper App. H.1 / TIES-Merging).
        elected = torch.where(deltas.sum(dim=0) >= 0, 1.0, -1.0)
    elif method == "count":
        elected = torch.where(signs.sum(dim=0) >= 0, 1.0, -1.0)
    else:
        raise ValueError(f"Unknown consensus_method '{method}'. Use 'sum' or 'count'.")
    return (signs == elected).to(deltas.dtype)


def merge_tensors(
    method: str,
    base_t,
    source_ts: list,
    weights: list[float] | None = None,
    density: float = 0.3,
    slerp_t: float = 0.5,
    consensus_method: str = "sum",
    normalize_deltas: bool = True,
    generator=None,
):
    """Merge tensors for a single parameter key, ALWAYS anchored at `base_t` (phi_0)."""
    import torch

    orig_dtype = base_t.dtype
    base = base_t.float()
    sources = [s.float() for s in source_ts]
    k = len(sources)
    if k < 2:
        raise ValueError("Merging requires at least 2 source models.")

    if method == "linear":
        w = _normalize_weights(k, weights)
        merged = sum(wi * si for wi, si in zip(w, sources))
        return merged.to(orig_dtype)

    if method == "slerp":
        if k != 2:
            raise ValueError("SLERP supports exactly 2 source models.")
        if not 0.0 <= slerp_t <= 1.0:
            raise ValueError("slerp_t must be in [0, 1].")
        # Paper App. H.1: phi_merged = phi_0 + SLERP(tau_1, tau_2; t)
        tau1 = sources[0] - base
        tau2 = sources[1] - base
        return (base + _slerp(slerp_t, tau1, tau2)).to(orig_dtype)

    # Task-vector methods: tau_i = phi_i - phi_0
    raw_weights = weights if weights is not None else [1.0] * k
    if len(raw_weights) != k:
        raise ValueError(f"Expected {k} weights, got {len(raw_weights)}.")
    deltas = [si - base for si in sources]

    if method == "task":
        # Unnormalized task arithmetic: phi_0 + sum_i lambda_i * tau_i
        mixed = sum(wi * di for wi, di in zip(raw_weights, deltas))
        return (base + mixed).to(orig_dtype)

    if method == "ties":
        sparsified = [_trim_magnitude(di, density) for di in deltas]
        weighted = torch.stack([wi * di for wi, di in zip(raw_weights, sparsified)], dim=0)
        mask = _elect_consensus_mask(weighted, consensus_method)
        mixed = (weighted * mask).sum(dim=0)
        if normalize_deltas:
            w_t = torch.tensor(raw_weights, dtype=weighted.dtype, device=weighted.device)
            while w_t.ndim < weighted.ndim:
                w_t = w_t.unsqueeze(-1)
            denom = (w_t * mask).sum(dim=0)
            denom = torch.where(denom.abs() < 1e-8, torch.ones_like(denom), denom)
            mixed = mixed / denom
        return (base + mixed).to(orig_dtype)

    if method == "dare_linear":
        sparsified = [_dare_sparsify(di, density, generator=generator) for di in deltas]
        weighted = torch.stack([wi * di for wi, di in zip(raw_weights, sparsified)], dim=0)
        mixed = weighted.sum(dim=0)
        if normalize_deltas:
            denom = sum(raw_weights) or 1.0
            mixed = mixed / denom
        return (base + mixed).to(orig_dtype)

    if method == "dare_ties":
        sparsified = [_dare_sparsify(di, density, generator=generator) for di in deltas]
        weighted = torch.stack([wi * di for wi, di in zip(raw_weights, sparsified)], dim=0)
        mask = _elect_consensus_mask(weighted, consensus_method)
        mixed = (weighted * mask).sum(dim=0)
        if normalize_deltas:
            w_t = torch.tensor(raw_weights, dtype=weighted.dtype, device=weighted.device)
            while w_t.ndim < weighted.ndim:
                w_t = w_t.unsqueeze(-1)
            denom = (w_t * mask).sum(dim=0)
            denom = torch.where(denom.abs() < 1e-8, torch.ones_like(denom), denom)
            mixed = mixed / denom
        return (base + mixed).to(orig_dtype)

    raise ValueError(f"Unknown merge method '{method}'.")


# ---------------------------------------------------------------------------
# Checkpoint I/O (safetensors single-file or sharded)
# ---------------------------------------------------------------------------

def _resolve_model_dir(model_ref: str) -> Path:
    p = Path(model_ref)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=model_ref))


def load_state_dict(model_dir: Path) -> dict[str, Any]:
    from safetensors.torch import load_file
    st_files = sorted(model_dir.glob("*.safetensors"))
    if st_files:
        state: dict[str, Any] = {}
        for f in st_files:
            state.update(load_file(str(f), device="cpu"))
        return state
    import torch
    bin_files = sorted(model_dir.glob("pytorch_model*.bin"))
    if bin_files:
        state = {}
        for f in bin_files:
            state.update(torch.load(f, map_location="cpu", weights_only=True))
        return state
    raise FileNotFoundError(f"No .safetensors or .bin weights found in {model_dir}")


def save_merged_checkpoint(
    state_dict: dict[str, Any],
    base_dir: Path,
    out_dir: Path,
    manifest: dict[str, Any],
    max_shard_size_gb: float = 5.0,
) -> Path:
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy config & tokenizer files from base checkpoint
    for item in base_dir.iterdir():
        if item.is_file() and not item.name.endswith((".safetensors", ".bin", ".pt", ".index.json")):
            if item.name not in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pt"):
                shutil.copy2(item, out_dir / item.name)

    max_bytes = int(max_shard_size_gb * 1024 ** 3)
    total_bytes = sum(t.numel() * t.element_size() for t in state_dict.values())

    if total_bytes <= max_bytes:
        save_file(state_dict, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    else:
        shards: list[dict[str, Any]] = []
        cur: dict[str, Any] = {}
        cur_bytes = 0
        for k, t in state_dict.items():
            tb = t.numel() * t.element_size()
            if cur and cur_bytes + tb > max_bytes:
                shards.append(cur)
                cur = {}
                cur_bytes = 0
            cur[k] = t
            cur_bytes += tb
        if cur:
            shards.append(cur)
        weight_map: dict[str, str] = {}
        for idx, shard in enumerate(shards, 1):
            fname = f"model-{idx:05d}-of-{len(shards):05d}.safetensors"
            save_file(shard, str(out_dir / fname), metadata={"format": "pt"})
            for k in shard:
                weight_map[k] = fname
        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weight_map}, indent=2),
            encoding="utf-8",
        )

    (out_dir / "merge_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_dir


def run_single_merge(
    base_model: str,
    source_models: list[str],
    out_dir: Path,
    method: str,
    weights: list[float] | None = None,
    density: float = 0.3,
    slerp_t: float = 0.5,
    consensus_method: str = "sum",
    normalize_deltas: bool = True,
    max_shard_size_gb: float = 5.0,
    seed: int = 42,
) -> Path:
    import torch

    manifest_file = out_dir / "merge_manifest.json"
    if manifest_file.exists():
        print(f"[merge] Skipping already-completed merge: {out_dir}")
        return out_dir

    base_dir = _resolve_model_dir(base_model)
    src_dirs = [_resolve_model_dir(m) for m in source_models]
    base_sd = load_state_dict(base_dir)
    src_sds = [load_state_dict(d) for d in src_dirs]

    # Verify parameter key compatibility
    for i, sd in enumerate(src_sds):
        missing = sorted(set(base_sd) - set(sd))
        if missing:
            raise ValueError(f"Source model {i} ({source_models[i]}) is missing keys: {missing[:5]}")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    merged_sd: dict[str, Any] = {}
    for key, base_t in base_sd.items():
        if not base_t.is_floating_point():
            merged_sd[key] = base_t.clone()
            continue
        merged_sd[key] = merge_tensors(
            method=method,
            base_t=base_t,
            source_ts=[sd[key] for sd in src_sds],
            weights=weights,
            density=density,
            slerp_t=slerp_t,
            consensus_method=consensus_method,
            normalize_deltas=normalize_deltas,
            generator=gen,
        )

    manifest = {
        "method": method,
        "base_model": base_model,
        "source_models": source_models,
        "weights": weights,
        "density": density if method in ("ties", "dare_linear", "dare_ties") else None,
        "slerp_t": slerp_t if method == "slerp" else None,
        "consensus_method": consensus_method if method in ("ties", "dare_ties") else None,
        "normalize_deltas": normalize_deltas,
        "seed": seed,
        "num_tensors": len(merged_sd),
    }
    save_merged_checkpoint(merged_sd, base_dir, out_dir, manifest, max_shard_size_gb=max_shard_size_gb)
    print(f"[merge] Saved {method} merge -> {out_dir}")
    return out_dir


def build_sweep_configs(mc) -> list[dict[str, Any]]:
    """Build the 14-configuration sweep from paper App. H.1 Table 12."""
    models = mc.source_models
    cfgs: list[dict[str, Any]] = [
        {"tag": "linear", "method": "linear", "models": models},
        {"tag": "task", "method": "task", "models": models},
    ]
    for (a_idx, b_idx) in itertools.combinations(range(len(models)), 2):
        for t in mc.sweep_slerp_t:
            cfgs.append({
                "tag": f"slerp_m{a_idx}_m{b_idx}_t{t}",
                "method": "slerp",
                "models": [models[a_idx], models[b_idx]],
                "slerp_t": t,
            })
    for method in ("ties", "dare_linear", "dare_ties"):
        for d in mc.sweep_densities:
            cfgs.append({
                "tag": f"{method}_d{d}",
                "method": method,
                "models": models,
                "density": d,
            })
    return cfgs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None, help="Path to JSON config file")
    parser.add_argument("--base", type=str, default=None, help="Base checkpoint (phi_0)")
    parser.add_argument("--models", nargs="+", default=None, help="Source checkpoints (>=2)")
    parser.add_argument("--method", choices=("linear", "task", "slerp", "ties", "dare_linear", "dare_ties"), default=None)
    parser.add_argument("--density", type=float, default=None)
    parser.add_argument("--slerp-t", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--sweep", action="store_true", help="Run all 14 merge configs from paper Table 12")
    args = parser.parse_args()

    config = Config.load(args.config)
    mc = config.merge
    if args.base:
        mc.base_model = args.base
    if args.models:
        mc.source_models = args.models
    if args.method:
        mc.method = args.method
    if args.density is not None:
        mc.density = args.density
    if args.slerp_t is not None:
        mc.slerp_t = args.slerp_t
    out_root = args.output_dir or Path(mc.output_dir)

    if len(mc.source_models) < 2:
        raise SystemExit("Merging requires at least 2 source checkpoints (--models m1 m2 ...).")

    if args.sweep:
        sweep_cfgs = build_sweep_configs(mc)
        print(f"[merge] Running sweep of {len(sweep_cfgs)} configurations into {out_root}")
        for sc in sweep_cfgs:
            run_single_merge(
                base_model=mc.base_model,
                source_models=sc["models"],
                out_dir=out_root / sc["tag"],
                method=sc["method"],
                weights=mc.weights if len(sc["models"]) == len(mc.source_models) else None,
                density=sc.get("density", mc.density),
                slerp_t=sc.get("slerp_t", mc.slerp_t),
                consensus_method=mc.consensus_method,
                normalize_deltas=mc.normalize_deltas,
                max_shard_size_gb=mc.max_shard_size_gb,
                seed=mc.seed,
            )
    else:
        tag = f"{mc.method}_d{mc.density}" if mc.method in ("ties", "dare_linear", "dare_ties") else (
            f"slerp_t{mc.slerp_t}" if mc.method == "slerp" else mc.method
        )
        run_single_merge(
            base_model=mc.base_model,
            source_models=mc.source_models,
            out_dir=out_root / tag,
            method=mc.method,
            weights=mc.weights,
            density=mc.density,
            slerp_t=mc.slerp_t,
            consensus_method=mc.consensus_method,
            normalize_deltas=mc.normalize_deltas,
            max_shard_size_gb=mc.max_shard_size_gb,
            seed=mc.seed,
        )


if __name__ == "__main__":
    main()
