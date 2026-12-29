"""Unified configuration for MeMo (Memory as a Model, arXiv:2605.15156v2).

All scripts accept `--config <path.json>`. API keys are NEVER stored in config
files — only the environment variable name (`api_key_env`).

Preset configs live under `configs/`:
  - configs/smoke_cpu.json           Tiny CPU-only config for local verification
  - configs/gpu_single.json          Single local GPU (bf16, sdpa/flash-attn)
  - configs/gpu_multi_deepspeed.json Multi-GPU DeepSpeed ZeRO-2 (paper settings)
  - configs/api_remote_gpu.json      Hosted APIs + remote/rented GPU memory model
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


def resolve_api_key(env_name: str | None) -> str:
    """Read an API key from an environment variable with a clear error message."""
    if not env_name:
        return "EMPTY"
    value = os.environ.get(env_name)
    if not value:
        raise RuntimeError(
            f"Environment variable '{env_name}' is not set or empty. "
            f"Export it before running (e.g. `export {env_name}=...`)."
        )
    return value


def _from_dict(cls: type, data: dict[str, Any] | None) -> Any:
    """Recursively instantiate a dataclass from a JSON dict, rejecting unknown keys."""
    if data is None:
        return cls()
    valid = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(valid))
    if unknown:
        raise ValueError(f"Unknown config key(s) for {cls.__name__}: {unknown}")
    kwargs: dict[str, Any] = {}
    for name, f in valid.items():
        if name not in data:
            continue
        val = data[name]
        # Resolve nested dataclass fields explicitly by field default factory type
        default_factory = f.default_factory
        if isinstance(val, dict) and default_factory is not MISSING_FACTORY:
            probe = default_factory()
            if is_dataclass(probe):
                kwargs[name] = _from_dict(type(probe), val)
                continue
        kwargs[name] = val
    return cls(**kwargs)


from dataclasses import MISSING as MISSING_FACTORY  # noqa: E402


@dataclass
class ModelConfig:
    """Settings for any role (generator, memory, executive, or judge)."""
    name: str = ""
    api_base: str | None = None          # None => load locally via transformers
    api_key_env: str | None = None       # env var name only, NEVER the secret
    temperature: float = 0.2
    top_p: float = 0.95
    max_new_tokens: int = 1024
    device: str = "auto"                 # "auto" | "cpu" | "cuda" | "cuda:0" | "mps"
    dtype: str = "auto"                  # "auto" | "float32" | "bfloat16" | "float16"
    trust_remote_code: bool = False
    timeout: float = 120.0
    max_retries: int = 5
    batch_size: int = 8
    workers: int = 8
    extra_body: dict[str, Any] = field(default_factory=dict)


@dataclass
class GeneratorConfig(ModelConfig):
    """5-step reflection QA synthesis pipeline (paper Sec. 4.1, Alg. 1, App. D)."""
    name: str = "Qwen/Qwen2.5-32B-Instruct"
    temperature: float = 0.7
    max_new_tokens: int = 4096
    input_dir: str = "data/raw"
    output_file: str = "data/qa/reflections.jsonl"
    steps_dir: str = "data/qa/steps"
    cache_dir: str = "data/qa/cache"
    prompt_dir: str = "prompts"
    # Chunking (App. D Tab. 7: NarrativeQA 6400w / 640w overlap; short docs stay 1 chunk)
    chunk_words: int = 6400
    overlap_words: int = 640
    extract_metadata_date: bool = True
    num_sampling_epochs: int = 1
    # Step 2: consolidation (0 => send entire chunk/doc QA set at once, per Alg. 1)
    consolidate_min_pairs: int = 2
    consolidate_max_pairs_per_call: int = 0
    # Step 3: self-containment verification & iterative rewriting (ref repo MAX_FIX_ATTEMPTS=5)
    verify: bool = True
    max_fix_attempts: int = 5
    # Step 4: entity surfacing (always aggregates ALL verified pairs per chunk/doc)
    entity_min_pairs: int = 1
    # Step 5: cross-document synthesis (anchor vs all other docs in group, Type A + Type B)
    cross_min_docs_with_qa: int = 2
    cross_max_other_qa_per_batch: int = 20
    include_source_qa_pairs: bool = True
    # Post-hoc leak filter (Sec. 4.1: no doc IDs/watermarks/references in Q or A)
    drop_doc_references: bool = True


@dataclass
class LoRAConfig:
    """Optional LoRA SFT configuration (paper App. O, Tab. 18-19)."""
    enabled: bool = False
    r: int = 16                          # paper: 16 for 14B, 8 for 1-2B
    alpha: int = 32                      # paper: 32 for 14B, 16 for 1-2B
    dropout: float = 0.05
    bias: str = "none"
    # For LFM2.5 hybrid models, override with:
    # ["q_proj", "k_proj", "v_proj", "out_proj", "w1", "w3", "w2", "in_proj"]
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    )
    learning_rate: float = 2e-4          # paper Tab. 18


@dataclass
class TrainConfig:
    """SFT settings for the Memory model (paper Sec. 4.2, App. F Tab. 10-11, App. O)."""
    data_file: str | None = None         # defaults to generator.output_file
    output_dir: str | None = None        # defaults to memory.checkpoint_dir
    resume_from: str | None = None       # checkpoint dir or "latest"
    learning_rate: float = 2e-5
    epochs: int = 3
    batch_size: int = 8                  # per device
    grad_accum: int = 4                  # effective batch = batch_size * grad_accum * world_size
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    lr_scheduler: str = "constant_with_warmup"  # "constant_with_warmup" | "cosine" | "linear"
    max_grad_norm: float = 1.0
    max_seq_length: int = 8096
    optimizer: str = "adamw_torch_fused" # "adamw_torch_fused" | "adamw_torch"
    precision: str = "bf16"              # "bf16" | "fp16" | "fp32"
    attention: str = "sdpa"              # "flash_attention_2" | "sdpa" | "eager"
    gradient_checkpointing: bool = True
    use_accelerate: bool = False         # enable for DDP / DeepSpeed ZeRO-2 launch
    val_split: float = 0.02              # 0.0 disables validation loss
    log_every: int = 50
    save_every_steps: int = 0            # 0 => save every epoch only
    keep_last_step_checkpoints: int = 2
    deduplicate_questions: bool = False
    crossdoc_only: bool = False
    num_workers: int = 0
    lora: LoRAConfig = field(default_factory=LoRAConfig)


@dataclass
class MemoryConfig(ModelConfig):
    """Dedicated parametric Memory model (paper Sec. 4.2 & 4.4)."""
    name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    temperature: float = 0.1
    max_new_tokens: int = 512
    checkpoint_dir: str = "checkpoints/memory"
    train: TrainConfig = field(default_factory=TrainConfig)


@dataclass
class ExecutiveConfig(ModelConfig):
    """Frozen Executive model driving the 3-stage protocol (App. J.1 Tab. 14-15)."""
    name: str = "Qwen/Qwen2.5-32B-Instruct"
    temperature: float = 0.4
    max_new_tokens: int = 2048
    prompt_dir: str = "prompts/executive"
    protocol: str = "structured"         # "structured" | "unstructured" | "single_turn"
    # Stage budgets (App. J.1 & J.2 Tab. 16)
    entity_turns: int = 7
    answer_turns: int = 8
    unstructured_turns: int = 15
    dead_end_threshold: int = 2          # ref repo prompt default=2; .sh uses 3
    skip_entity_pinning: bool = False
    # Per-stage temperatures (App. J.1 Tab. 14)
    grounding_exec_temp: float = 0.4
    grounding_mem_temp: float = 0.1
    entity_exec_temp: float = 0.4
    entity_mem_temp: float = 0.1
    answer_exec_temp: float = 1.0
    answer_mem_temp: float = 0.3
    final_exec_temp: float = 0.3
    # Memory query framing: "plain" matches SFT format; "abstention_json" matches ref repo model_utils.py
    memory_query_mode: str = "plain"     # "plain" | "abstention_json"
    # Paraphrase majority voting: ref repo disables this in code; opt-in here
    use_majority_vote: bool = False
    output_file: str = "outputs/infer/traces.jsonl"


@dataclass
class JudgeConfig(ModelConfig):
    """Separate evaluator LLM judge (paper Sec. 5: Gemini-2.5-Flash-Lite + GEval)."""
    name: str = "google/gemini-2.5-flash-lite"
    temperature: float = 0.0
    max_new_tokens: int = 512
    backend: str = "api"                 # "api" (6-step GEval rubric) | "deepeval"
    api_key_env: str | None = "MEMO_JUDGE_API_KEY"


@dataclass
class EvalConfig:
    """Benchmark evaluation configuration (paper Sec. 5, App. I, J.2)."""
    questions_file: str = "data/eval/questions.jsonl"
    output_dir: str = "outputs/eval"
    modes: list[str] = field(default_factory=lambda: ["none", "bm25", "gold", "memo"])
    bm25_top_k: int = 9
    bm25_chunk_words: int = 500
    bm25_overlap_words: int = 50
    max_context_words: int = 12000
    num_runs: int = 1                    # paper: 3 for Qwen2.5-32B-I, 1 for Gemini-3-Flash
    answer_temperature: float = 0.3


@dataclass
class MergeConfig:
    """Continual knowledge integration via model merging (Sec. 4.3, App. H Tab. 12)."""
    base_model: str = "Qwen/Qwen2.5-14B-Instruct"
    source_models: list[str] = field(default_factory=list)
    method: str = "ties"                 # "linear"|"task"|"slerp"|"ties"|"dare_linear"|"dare_ties"
    weights: list[float] | None = None
    density: float = 0.3                 # paper best: TIES rho=0.3
    slerp_t: float = 0.5
    consensus_method: str = "sum"        # "sum" (magnitude-weighted, paper App. H.1) | "count"
    normalize_deltas: bool = True
    output_dir: str = "checkpoints/merged"
    sweep_densities: list[float] = field(default_factory=lambda: [0.3, 0.5, 0.7])
    sweep_slerp_t: list[float] = field(default_factory=lambda: [0.3, 0.5, 0.7])
    max_shard_size_gb: float = 5.0
    seed: int = 42


@dataclass
class Config:
    """Top-level configuration combining every MeMo pipeline stage."""
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    executive: ExecutiveConfig = field(default_factory=ExecutiveConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    merge: MergeConfig = field(default_factory=MergeConfig)
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        if path is None:
            return cls()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return _from_dict(cls, data)
