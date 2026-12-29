"""MeMo configuration. Edit values here; every other script imports Config."""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ModelConfig:
    name: str
    api_base: str | None = None      # None = load locally
    api_key_env: str | None = None   # name of the env variable, never the key
    temperature: float = 0.2
    max_new_tokens: int = 1024


@dataclass
class GeneratorConfig(ModelConfig):
    name: str = "Qwen/Qwen2.5-32B-Instruct"
    input_dir: Path = Path("data/raw")
    output_file: Path = Path("data/qa/reflections.jsonl")
    prompt_dir: Path = Path("prompts")   # one .txt file per pipeline step
    chunk_words: int = 6400
    overlap_words: int = 640
    verify: bool = True
    api_base: str | None = "https://your-provider/v1"
    api_key_env: str | None = "MEMO_API_KEY"


@dataclass
class TrainConfig:
    learning_rate: float = 2e-5
    epochs: int = 3
    batch_size: int = 8              # per device; lower if out of memory
    grad_accum: int = 4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    max_seq_length: int = 8096
    optimizer: str = "adamw_torch_fused"
    precision: str = "bf16"
    attention: str = "flash_attention_2"   # "sdpa" if not installed
    gradient_checkpointing: bool = True


@dataclass
class MemoryConfig(ModelConfig):
    name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    temperature: float = 0.1
    checkpoint_dir: Path = Path("checkpoints/memory")
    train: TrainConfig = field(default_factory=TrainConfig)
    api_base: str | None = "https://your-provider/v1"
    api_key_env: str | None = "MEMO_API_KEY"


@dataclass
class ExecutiveConfig(ModelConfig):
    name: str = "Qwen/Qwen2.5-32B-Instruct"
    temperature: float = 0.4
    prompt_dir: Path = Path("prompts/executive")
    entity_turns: int = 7
    answer_turns: int = 8
    api_base: str | None = "https://your-provider/v1"
    api_key_env: str | None = "MEMO_API_KEY"


@dataclass
class Config:
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    executive: ExecutiveConfig = field(default_factory=ExecutiveConfig)
    seed: int = 42

    def save(self, path: Path) -> None:
        """Snapshot the exact settings of a run next to its outputs."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, default=str))