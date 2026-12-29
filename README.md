# MeMo: Memory as a Model

Faithful, modular, resumable implementation of **MEMO: Memory as a Model** (Quek et al., [arXiv:2605.15156v2](https://arxiv.org/abs/2605.15156)), cross-checked against the paper (including Appendices A–O) and the authors' official reference repository ([`arunv3rma/MeMo`](https://github.com/arunv3rma/MeMo)).

New knowledge is distilled into a reflection QA dataset by a frozen **Generator** model, trained into a compact **Memory** model via supervised fine-tuning (SFT), and queried at inference time by a frozen **Executive** model through a structured three-stage multi-turn protocol.

---

## Layout

| Path | Purpose |
|---|---|
| `config.py` | Unified dataclass config for every role (`generator`, `memory`, `executive`, `judge`), paths, training, inference, evaluation, and merging. API keys are read strictly from environment variables (`api_key_env`). |
| `llm.py` | One interface for local Hugging Face models (CPU/CUDA/MPS safe) and OpenAI-compatible APIs (OpenAI, OpenRouter, vLLM, etc.). |
| `data_conversion.py` | 5-step reflection QA synthesis pipeline (Alg. 1). Every step runs independently via `--step`, resumes cleanly, and writes inspectable JSONL under `<steps_dir>/`. |
| `train.py` | Answer-only SFT (App. F) + optional LoRA (App. O), validation split, `metrics.jsonl`, full checkpoint resume (optimizer/scheduler/RNG/epoch/step), CPU/single-GPU/multi-GPU (`accelerate` + DeepSpeed ZeRO-2). |
| `infer.py` | Three-stage inference protocol (Sec. 4.4, App. J.1 Table 14–15 helpers) + App. J.2 baselines (`single_turn`, `unstructured`), single-question & resumable batch JSONL modes. |
| `evaluate.py` | Resumable evaluation (`none`, `bm25`, `gold`, `memo`, `memo_single_turn`, `memo_unstructured`) with a separate `judge` model running the paper's 6-step GEval binary rubric, BM25 adaptive backoff, and multi-run `mean ± std`. |
| `merge.py` | Continual knowledge integration (Sec. 4.3, App. H.1 Table 12): `linear`, `task`, `slerp`, `ties`, `dare_linear`, `dare_ties`, plus resumable 14-config `--sweep`. |
| `prompts/` | Editable `.txt` prompt templates for all 5 data synthesis steps and `prompts/executive/` for all inference stages and the judge. |
| `configs/` | Preset JSON configs (`smoke_cpu.json`, `gpu_single.json`, `gpu_multi_deepspeed.json`, `api_remote_gpu.json`), `accelerate` YAMLs (DDP, ZeRO-2, ZeRO-2 offload), and `vllm_serve.sh`. |
| `data/smoke_raw/` | 3-document synthetic fixture corpus (2 related docs in `helios/` + 1 standalone doc `manual.txt`). |
| `data/smoke_eval/` | 3-question evaluation fixture (single-doc, multi-hop entity, and multi-answer list). |
| `tests/test_pipeline.py` | End-to-end CPU verification suite exercising every stage, resume path, loss masking, and merging math. |

---

## Setup

### Local CPU (verification & API-driven data synthesis)

```bash
uv venv --python 3.13 .venv
source .venv/bin/activate        # or: source .venv/bin/activate.fish
uv pip install --index-url https://download.pytorch.org/whl/cpu torch
uv pip install transformers safetensors openai accelerate peft
```

### Local or rented NVIDIA GPU

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch --torch-backend=auto
uv pip install -r requirements.txt
# Optional GPU extras:
uv pip install deepspeed flash-attn vllm
```

### API keys (never put keys in JSON configs)

Set the environment variables named in `api_key_env` in your chosen config:

```bash
export OPENROUTER_API_KEY="..."      # used in configs/api_remote_gpu.json & judge
export MEMO_JUDGE_API_KEY="..."      # if using a separate judge provider
```

---

## Choosing a Config

| Config | Use case |
|---|---|
| `configs/smoke_cpu.json` | CPU-only verification (`fp32`, `adamw_torch`, `eager`, small budgets). |
| `configs/gpu_single.json` | One local CUDA GPU (`bf16`, `adamw_torch_fused`, `sdpa`, Qwen2.5-1.5B Memory). |
| `configs/gpu_multi_deepspeed.json` | Multi-GPU paper-faithful setup (`Qwen2.5-32B-I` gen/exec via vLLM + `Qwen2.5-14B-I` Memory, `bf16`, `flash_attention_2`, DeepSpeed ZeRO-2). |
| `configs/api_remote_gpu.json` | Hosted APIs (OpenRouter/OpenAI/etc.) for generator, executive, and judge + local or rented GPU for training the Memory model. |

To override any model, endpoint, path, or hyperparameter, copy one of those JSON files and pass `--config path/to/your.json`.

---

## Stage-by-Stage Commands

### 1. Data Synthesis (5-step pipeline, independently resumable)

Place `.txt` or `.md` files in `generator.input_dir` (default `data/raw/`). Files in the same subfolder form a document group for Step 5 cross-document synthesis; a file directly in `data/raw/` forms its own group (multi-chunk long documents automatically share a group across chunks). Optional `date: YYYY-MM-DD` header lines ground relative times.

Run all steps:

```bash
python data_conversion.py --config configs/api_remote_gpu.json
```

Or run each step individually and inspect `<steps_dir>/<step>.jsonl` after each:

```bash
python data_conversion.py --config configs/api_remote_gpu.json --step extract_direct
python data_conversion.py --config configs/api_remote_gpu.json --step extract_indirect
python data_conversion.py --config configs/api_remote_gpu.json --step consolidate
python data_conversion.py --config configs/api_remote_gpu.json --step verify
python data_conversion.py --config configs/api_remote_gpu.json --step entity
python data_conversion.py --config configs/api_remote_gpu.json --step cross
python data_conversion.py --config configs/api_remote_gpu.json --step assemble
```

Outputs:
- `data/qa/steps/{direct,indirect,consolidated,verified,entity,cross}.jsonl`
- `data/qa/steps/.done_<step>.json` (resume state)
- `data/qa/cache/<sha256>.txt` (raw LLM reply cache)
- `data/qa/reflections.jsonl`, `reflections.summary.json`, `reflections.config.json`

Use `--no-verify` to skip Step 3 (paper App. E.1 found Step 3 improved MuSiQue but hurt NarrativeQA due to long-form pronoun corruption). Use `--limit N` for a trial run on the first `N` files.

### 2. SFT Training (Memory Model)

**Single local GPU:**

```bash
python train.py --config configs/gpu_single.json
```

**Multi-GPU DeepSpeed ZeRO-2 (paper Sec. 5 / App. F):**

Adjust `num_processes` in `configs/accelerate_zero2.yaml` to match your GPU count, then:

```bash
accelerate launch --config_file configs/accelerate_zero2.yaml \
    train.py --config configs/gpu_multi_deepspeed.json
```

Alternatives: `configs/accelerate_zero2_offload.yaml` (CPU optimizer offload for lower VRAM) or `configs/accelerate_ddp.yaml` (multi-GPU without DeepSpeed).

**Optional LoRA SFT (paper App. O):**

```bash
python train.py --config configs/gpu_single.json --use-lora
```

*(For LFM2.5 hybrid models, override `memory.train.lora.target_modules` to `["q_proj","k_proj","v_proj","out_proj","w1","w3","w2","in_proj"]`, per App. O.)*

**Resume after interruption:**

```bash
python train.py --config configs/gpu_single.json --resume latest
# Or under accelerate/DeepSpeed:
accelerate launch --config_file configs/accelerate_zero2.yaml \
    train.py --config configs/gpu_multi_deepspeed.json --resume latest
```

Outputs inside `checkpoint_dir`:
- `epoch-1/`, `epoch-2/`, ..., `best/` (lowest validation loss), optional `step-N/`
- Each checkpoint stores weights, tokenizer, `optimizer.pt`, `scheduler.pt`, `rng_state.pt` (or `accelerate_state/`), and `trainer_state.json`
- `metrics.jsonl`, `summary.json`, `run_config.json`

### 3. Serving on a Rented/Local GPU (optional)

If running the generator, executive, or trained Memory model via vLLM:

```bash
# Generator / Executive (Qwen2.5-32B-Instruct w/ YaRN 131K, paper Sec. 5)
MODEL=Qwen/Qwen2.5-32B-Instruct PORT=4325 TP=2 YARN=1 bash configs/vllm_serve.sh

# Trained Memory model
MODEL=checkpoints/memory_14b_deepspeed/epoch-2 PORT=4324 TP=1 YARN=0 bash configs/vllm_serve.sh
```

Then set `"api_base": "http://localhost:4324/v1"` in `memory` (or the rented server URL) in your config.

### 4. Inference (Three-Stage Protocol)

Single question:

```bash
python infer.py --config configs/gpu_single.json "Who founded GridPulse and led Helios?"
python infer.py --config configs/gpu_single.json --checkpoint checkpoints/memory_single_gpu/best "Your question"
```

Resumable batch inference over a JSONL file:

```bash
python infer.py --config configs/gpu_single.json \
    --questions data/eval/questions.jsonl \
    --output outputs/infer/traces.jsonl
```

App. J.2 ablation protocols: `--protocol single_turn` or `--protocol unstructured`.

### 5. Evaluation

Questions JSONL format (supports single string or list of reference answers):

```json
{"question": "...", "answer": "...", "sources": ["helios/spec.txt"]}
{"question": "...", "answer": ["alt 1", "alt 2"], "sources": ["a.txt", "b.txt"]}
```

Run evaluation (resumable per `(run, mode, question_idx)`):

```bash
python evaluate.py --config configs/gpu_single.json --checkpoint checkpoints/memory_single_gpu/best
```

Override modes or runs:

```bash
python evaluate.py --config configs/gpu_single.json \
    --modes none bm25 gold memo memo_single_turn memo_unstructured \
    --runs 3
```

Outputs in `eval.output_dir`: `results.jsonl`, `traces.jsonl`, `summary.json` (`mean_accuracy` ± `std_accuracy`), `eval_config.json`.

### 6. Model Merging *(optional, Sec. 4.3 & App. H.1)*

Single merge (paper Table 12 best: TIES at ρ=0.3):

```bash
python merge.py --config configs/gpu_single.json \
    --base Qwen/Qwen2.5-14B-Instruct \
    --models checkpoints/corpus_a/best checkpoints/corpus_b/best \
    --method ties --density 0.3
```

Full 14-configuration sweep (resumable — skips completed tags):

```bash
python merge.py --config configs/gpu_single.json \
    --base Qwen/Qwen2.5-14B-Instruct \
    --models checkpoints/corpus_a/best checkpoints/corpus_b/best \
    --sweep
```

### 7. Verification Suite (CPU)

```bash
.venv/bin/python tests/test_pipeline.py
```

---

## Fixes Over Baseline & Authors' Reference Code

1. **Step 2 consolidation**: Removed baseline's 30-pair windowing; sends the full chunk/doc pair set by default (`consolidate_max_pairs_per_call=0`).
2. **Step 3 verification**: Replaced batch-15 single-shot prompt with per-pair binary check + iterative rewrite/recheck loop (`max_fix_attempts=5`), logging kept/rewritten/dropped counts.
3. **Step 4 entity surfacing**: Removed baseline's 30-pair slicing; aggregates all verified pairs for each chunk/doc in one call so multi-fact entity profiling works across the whole document.
4. **Step 5 cross-document synthesis**: Removed baseline's pairwise-only `combinations(ids, 2)` and random 40-pair truncation; implements anchor × candidate-doc batching over `Q_ver ∪ Q_ent`, supporting Type A (converging clues, including 3+-doc) and Type B (parallel property).
5. **Post-hoc leak filter**: Drops pairs containing document reference phrases (`"the document states"`, `"as mentioned above"`, etc.) per Sec. 4.1.
6. **Training**: Added CPU/single-GPU/multi-GPU (`accelerate` + DeepSpeed ZeRO-2) support, full checkpoint resumption, validation split + `metrics.jsonl`, and optional LoRA (App. O).
7. **SFT loss masking**: Preserves exact answer-only masking via `apply_chat_template` prefix check (avoiding the reference repo's hardcoded `<|im_start|>assistant\n` bug that left assistant header tokens unmasked).
8. **Inference**: Added Table 15 helpers (IDK streak tracker, dead-end tracker, deterministic rank-order best-candidate selector, entity pivot correction), `known_facts` grouped by entity, `entity_role`/`answer_subject`, IDK filtering before synthesis, JSON parse-failure recovery, opt-in paraphrase majority voting, and App. J.2 ablation modes.
9. **Evaluation**: Separate `judge` model config with 6-step GEval binary rubric (single + multi-answer), BM25 adaptive backoff from `k=9`, resumable `results.jsonl`, and multi-run `mean ± std`.
10. **Model merging bug fix**: Fixed the authors' released `model_merging_scripts/model_merge/model.py` bug where `base_dict` was loaded but omitted from `tensors = [sd[key] for sd in self.source_dicts]`, which caused source model 0 to be treated as `φ_0`. All task-vector methods here explicitly anchor at `base_t` (`φ_0`).
11. **Accelerate ZeRO-2 YAML fix**: Set `offload_param_device: none` for ZeRO Stage 2 (the ref repo YAML had `offload_param_device: cpu`, which is only valid for ZeRO-3).

---

## Deviations From the Paper & Known Limitations

- **Retrieval/parametric baselines omitted**: NV-Embed-V2 (dense RAG), HippoRAG2 (graph RAG), and Cartridges (KV-cache) are not implemented here; `none`, `bm25`, `gold`, `memo`, `memo_single_turn`, and `memo_unstructured` are included.
- **Direct API judge vs DeepEval**: Default `judge.backend="api"` runs the exact 6-step GEval binary rubric directly via the OpenAI-compatible client to avoid DeepEval as a hard dependency. Set `judge.backend="deepeval"` when `deepeval` is installed.
- **Memory query framing**: `executive.memory_query_mode` defaults to `"plain"` (matching SFT training format `(question -> answer)`). Set `"abstention_json"` to match the authors' `model_utils.py` JSON abstention wrapper when using instruction-capable Memory models.
- **Paraphrase majority voting**: `executive.use_majority_vote` defaults to `False` (matching the authors' released code where majority voting is disabled). Set `True` to actually query the 3 paraphrases and majority-vote.
- **Chunking granularity in Steps 2–4**: Operates per chunk (where short docs are 1 chunk and long docs use 6400w/640w sliding windows). The authors' NarrativeQA script groups chunks at the document level for Steps 2 and 4; if processing long multi-chunk novels, check context budget before raising per-doc aggregation.
- **No dataset-specific downloaders**: Bring your own `.txt`/`.md` corpus in `data/raw/` and `data/eval/questions.jsonl` rather than hardcoding BrowseComp-Plus / NarrativeQA / MuSiQue loaders.
- **Single-step `verify` & `cross` execution**: Runs sequentially per batch/pair (sync OpenAI client with thread pool) rather than the authors' multi-port async hedged vLLM client.
- **Step 3 on long narratives**: As documented in paper App. E.1, Step 3 can corrupt long-form narrative QA pairs; use `--no-verify` or `"verify": false` for book/script corpora.

---

## What Could Not Be Tested on This Machine

This machine has an Intel i5-1235U CPU + Alder Lake integrated GPU (no NVIDIA CUDA GPU):

- **Not tested here**: CUDA training (`bf16`, `adamw_torch_fused`, `flash_attention_2`), multi-GPU DDP / DeepSpeed ZeRO-2 (`accelerate launch`), `vllm_serve.sh` (including YaRN RoPE scaling), `deepeval` adapter backend, live OpenAI/OpenRouter API calls (no API keys configured), and end-to-end **quality** evaluation with a real pretrained LLM (`Qwen2.5-1.5B/14B/32B-Instruct`, `Gemini-3-Flash`, `Gemini-2.5-Flash-Lite`).
- **Actually tested here (CPU)**: See `tests/test_pipeline.py` — config validation, all 5 data-synthesis steps + leak filter + dedup + resume (deterministic test double), **real** PyTorch/Transformers SFT training + answer-only loss masking + validation loss + checkpoint resume + optional LoRA + real local HF generation on a tiny 2-layer `Qwen2ForCausalLM`, all 3 inference protocols & Table 14/15 helpers (deterministic test double), evaluation suite + BM25 backoff + multi-answer GEval + resume + `mean ± std` (deterministic test double), and all 6 model-merging methods + 14-config sweep + `φ_0` bug-fix math check on real `safetensors` checkpoints.
