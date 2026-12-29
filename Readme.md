# MeMo: Memory as a Model

A small implementation of the idea in *MEMO: Memory as a Model*
(Quek et al., arXiv:2605.15156). New knowledge is trained into a small
**Memory** model, and a larger, unchanged **Executive** model answers by
questioning it. No retrieval index is used at inference time.

| Role | Job | Default |
|---|---|---|
| Generator | Turns documents into QnA pairs | Qwen2.5-32B-Instruct |
| Memory | Fine-tuned on those pairs | Qwen2.5-1.5B-Instruct |
| Executive | Questions the Memory model and answers | Qwen2.5-32B-Instruct |

## Files

| File | Purpose |
|---|---|
| `config.py` | All settings |
| `llm.py` | One interface for local and API models |
| `data_conversion.py` | Documents to QnA pairs |
| `train.py` | Fine-tunes the Memory model |
| `infer.py` | Three-stage question answering |
| `evaluate.py` | Compares MeMo with baselines |
| `setup.sh`, `setup.fish` | Optional, only for a local NVIDIA machine on Arch |

## 1. Configure

To use a hosted model, set these in `GeneratorConfig` and `ExecutiveConfig`:

```python
name: str = "provider-model-id"
api_base: str | None = "https://your-provider/v1"
api_key_env: str | None = "MEMO_API_KEY"
```

Export `MEMO_API_KEY` on every machine that calls the API. Never write the key
into a file. Hosted APIs receive your document text, so check that this is
allowed for your data.

## 2. Add documents

Only `.txt` and `.md` files are read. Related files go in the same subfolder.

```
data/raw/
  project_x/  spec.txt  minutes.txt   # combined across files
  manual.txt                          # on its own
```

Convert PDFs with `pdftotext file.pdf data/raw/file.txt`.

## 3. Generate the data (local machine, fish)

```fish
uv venv; and source .venv/bin/activate.fish
uv pip install openai
set -x MEMO_API_KEY "your-key"
python data_conversion.py --limit 2    # trial run
python data_conversion.py
```

Read about 50 lines of `data/qa/reflections.jsonl` before training.
Replies are cached in `data/qa/cache/`, so an interrupted run can be restarted.

## 4. Write test questions

Write these yourself in `data/eval/questions.jsonl`, one per line.
`sources` are paths inside `data/raw/`.

```json
{"question": "...", "answer": "...", "sources": ["project_x/spec.txt"]}
```

## 5. Train (rented GPU)

48 GB of GPU memory is recommended for the 1.5B model.

```fish
rsync -av --exclude .venv ./ user@host:memo/
ssh user@host
```

Then on the GPU box (bash):

```bash
cd memo
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env
uv venv --python 3.12 && source .venv/bin/activate
uv pip install torch --torch-backend=auto
uv pip install transformers accelerate openai
sed -i 's/"flash_attention_2"/"sdpa"/' config.py
export MEMO_API_KEY="your-key"
tmux new -s train       # reattach with: tmux attach -t train
python train.py
```

## 6. Ask and evaluate (GPU box)

```bash
python infer.py "your question"
python evaluate.py
python evaluate.py --modes memo --checkpoint checkpoints/memory/epoch-1
```

Modes: `none` (no context), `bm25`, `gold` (correct documents given), `memo`.
Results go to `data/eval/results.jsonl`, which each run overwrites.

Choose the epoch with one question set and report scores on another.

## 7. Bring results back

```fish
rsync -av user@host:memo/checkpoints/ ./checkpoints/
rsync -av user@host:memo/data/eval/ ./data/eval/
```

Check the copies before shutting the box down.

## Differences from the paper

- Single-GPU training, without DeepSpeed.
- No tracker for repeatedly uncertain candidate entities.
- BM25 is the only retrieval baseline. Dense and graph RAG are not included.
- The Executive judges its own answers, so spot-check the verdicts.
- No model merging for adding new corpora.

## Status

Data generation, inference and evaluation were tested with fake models only.
Training has had a syntax check and a test of the label masking.
**No real model has been run yet.**