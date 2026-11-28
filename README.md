# Gemma Decide

An open-source, multimodal **System 1 decision model** built by adapting **Gemma 4 E2B** for single-pass, calibrated decisions (`noul`, `choice`, `score`) — compatible with the [Jev](https://systemonemodels.org) and [Laya](https://huggingface.co/convaiinnovations/laya) decision schema, with native support for **text, JSON, and image** states.

> **Weights:** [`Firworks/gemma-decide-e2b-v1`](https://huggingface.co/Firworks/gemma-decide-e2b-v1) (research preview, merged `bf16`) · **Experiment Log:** [docs/experiments.md](docs/experiments.md) · **Model Card:** [MODEL_CARD.md](MODEL_CARD.md)

## Why Gemma Decide?

Traditional LLMs act as *System 2* models: they generate text token-by-token, which is slow, expensive, and prone to formatting errors when all your software needs is a fast, calibrated routing decision, guardrail check, or rubric score.

**Gemma Decide** compiles *System 2* reasoning (distilled from **Gemma 4 31B** + verifiable ground-truth benchmarks) into a single prefill forward pass of **Gemma 4 E2B**:

- **Zero decode steps:** Evaluates multiple `noul`, `choice`, and `score` questions in parallel in **one forward pass**.
- **Multimodal from Day 1:** Inherits Gemma 4 E2B's native vision (and audio) encoders.
- **Faithful to Gemma 4 E2B:** Uses a **tree-masked causal backbone** (Option A) that preserves Gemma 4's 20/35 KV-sharing, 4:1 sliding/global attention, Per-Layer Embeddings (PLE), and prefix KV-cache reuse — topped with a lightweight **2-layer bidirectional decision head** so options can cross-attend to each other (handling `"Other / None of the above"` cleanly without breaking backbone KV caching).
- **Calibrated probabilities:** Trained with proper scoring rules (Cross-Entropy + Brier Score) and per-bucket temperature scaling.

## Decision Primitives (Jev / Laya Compatible)

- **`noul`**: Binary yes/no proposition → `{"type": "noul", "noul": P(true)}`
- **`choice`**: Unordered selection from 2–255+ labeled criteria → `{"type": "choice", "choice": key, "probabilities": {...}, "confidence": ...}`
- **`score`**: Ordered rubric levels (2–10+) → `{"type": "score", "score": E[idx], "legend": [...], "probabilities": [...], "confidence": ...}`

## Benchmarks (EXP-004: `gemma_decide_v1_merged` + `torch.compile`, `n<=400` / 4,400 Questions on 1× RTX 4090)

Standalone merged checkpoint (`10.3 GB`, zero PEFT) evaluated across **4,400 questions** (`LocalLLaMA/typed-decisions`, multimodal `Lin-Chen/MMStar`, and `TIGER-Lab/MMLU-Pro` **100% unseen during training**):

| Benchmark | Q's | Acc | ECE ↓ | Brier ↓ | Spearman / MAE | p50 ms | @0.80 Conf (Acc / Cov) | @0.90 Conf (Acc / Cov) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `typed_decisions` *(unseen multi-Q JSON)* | 2,000 | **62.5%** | 0.140 | **0.247** | **0.810** / **0.433** | **38.4** | **76.7%** (50% cov) | **81.0%** (33% cov) |
| `sst2` *(binary `noul`)* | 400 | **94.0%** | **0.030** | **0.086** | — | **38.8** | **97.0%** (90% cov) | **99.1%** (83% cov) |
| `sst5` *(5-level ordinal `score`)* | 400 | **59.0%** | **0.059** | 0.537 | **0.863** / 0.518 | **38.3** | 74.2% (8% cov) | 100.0% (0.5% cov) |
| `mnli` *(3-way NLI `choice`)* | 400 | **86.0%** | **0.029** | **0.208** | — | **35.4** | **93.8%** (81% cov) | **96.2%** (65% cov) |
| `mmstar` *(unseen **multimodal** vision)* | 400 | **48.3%** | 0.171 | 0.645 | — | **65.8*** | **67.2%** (33% cov) | **79.3%** (22% cov) |
| `banking77` *(77-way dynamic `choice`)* | 400 | **82.0%** | **0.031** | **0.260** | — | **56.5** | **95.5%** (67% cov) | **97.5%** (51% cov) |
| `mmlu_pro` *(unseen 10-way, 0-CoT)* | 400 | **37.0%** | **0.109** | 0.768 | — | **30.0** | **68.9%** (19% cov) | **79.5%** (11% cov) |

> On `typed_decisions`, merging LoRA + `torch.compile` cuts 5-question latency from **552 ms** (zero-shot E2B) → **182 ms** (unmerged PEFT) → **38.4 ms** (**~7.7 ms per decision**, **14.4× faster** than zero-shot). \*With `vision_tower.encoder` compiled (`65.8 ms` median across varied aspect ratios vs. `97.8 ms` eager ViT).

## Repository Layout

```text
├── docs/
│   └── experiments.md          # Living experiment log, ablations, and benchmark tables
├── src/gemma_decide/
│   ├── schema.py               # Jev/Laya-compatible multimodal request/response types
│   ├── formatting.py           # Prompt/option layout & logical tree attention mask builder
│   ├── model.py                # Tree-masked Gemma 4 E2B + 2-layer bidirectional Decision Head
│   ├── calibration.py          # Proper scoring losses, ECE/Brier metrics, per-bucket temperature
│   ├── server.py               # FastAPI Jev/Laya-compatible /v1/decisions & /v1/systemone API
│   └── data/                   # Spark vLLM Gemma 4 31B teacher generator & benchmark adapters
├── scripts/                    # CLI entrypoints for eval, export, serving, data gen, training
└── tests/                      # Equivalence tests, schema/mask tests, FastAPI server tests
```

## Quickstart

This project uses [`uv`](https://docs.astral.sh/uv/) for environment management:

```bash
uv sync --extra dev --extra serve
uv run pytest

# Export a standalone merged checkpoint (zero PEFT at runtime)
uv run python scripts/export_merged.py \
  --checkpoint checkpoints/gemma_decide_v1 \
  --output checkpoints/gemma_decide_v1_merged \
  --verify

# Run compiled evaluation across all 7 benchmarks
uv run python scripts/run_eval.py \
  --mode decide \
  --checkpoint checkpoints/gemma_decide_v1_merged \
  --compile --max-samples 400 --check-flip-rate

# Serve Jev/Laya-compatible multimodal API over HTTP
uv run python scripts/serve.py \
  --checkpoint checkpoints/gemma_decide_v1_merged \
  --compile --warmup --host 127.0.0.1 --port 8080
```

### Example HTTP Request (`POST /v1/decisions` or `/v1/systemone`)

```bash
curl -s http://127.0.0.1:8080/v1/decisions \
  -H "Content-Type: application/json" \
  -d '{
    "state": {"ticket": "My debit card was declined twice at the grocery store."},
    "questions": {
      "urgent": {"type": "noul", "instructions": "Requires immediate action."},
      "intent": {
        "type": "choice",
        "instructions": "Select the customer intent.",
        "criteria": {
          "declined_card_payment": "Card payment was declined",
          "lost_or_stolen_card": "Card was lost or stolen",
          "card_delivery": "Waiting for card delivery"
        }
      },
      "frustration": {
        "type": "score",
        "instructions": "Rate user frustration level.",
        "criteria": ["Calm", "Mildly annoyed", "Frustrated", "Very angry"]
      }
    }
  }'
```

## License & Model Weights

- **Code:** [Apache-2.0](LICENSE)
- **Model weights (`v1` preview):** Released under **CC-BY-NC-4.0 (research / non-commercial)** due to mixed upstream benchmark train splits; see [MODEL_CARD.md](MODEL_CARD.md) for full dataset attributions, license details, and limitations. Derived training datasets are not redistributed.
