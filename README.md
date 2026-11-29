# Gemma Decide

An open-source, multimodal **System 1 decision model** family built by adapting **Gemma 4** (`E2B`, `E4B`, and `26B-A4B` MoE) for single-pass, calibrated decisions (`noul`, `choice`, `score`) — compatible with the [Jev](https://systemonemodels.org) and [Laya](https://huggingface.co/convaiinnovations/laya) decision schema, with native support for **text, JSON, and image** states.

> **Weights (research preview, merged `bf16`):**
> [`gemma-decide-e2b-v1`](https://huggingface.co/Firworks/gemma-decide-e2b-v1) (`10.3 GB`) ·
> [`gemma-decide-e4b-v1`](https://huggingface.co/Firworks/gemma-decide-e4b-v1) (`16.1 GB`) ·
> [`gemma-decide-26b-a4b-v1`](https://huggingface.co/Firworks/gemma-decide-26b-a4b-v1) (`51.9 GB`, 4B active MoE) ·
> **Experiment Log:** [docs/experiments.md](docs/experiments.md)

## Why Gemma Decide?

Traditional LLMs act as *System 2* models: they generate text token-by-token, which is slow, expensive, and prone to formatting errors when all your software needs is a fast, calibrated routing decision, guardrail check, or rubric score.

**Gemma Decide** compiles *System 2* reasoning (distilled from **Gemma 4 31B** + verifiable ground-truth benchmarks) into a single prefill forward pass of **Gemma 4**:

- **Zero decode steps:** Evaluates multiple `noul`, `choice`, and `score` questions in parallel in **one forward pass**.
- **Multimodal from Day 1:** Inherits Gemma 4's native vision encoders (accepts text, structured JSON, and images).
- **Faithful to Gemma 4:** Uses a **tree-masked causal backbone** that preserves Gemma 4's KV-sharing, sliding/global attention, Per-Layer Embeddings (PLE) / sparse MoE routing, and prefix KV-cache reuse — topped with a lightweight **2-layer bidirectional `DecisionHead`** so options cross-attend to each other (handling `"Other / None of the above"` cleanly without breaking backbone KV caching).
- **Calibrated probabilities:** Trained with proper scoring rules (`CE + 0.5·Brier + 0.5·RPS`) and held-out per-bucket temperature scaling for clean System 1 → System 2 confidence escalation.

## Decision Primitives (Jev / Laya Compatible)

- **`noul`**: Binary yes/no proposition → `{"type": "noul", "noul": P(true)}`
- **`choice`**: Unordered selection from 2–255+ labeled criteria → `{"type": "choice", "choice": key, "probabilities": {...}, "confidence": ...}`
- **`score`**: Ordered rubric levels (2–10+) → `{"type": "score", "score": E[idx], "legend": [...], "probabilities": [...], "confidence": ...}`

## Gemma Decide v1 Family Benchmarks (`n <= 400` / 4,400 Questions)

All standalone merged checkpoints (zero PEFT) evaluated across **4,400 questions** (`LocalLLaMA/typed-decisions`, multimodal `Lin-Chen/MMStar`, and `TIGER-Lab/MMLU-Pro` **100% unseen during training**):

| Benchmark *(Q's)* | **E2B v1** *(10.3 GB, compiled 4090)* | **E4B v1** *(16.1 GB, eager G4)* | **26B-A4B Frozen** *(Head-only, `n<=100`)* | **26B-A4B v1** *(51.9 GB, eager G4)* |
| :--- | :---: | :---: | :---: | :---: |
| **Held-out Val** *(1,000 bundles)* | `0.495` / `85.6%` | `0.432` / `87.4%` | `0.838` / `73.7%` | **`0.332` / `90.1%`** |
| **`typed_decisions`** *(2,000 unseen)* | `62.5%` *(ECE `0.140`, ρ `0.810`)* | **`69.1%`** *(ECE **`0.100`**, flip **`8.3%`**)* | `37.2%` *(flip `65%`)* | **`69.1%`** *(ECE `0.153`, ρ **`0.853`**)* |
| **`sst2`** *(400, binary `noul`)* | `94.0%` *(ECE `0.030`)* | `96.3%` *(ECE `0.023`)* | `86.0%` *(ECE `0.128`)* | **`97.0%`** *(ECE **`0.019`**, `@0.90: 99.7%`)* |
| **`sst5`** *(400, 5-pt `score`)* | `59.0%` *(ρ `0.863`, ECE `0.059`)* | `62.5%` *(ρ `0.882`, ECE **`0.045`**)* | `44.0%` *(ρ `0.755`)* | **`65.3%`** *(ρ **`0.888`**, MAE **`0.462`**)* |
| **`mnli`** *(400, 3-way NLI)* | `86.0%` *(ECE `0.029`, flip `2.5%`)* | `87.8%` *(ECE `0.036`, flip **`0.0%`**)* | `63.0%` *(flip `40%`)* | **`91.0%`** *(ECE **`0.028`**, flip `3.3%`)* |
| **`mmstar`** *(400, unseen vision)* | `48.3%` *(ECE `0.171`)* | `54.8%` *(ECE `0.153`, flip **`10.0%`**)* | `55.0%` *(flip `50%`)* | **`66.3%`** *(ECE **`0.118`**, `@0.80: 82.5%`)* |
| **`banking77`** *(400, 77-way)* | `82.0%` *(ECE **`0.031`**)* | `83.3%` *(ECE `0.050`)* | `63.0%` *(flip `37.5%`)* | **`84.5%`** *(ECE `0.037`, flip **`3.3%`**)* |
| **`mmlu_pro`** *(400, 10-way 0-CoT)* | `37.0%` *(ECE `0.109`)* | `46.5%` *(ECE `0.112`, `@0.80: 87.2%`)* | `45.0%` *(flip `62.5%`)* | **`59.0%`** *(ECE **`0.057`**, **`@0.80: 93.4%`**)* |
| **p50 Latency** *(text / vision)* | `30–56 ms` / `65.8 ms` *(compiled)* | `24–55 ms` / `45.0 ms` *(eager)* | `66–113 ms` / `119 ms` | `63–109 ms` / `116 ms` *(eager)* |

- **Choosing a tier:**
  - **`E2B v1` (`10.3 GB`):** Edge / laptop / co-located sidecar (`38.4 ms` for 5 parallel questions on RTX 4090, **14.4× faster** than zero-shot E2B).
  - **`E4B v1` (`16.1 GB`):** Single-24GB-GPU production workhorse — ties `26B-A4B` on unseen `typed_decisions` (`69.1%`) with the tightest calibration (`0.100` ECE, `0.0%` MNLI flip rate) in `24–45 ms` eager.
  - **`26B-A4B v1` (`51.9 GB`, 4B active MoE):** Multimodal & knowledge-heavy System 1 → System 2 gatekeeper (`66.3%` unseen MMStar, `59.0%` 0-CoT MMLU-Pro with `93.4%` accuracy at `>=0.80` confidence, `97.0%` SST-2, `91.0%` MNLI).
- **Why backbone LoRA matters:** EXP-005 tested freezing `26B-A4B` and training only the `132M` `DecisionHead` — even a 26B frozen backbone leaves `37.5–65.0%` option-order flip rates and `73.7%` val acc, whereas joint LoRA + head adaptation reaches `90.1%` val acc and `3.3%` flip rates.

## Repository Layout

```text
├── docs/
│   ├── experiments.md          # Living experiment log, ablations, and benchmark tables
│   └── model_cards/            # HuggingFace model cards for E4B and 26B-A4B
├── src/gemma_decide/
│   ├── schema.py               # Jev/Laya-compatible multimodal request/response types
│   ├── formatting.py           # Prompt/option layout & logical tree attention mask builder
│   ├── model.py                # Tree-masked Gemma 4 + 2-layer bidirectional Decision Head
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
  --checkpoint Firworks/gemma-decide-e4b-v1 \
  --compile --max-samples 400 --check-flip-rate

# Serve Jev/Laya-compatible multimodal API over HTTP
uv run python scripts/serve.py \
  --checkpoint Firworks/gemma-decide-e4b-v1 \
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
- **Model weights (`v1` preview):** Released under **CC-BY-NC-4.0 (research / non-commercial)** due to mixed upstream benchmark train splits; see [MODEL_CARD.md](MODEL_CARD.md), [MODEL_CARD_E4B.md](docs/model_cards/MODEL_CARD_E4B.md), and [MODEL_CARD_26B_A4B.md](docs/model_cards/MODEL_CARD_26B_A4B.md) for full dataset attributions, license details, and limitations. Derived training datasets are not redistributed.
