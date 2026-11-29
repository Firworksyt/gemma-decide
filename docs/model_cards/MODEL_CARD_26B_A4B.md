---
license: cc-by-nc-4.0
base_model: google/gemma-4-26B-A4B-it
tags:
  - gemma4
  - moe
  - system-1
  - decision-model
  - multimodal
  - calibrated
  - non-autoregressive
  - jev
  - laya
language:
  - en
pipeline_tag: image-text-to-text
---

# Gemma Decide 26B-A4B v1 (Research Preview)

**Gemma Decide 26B-A4B v1** is the flagship sparse-MoE tier of the **Gemma Decide** multimodal **System 1 decision model** family, adapted from [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) (**26B total / 4B active parameters per token**) to answer multiple structured decision questions (`noul`, `choice`, `score`) over **text, JSON, or image** states in a **single non-autoregressive forward pass** with calibrated probabilities — compatible with the [Jev](https://systemonemodels.org) and [Laya](https://huggingface.co/convaiinnovations/laya) decision schema.

- **Code, server, & training/eval repo:** [github.com/firworksyt/gemma-decide](https://github.com/firworksyt/gemma-decide)
- **Gemma Decide v1 Family:**
  - **[`Firworks/gemma-decide-e2b-v1`](https://huggingface.co/Firworks/gemma-decide-e2b-v1)** *(`10.32 GB` `bf16`, lightweight edge / co-located sidecar)*
  - **[`Firworks/gemma-decide-e4b-v1`](https://huggingface.co/Firworks/gemma-decide-e4b-v1)** *(`16.14 GB` `bf16`, single-24GB-GPU production workhorse)*
  - **[`Firworks/gemma-decide-26b-a4b-v1`](https://huggingface.co/Firworks/gemma-decide-26b-a4b-v1)** *(this model — `51.91 GB` `bf16`, 4B active MoE — multimodal & knowledge-heavy flagship)*

> **License notice:** The `gemma-decide` codebase is licensed under **Apache-2.0**. These `v1` preview weights are released under **CC-BY-NC-4.0 (research / non-commercial)** because the v1 training mix includes public research/non-commercial and copyleft benchmark train splits (listed transparently below). The derived training dataset is not redistributed. A clean synthetic/permissive-only Apache-2.0 `v2` release is planned.

---

## Key Highlights

- **Flagship accuracy with 4B active-parameter speed (`63–116 ms` eager `bf16`):** Only 4B MoE parameters activate per token, delivering single-pass decisions across 1–16+ parallel questions with zero autoregressive decode tokens.
- **Massive leap on unseen multimodal vision (`MMStar`):** Hits **`66.3%`** (`+18.0 pts` over E2B, `+11.5 pts` over E4B, **~95% of our Gemma 4 31B teacher's `70.0%`** with **2.4× better ECE `0.118`**) — and **`82.5%` accuracy at `>=0.80` confidence** (`53%` coverage) / **`86.7%` at `>=0.90` confidence** (`41%` coverage) in `116 ms`.
- **Breakthrough zero-CoT knowledge gatekeeping (`MMLU-Pro`):** Hits **`59.0%`** on unseen 10-way `mmlu_pro` with **zero chain-of-thought** (`+22.0 pts` over E2B, `0.057` ECE) — and **`93.4%` accuracy at `>=0.80` confidence** (`31%` coverage) in `68 ms`, cleanly escalating hard questions to a System 2 reasoning model.
- **High-precision classification, NLI & ordinal judging:** **`97.0%`** `sst2` (`0.019` ECE, `@0.90: 99.7%` @ 91% cov), **`91.0%`** `mnli` (`0.028` ECE, `3.3%` flip), **`65.3%`** `sst5` (`ρ=0.888`, `MAE 0.462`), **`84.5%`** 77-way `banking77` (`0.037` ECE, `3.3%` flip), and **`69.1%`** / **`ρ=0.853`** on `2,000` unseen `typed_decisions` questions (beating the 31B teacher's `ρ=0.812`).

---

## Gemma Decide v1 Family Comparison (`n <= 400` / 4,400 Questions)

All models trained on the identical `20,997`-bundle training split (`LocalLLaMA/typed-decisions`, `Lin-Chen/MMStar`, and `TIGER-Lab/MMLU-Pro` **100% unseen**):

| Benchmark *(Q's)* | **E2B v1** *(10.3 GB)* | **E4B v1** *(16.1 GB)* | **26B-A4B Frozen** *(Head-only ablation, `n<=100`)* | **26B-A4B v1** *(this model, 51.9 GB)* |
| :--- | :---: | :---: | :---: | :---: |
| **Held-out Val** *(1,000 bundles)* | `0.495` / `85.6%` | `0.432` / `87.4%` | `0.838` / `73.7%` | **`0.332` / `90.1%`** |
| **`typed_decisions`** *(2,000 unseen)* | `62.5%` *(ρ `0.810`)* | **`69.1%`** *(ECE **`0.100`**)* | `37.2%` *(flip `65%`)* | **`69.1%`** *(ρ **`0.853`**)* |
| **`sst2`** *(400, binary `noul`)* | `94.0%` *(ECE `0.030`)* | `96.3%` *(ECE `0.023`)* | `86.0%` *(ECE `0.128`)* | **`97.0%`** *(ECE **`0.019`**)* |
| **`sst5`** *(400, 5-pt `score`)* | `59.0%` *(ρ `0.863`)* | `62.5%` *(ECE **`0.045`**)* | `44.0%` *(ρ `0.755`)* | **`65.3%`** *(ρ **`0.888`**)* |
| **`mnli`** *(400, 3-way NLI)* | `86.0%` *(flip `2.5%`)* | `87.8%` *(flip **`0.0%`**)* | `63.0%` *(flip `40%`)* | **`91.0%`** *(ECE **`0.028`**)* |
| **`mmstar`** *(400, unseen vision)* | `48.3%` *(ECE `0.171`)* | `54.8%` *(ECE `0.153`)* | `55.0%` *(flip `50%`)* | **`66.3%`** *(ECE **`0.118`**)* |
| **`banking77`** *(400, 77-way)* | `82.0%` *(ECE **`0.031`**)* | `83.3%` *(ECE `0.050`)* | `63.0%` *(flip `37.5%`)* | **`84.5%`** *(flip **`3.3%`**)* |
| **`mmlu_pro`** *(400, 10-way 0-CoT)* | `37.0%` *(ECE `0.109`)* | `46.5%` *(ECE `0.112`)* | `45.0%` *(flip `62.5%`)* | **`59.0%`** *(ECE **`0.057`**)* |

> **Frozen-backbone ablation takeaway:** Even on `26B-A4B`, training only the `132M`-param `DecisionHead` on top of a frozen causal backbone leaves `37.5–65.0%` option-order flip rates and `0.838` val loss (`73.7%` acc). Jointly adapting the backbone via LoRA (`r=32`) + `embed_vision` + `DecisionHead` slashes val loss to `0.332` (`90.1%` acc), drops `mnli`/`banking77` flip rates to `3.3%`, and adds `+11 to +32 pts` across benchmarks.

---

## Architecture

1. **Tree-Masked Causal MoE Backbone (`google/gemma-4-26B-A4B-it`):**
   - `state` (text/JSON/images) occupies positions `0 .. L_state - 1`.
   - Every question branch `Q_i` starts at logical position `L_state` and attends only to `state` + its own causal prefix (zero cross-question leakage, mathematically verified against sequential forward passes).
   - Preserves Gemma 4 26B-A4B's sparse MoE routing (4B active params), `1024`-token sliding / global attention, and native multimodal vision tower.
2. **2-Layer Bidirectional `DecisionHead` (`132.30M` params, `hidden_size=2816`, `ffn_dim=3840`, `num_heads=8`):**
   - Each option line ends with Gemma 4's built-in `<mask>` token.
   - A 2-layer Pre-Norm bidirectional transformer runs over each question branch so all options cross-attend (handling `"Other / None of the above"` and minimizing option-order bias) before a 2-layer MLP outputs calibrated option logits.
3. **Standalone Merged Checkpoint (`51.91 GB`, zero PEFT):**
   - Trained with LoRA (`r=32, alpha=64`) on language attention + shared dense MLP + vision encoder layers + unfrozen `embed_vision` projector (`62.52M` params) + full `DecisionHead` (`132.30M` params; `194.82M` total trainable), then folded into base weights via `merge_and_unload()` (verified `max_prob_diff = 0.04586` text / `0.00001` multimodal).

---

## Detailed Benchmarks (`n <= 400` / 4,400 Questions, Eager `bf16` on RTX PRO 6000 Blackwell)

`LocalLLaMA/typed-decisions`, multimodal `Lin-Chen/MMStar`, and `TIGER-Lab/MMLU-Pro` are **100% unseen during training** (zero leakage).

| Benchmark | Q's | Acc | ECE ↓ | Brier ↓ | Spearman / MAE | p50 ms (eager) | @0.80 Conf (Acc / Cov) | @0.90 Conf (Acc / Cov) | Flip Rate (60Q) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`typed_decisions`** *(100% unseen)* | 2,000 | **69.1%** | 0.153 | 0.248 | **0.853** / 0.428 | 91.9 | **78.3%** (67% cov) | **81.8%** (53% cov) | 15.0% |
| **`sst2`** *(binary `noul`)* | 400 | **97.0%** | **0.019** | **0.039** | — | **63.0** | **99.5%** (94% cov) | **99.7%** (91% cov) | — |
| **`sst5`** *(5-pt ordinal `score`)* | 400 | **65.3%** | 0.075 | **0.497** | **0.888** / **0.462** | **65.1** | **87.1%** (8% cov) | — | — |
| **`mnli`** *(3-way NLI `choice`)* | 400 | **91.0%** | **0.028** | **0.145** | — | **68.0** | **94.3%** (88% cov) | **95.9%** (79% cov) | **3.3%** |
| **`mmstar`** *(100% unseen vision)* | 400 | **66.3%** | **0.118** | **0.466** | — | 116.1 | **82.5%** (53% cov) | **86.7%** (41% cov) | 18.3% |
| **`banking77`** *(77-way dynamic `choice`)* | 400 | **84.5%** | **0.037** | **0.233** | — | 108.6 | **95.2%** (68% cov) | **97.2%** (55% cov) | **3.3%** |
| **`mmlu_pro`** *(100% unseen 10-way, 0-CoT)* | 400 | **59.0%** | **0.057** | **0.523** | — | **68.4** | **93.4%** (31% cov) | **94.3%** (22% cov) | 40.0% |

**`typed_decisions` per-primitive accuracy (2,000 unseen questions):** `choice = 69.5%`, `noul = 77.5%`, `score = 62.5%` (`MAE = 0.428` on 0–4 scale, `Spearman = 0.853`).

---

## Training Data & Upstream Attributions

Trained on `21,997` bundles (`45,319` calibrated questions; `20,997` train / `1,000` held-out validation & calibration; `5,997` multimodal bundles) for 2 epochs (`2,625` steps, `grad_accum=16`, `lora_lr=8e-5`, `head_lr=2e-4`, `326.5 min`) on 1× NVIDIA RTX PRO 6000 Blackwell (96 GB). Soft probability targets were distilled from **Gemma 4 31B (`google/gemma-4-31B-it`, Apache-2.0)** using 2-permutation order-debiased logprobs alongside train-split ground-truth anchors.

Upstream sources used (train splits only; strict zero-overlap with all eval sets):
- **Synthetic software/agent JSON states** generated by Gemma 4 31B across 24 domains × 4 tones (Apache-2.0 outputs)
- **Conversational states** adapted from `wildchat-1m` (ODC-BY) and `no_robots` (CC-BY-NC-4.0), labeled by Gemma 4 31B
- **Multimodal vision states** adapted from `A-OKVQA` (research/NC), `ChartQA` (GPL-3.0), `DocumentVQA` (research/NC), and `ScienceQA-IMG` (CC-BY-NC-SA-4.0), labeled by Gemma 4 31B
- **Text ground-truth train anchors:** `PolyAI/banking77` (CC-BY-4.0), `SetFit/sst2` & `SetFit/sst5`, `nyu-mll/glue` (`mnli`), `google/boolq` (CC-BY-SA-3.0), `allenai/ai2_arc` (CC-BY-SA-4.0), `allenai/sciq` (CC-BY-NC-3.0)

---

## Usage

**Hardware requirements (`bf16`):** ~54 GB VRAM (fits on a single 80–96 GB A100/H100/RTX PRO 6000, DGX Spark, or multi-GPU `device_map="auto"`). For 24 GB GPUs, use [`Firworks/gemma-decide-e4b-v1`](https://huggingface.co/Firworks/gemma-decide-e4b-v1) (`16.1 GB`) or [`Firworks/gemma-decide-e2b-v1`](https://huggingface.co/Firworks/gemma-decide-e2b-v1) (`10.3 GB`).

### Install

```bash
uv pip install "gemma-decide[serve] @ git+https://github.com/firworksyt/gemma-decide.git"
# or clone the repo:
# git clone https://github.com/firworksyt/gemma-decide && cd gemma-decide && uv sync --extra serve
```

### Python

```python
import torch
from gemma_decide.model import GemmaDecideModel
from gemma_decide.schema import ChoiceQuestion, DecisionRequest, NoulQuestion, ScoreQuestion

model, processor = GemmaDecideModel.from_checkpoint(
    "Firworks/gemma-decide-26b-a4b-v1",
    dtype=torch.bfloat16,
    device_map="cuda:0",
)

req = DecisionRequest(
    state={"ticket": "My debit card was declined twice at the grocery store."},
    questions={
        "urgent": NoulQuestion(instructions="Requires immediate customer support action."),
        "intent": ChoiceQuestion(
            instructions="Select the customer intent.",
            criteria={
                "declined_card_payment": "Card payment was declined",
                "lost_or_stolen_card": "Card was lost or stolen",
                "card_delivery": "Waiting for card delivery",
            },
        ),
        "frustration": ScoreQuestion(
            instructions="Rate user frustration level.",
            criteria=["Calm", "Mildly annoyed", "Frustrated", "Very angry"],
        ),
    },
)
resp = model.decide(req, processor)
print(resp.model_dump_json(indent=2))
```

### FastAPI Server (`/v1/decisions` & `/v1/systemone`)

```bash
uv run python scripts/serve.py \
  --checkpoint Firworks/gemma-decide-26b-a4b-v1 \
  --warmup --host 127.0.0.1 --port 8080
```

---

## Limitations & Intended Use

- **System 1 gatekeeper, not a full System 2 reasoner:** Excels at multimodal triage, computer-use screenshot verification, knowledge-heavy routing, high-precision NLI/claim verification, and batch LLM-as-a-judge evaluation. For hard multi-step math, code synthesis, or complex reasoning, gate on `confidence >= 0.80` (which hits `93.4%` on `mmlu_pro` and `82.5%` on `mmstar`) and escalate uncertain cases to a System 2 reasoning model.
- **Vision resolution:** Trained at a `280` soft-token image budget (compatible with all three Gemma Decide tiers). Because `26B-A4B` has a `1024`-token sliding window, future v2 runs trained at `560+` soft tokens may further improve dense OCR and small-text diagrams.
- **Non-commercial v1 weights:** Use for research, evaluation, and non-commercial prototypes; await a clean Apache-2.0 v2 checkpoint for commercial production deployments.
