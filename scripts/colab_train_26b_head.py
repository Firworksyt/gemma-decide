"""Remote Colab A100-80GB/H100/G4 runner for EXP-005: Frozen Gemma 4 26B-A4B + DecisionHead-only.

Trains the snap-on 2-layer bidirectional DecisionHead on top of frozen `google/gemma-4-26B-A4B-it`
for 2 epochs, immediately evaluates BOTH epoch_1 and epoch_2 across all 7 benchmarks (n<=100/bench
+ option-order flip rate + selective-confidence curve) while the 26B backbone is already on GPU,
and packages the compact head checkpoints + eval JSONs for fast download.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import tarfile
from pathlib import Path

WORK_DIR = Path("/content/gemma-decide")
CKPT_DIR = Path("/content/checkpoints/gemma_decide_26b_head_v1")
EVAL_DIR = Path("/content/eval_26b_head_v1")
OUT_TAR = Path("/content/gemma_decide_26b_head_out.tar.gz")
MODEL_ID = "google/gemma-4-26B-A4B-it"

os.chdir(WORK_DIR)
if str(WORK_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "src"))

import torch
import transformers

gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
print(
    f"[26b-head] GPU: {gpu_name} ({vram_gb:.1f} GB) | "
    f"torch={torch.__version__} | transformers={transformers.__version__}",
    flush=True,
)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from gemma_decide.data.dataset import load_jsonl_dataset
from gemma_decide.eval import (
    BENCHMARK_LOADERS,
    evaluate_choice_flip_rate,
    evaluate_model,
)
from gemma_decide.model import GemmaDecideModel
from gemma_decide.train import TrainConfig, train_gemma_decide

print("[26b-head] Loading data/generated/gemma_decide_v1.jsonl...", flush=True)
examples = load_jsonl_dataset("data/generated/gemma_decide_v1.jsonl")
print(f"[26b-head] Loaded {len(examples)} bundles!", flush=True)

cfg = TrainConfig(
    model_id=MODEL_ID,
    output_dir=str(CKPT_DIR),
    epochs=2,
    grad_accum=16,
    head_lr=5e-4,
    freeze_backbone=True,
    train_vision_proj=False,
    train_vision_lora=False,
    grad_checkpointing=False,
    shuffle_choice_options=True,
    cal_fraction=0.06,
    max_cal_bundles=1000,
    max_seq_tokens=2048,
    prefetch_workers=8,
    local_files_only=False,
    device="cuda:0",
    seed=42,
    log_every=25,
)

summary = train_gemma_decide(examples, cfg)
print("[26b-head] Training summary:", summary, flush=True)

# Immediately evaluate epoch_1 and epoch_2 on all 7 benchmarks (n<=100/bench) on the same 80GB GPU
EVAL_DIR.mkdir(parents=True, exist_ok=True)
gc.collect()
torch.cuda.empty_cache()

print(f"[26b-head] Loading frozen {MODEL_ID} once for 7-benchmark eval (n<=100/bench)...", flush=True)
model, processor = GemmaDecideModel.from_pretrained_backbone(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map="cuda:0",
    local_files_only=True,
)
model.eval()

benchmarks = ["typed_decisions", "sst2", "sst5", "mnli", "mmstar", "banking77", "mmlu_pro"]
loaded_benchmarks = {b: BENCHMARK_LOADERS[b](max_samples=100) for b in benchmarks}

for ep_name in ("epoch_1", "epoch_2"):
    ep_dir = CKPT_DIR / ep_name
    if not ep_dir.exists():
        continue
    model.load_decision_head(ep_dir)
    model.eval()
    print(f"\n[26b-head] === Evaluating {ep_name} (n<=100/bench) ===", flush=True)
    ep_metrics = []
    for bname in benchmarks:
        samples = loaded_benchmarks[bname]
        m = evaluate_model(model, processor, samples)
        ep_metrics.append(m)
        fr, n_chk = evaluate_choice_flip_rate(model, processor, samples, max_questions=40)
        flip_str = f" | flip={fr * 100:.1f}% ({n_chk}Q)" if n_chk > 0 else ""
        sel80 = m.selective_acc.get("0.80")
        sel_str = (
            f" | @0.80: {sel80['accuracy'] * 100:.1f}% ({sel80['coverage'] * 100:.0f}% cov)"
            if sel80 and sel80["coverage"] > 0
            else ""
        )
        print(
            f"  {bname:16s} | acc={m.accuracy * 100:5.1f}% | ece={m.ece:.3f} | "
            f"brier={m.brier:.3f} | p50={m.latency_p50_ms:.1f}ms{sel_str}{flip_str}",
            flush=True,
        )
    out_json = EVAL_DIR / f"eval_26b_head_{ep_name}_100.json"
    out_json.write_text(json.dumps([m.__dict__ for m in ep_metrics], indent=2) + "\n")
    print(f"[26b-head] Saved {out_json}", flush=True)

# Package compact head checkpoints + eval JSONs for fast download
print(f"[26b-head] Packaging {CKPT_DIR} + {EVAL_DIR} -> {OUT_TAR}...", flush=True)
with tarfile.open(OUT_TAR, "w:gz") as tf:
    tf.add(CKPT_DIR, arcname="gemma_decide_26b_head_v1")
    tf.add(EVAL_DIR, arcname="eval_26b_head_v1")
print(
    f"[26b-head] Ready for download: {OUT_TAR} ({OUT_TAR.stat().st_size / 1e6:.1f} MB)",
    flush=True,
)
