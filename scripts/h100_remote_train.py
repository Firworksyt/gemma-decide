"""Remote Colab GPU runner for EXP-003 (from /content/gemma-decide or bundle tarball)."""

from __future__ import annotations

import os
import subprocess
import sys
import tarfile
from pathlib import Path

WORK_DIR = Path("/content/gemma-decide")
BUNDLE = Path("/content/gemma_decide_h100_bundle.tar.gz")
CKPT_DIR = Path("/content/checkpoints/gemma_decide_v1")
CKPT_TAR = Path("/content/gemma_decide_v1_ckpt.tar.gz")

# 1. Unpack repo + dataset bundle onto fast local NVMe if not already extracted
if not (WORK_DIR / "data/generated/gemma_decide_v1.jsonl").exists():
    if not BUNDLE.exists():
        raise FileNotFoundError(
            f"Neither {WORK_DIR / 'data/generated/gemma_decide_v1.jsonl'} nor {BUNDLE} found."
        )
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[colab-train] Extracting {BUNDLE} -> {WORK_DIR}...", flush=True)
    with tarfile.open(BUNDLE, "r:gz") as tf:
        tf.extractall(WORK_DIR)

os.chdir(WORK_DIR)
if str(WORK_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORK_DIR / "src"))

# Ensure torchvision is present for Gemma4Processor
try:
    import torchvision  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torchvision"])

import torch
import transformers

gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
use_grad_ckpt = vram_gb < 55.0

print(
    f"[colab-train] GPU: {gpu_name} ({vram_gb:.1f} GB) | "
    f"grad_checkpointing={use_grad_ckpt} | "
    f"torch={torch.__version__} | transformers={transformers.__version__}",
    flush=True,
)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from gemma_decide.data.dataset import load_jsonl_dataset
from gemma_decide.train import TrainConfig, train_gemma_decide

print("[colab-train] Loading data/generated/gemma_decide_v1.jsonl...", flush=True)
examples = load_jsonl_dataset("data/generated/gemma_decide_v1.jsonl")
print(f"[colab-train] Loaded {len(examples)} bundles!", flush=True)

cfg = TrainConfig(
    model_id="google/gemma-4-E2B-it",
    output_dir=str(CKPT_DIR),
    epochs=2,
    grad_accum=16,
    lora_r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    lora_lr=1e-4,
    head_lr=3e-4,
    train_vision_proj=True,
    train_vision_lora=True,
    grad_checkpointing=use_grad_ckpt,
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
print("[colab-train] Training summary:", summary, flush=True)

# Package final checkpoint (top-level + epoch_1 + epoch_2) for fast download
print(f"[colab-train] Packaging {CKPT_DIR} -> {CKPT_TAR}...", flush=True)
with tarfile.open(CKPT_TAR, "w:gz") as tf:
    tf.add(CKPT_DIR, arcname="gemma_decide_v1")
print(
    f"[colab-train] Ready for download: {CKPT_TAR} ({CKPT_TAR.stat().st_size / 1e6:.1f} MB)",
    flush=True,
)
