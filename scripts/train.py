"""CLI to train Gemma Decide (Language + Vision LoRA + DecisionHead) on RTX 4090 or H100.

Examples:
  # Cloud H100 (80GB, fast, no grad checkpointing, rank 32 + vision LoRA):
  uv run python scripts/train.py \\
    --data data/generated/gemma_decide_v1.jsonl \\
    --output-dir checkpoints/gemma_decide_v1 \\
    --epochs 2 --grad-accum 16 --lora-r 32 --lora-alpha 64 --no-grad-checkpoint

  # Local RTX 4090 (24GB, grad checkpointing enabled):
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run python scripts/train.py \\
    --data data/generated/gemma_decide_v1.jsonl \\
    --output-dir checkpoints/gemma_decide_v1 \\
    --epochs 2 --grad-accum 16 --lora-r 32 --lora-alpha 64 --local-files-only
"""

from __future__ import annotations

import argparse

from gemma_decide.data.dataset import load_jsonl_dataset
from gemma_decide.train import TrainConfig, train_gemma_decide


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Gemma Decide on generated JSONL dataset.")
    parser.add_argument("--data", nargs="+", required=True, help="One or more JSONL dataset paths.")
    parser.add_argument("--output-dir", type=str, default="checkpoints/gemma_decide_v1")
    parser.add_argument("--model-id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--max-seq-tokens", type=int, default=2048)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--no-vision-lora", action="store_true")
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze entire backbone and train DecisionHead only.")
    parser.add_argument("--no-grad-checkpoint", action="store_true")
    parser.add_argument("--prefetch-workers", type=int, default=4)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    examples = []
    for p in args.data:
        examples.extend(load_jsonl_dataset(p, max_examples=args.max_examples))

    cfg = TrainConfig(
        model_id=args.model_id,
        output_dir=args.output_dir,
        epochs=args.epochs,
        grad_accum=args.grad_accum,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_lr=args.lora_lr,
        head_lr=args.head_lr,
        max_seq_tokens=args.max_seq_tokens,
        train_vision_lora=not args.no_vision_lora,
        freeze_backbone=args.freeze_backbone,
        grad_checkpointing=not args.no_grad_checkpoint,
        prefetch_workers=args.prefetch_workers,
        local_files_only=args.local_files_only,
        device=args.device,
        seed=args.seed,
    )
    train_gemma_decide(examples, cfg)


if __name__ == "__main__":
    main()
