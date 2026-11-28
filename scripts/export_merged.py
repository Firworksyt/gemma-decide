"""Merge LoRA adapters + vision projector + DecisionHead into a standalone fast checkpoint.

Example:
  HF_HUB_OFFLINE=1 uv run python scripts/export_merged.py \
      --checkpoint checkpoints/gemma_decide_v1 \
      --output checkpoints/gemma_decide_v1_merged \
      --verify
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from PIL import Image
from rich.console import Console

from gemma_decide.model import GemmaDecideModel
from gemma_decide.schema import ChoiceQuestion, DecisionRequest, NoulQuestion, ScoreQuestion

console = Console()


def _max_prob_diff(r1, r2) -> float:
    diffs: list[float] = []
    for qid in r1.decisions:
        d1, d2 = r1.decisions[qid], r2.decisions[qid]
        if hasattr(d1, "noul"):
            diffs.append(abs(d1.noul - d2.noul))
        elif hasattr(d1, "probabilities") and isinstance(d1.probabilities, dict):
            diffs.extend(abs(d1.probabilities[k] - d2.probabilities[k]) for k in d1.probabilities)
        elif hasattr(d1, "probabilities"):
            diffs.extend(abs(a - b) for a, b in zip(d1.probabilities, d2.probabilities))
    return max(diffs) if diffs else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a standalone merged Gemma Decide checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Source LoRA checkpoint directory")
    parser.add_argument("--output", type=str, required=True, help="Destination merged checkpoint directory")
    parser.add_argument("--model-id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--local-files-only", action="store_true", default=True)
    parser.add_argument("--verify", action="store_true", help="Reload merged checkpoint and verify output equivalence")
    args = parser.parse_args()

    t0 = time.perf_counter()
    console.print(f"[cyan]Loading LoRA checkpoint {args.checkpoint} (unmerged for optional verification)...[/cyan]")
    model, processor = GemmaDecideModel.from_checkpoint(
        args.checkpoint,
        base_model_id=args.model_id,
        dtype=torch.bfloat16,
        device_map=args.device,
        local_files_only=args.local_files_only,
        merge_lora=not args.verify,
    )

    test_reqs: list[DecisionRequest] = []
    ref_resps = []
    if args.verify:
        test_reqs = [
            DecisionRequest(
                state={"ticket": "My debit card was declined twice at the grocery store today."},
                questions={
                    "urgent": NoulQuestion(instructions="This issue requires immediate customer action."),
                    "intent": ChoiceQuestion(
                        instructions="Select the support category.",
                        criteria={
                            "declined_card_payment": "Card payment declined",
                            "lost_or_stolen_card": "Lost or stolen card",
                            "card_delivery": "Waiting for card delivery",
                        },
                    ),
                    "frustration": ScoreQuestion(
                        instructions="Rate user frustration level.",
                        criteria=["Calm", "Mildly annoyed", "Frustrated", "Very angry"],
                    ),
                },
            ),
            DecisionRequest(
                state="Inspect the attached solid blue test image.",
                images=[Image.new("RGB", (224, 224), color=(30, 90, 220))],
                questions={
                    "color": ChoiceQuestion(
                        instructions="What is the dominant color in this image?",
                        criteria={"red": "Red", "green": "Green", "blue": "Blue"},
                    )
                },
            ),
        ]
        ref_resps = [model.decide(req, processor) for req in test_reqs]

    console.print(f"[cyan]Merging LoRA weights and saving standalone checkpoint -> {args.output}...[/cyan]")
    out_dir = model.save_merged(args.output, processor=processor)
    elapsed = time.perf_counter() - t0
    console.print(f"[green]Saved merged checkpoint to {out_dir} ({elapsed:.1f}s)[/green]")

    if args.verify:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        console.print("[cyan]Reloading standalone merged checkpoint (zero PEFT) for equivalence check...[/cyan]")
        reloaded, reloaded_proc = GemmaDecideModel.from_checkpoint(
            out_dir,
            dtype=torch.bfloat16,
            device_map=args.device,
        )
        for i, (req, ref) in enumerate(zip(test_reqs, ref_resps)):
            got = reloaded.decide(req, reloaded_proc)
            diff = _max_prob_diff(ref, got)
            console.print(f"  verify[{i}] max_prob_diff={diff:.5f} | latency={got.latency_ms:.1f}ms")
            if diff > 0.05:
                raise RuntimeError(f"Merged checkpoint diverged on verify[{i}]: max_prob_diff={diff:.5f}")
        console.print("[bold green]Verification PASSED! Standalone merged checkpoint matches LoRA.[/bold green]")

    size_gb = sum(f.stat().st_size for f in Path(out_dir).rglob("*") if f.is_file()) / 1e9
    console.print(f"Total merged checkpoint size: {size_gb:.2f} GB")


if __name__ == "__main__":
    main()
