"""Launch the Gemma Decide FastAPI server.

Example:
  HF_HUB_OFFLINE=1 uv run --extra serve python scripts/serve.py \
      --checkpoint checkpoints/gemma_decide_v1_merged \
      --compile --warmup --host 127.0.0.1 --port 8080
"""

from __future__ import annotations

import argparse
import time

import torch
import uvicorn
from PIL import Image
from rich.console import Console

from gemma_decide.model import GemmaDecideModel
from gemma_decide.schema import ChoiceQuestion, DecisionRequest, NoulQuestion, ScoreQuestion
from gemma_decide.server import create_app

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Gemma Decide over HTTP (FastAPI).")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/gemma_decide_v1_merged",
        help="Path to merged or LoRA checkpoint directory.",
    )
    parser.add_argument("--model-id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--compile", action="store_true", help="Compile model with torch.compile(dynamic=True).")
    parser.add_argument("--no-merge-lora", action="store_true", help="Keep LoRA adapters unmerged.")
    parser.add_argument("--warmup", action="store_true", help="Run text + image warmup requests before serving.")
    parser.add_argument("--local-files-only", action="store_true", default=True)
    parser.add_argument(
        "--allow-local-image-paths",
        action="store_true",
        help="Allow local filesystem image paths in HTTP requests (disabled by default for security).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    console.print(f"[bold cyan]Loading Gemma Decide from {args.checkpoint} on {args.device}...[/bold cyan]")
    model, processor = GemmaDecideModel.from_checkpoint(
        args.checkpoint,
        base_model_id=args.model_id,
        dtype=torch.bfloat16,
        device_map=args.device,
        local_files_only=args.local_files_only,
        merge_lora=not args.no_merge_lora,
    )
    console.print(f"[green]Model loaded in {time.perf_counter() - t0:.1f}s[/green]")

    if args.compile:
        console.print("[cyan]Enabling torch.compile(dynamic=True)...[/cyan]")
        model.compile_for_inference(dynamic=True)

    if args.warmup:
        console.print("[cyan]Running startup warmup (text + multimodal)...[/cyan]")
        tw = time.perf_counter()
        _ = model.decide(
            DecisionRequest(
                state={"event": "warmup", "message": "System health check"},
                questions={
                    "ok": NoulQuestion(instructions="Is this a warmup message?"),
                    "kind": ChoiceQuestion(
                        instructions="Select event kind.",
                        criteria={"warmup": "Warmup check", "prod": "Production event"},
                    ),
                    "severity": ScoreQuestion(
                        instructions="Rate severity.",
                        criteria=["Low", "Medium", "High"],
                    ),
                },
            ),
            processor,
        )
        _ = model.decide(
            DecisionRequest(
                state="Warmup image check.",
                images=[Image.new("RGB", (224, 224), color=(128, 128, 128))],
                questions={
                    "color": ChoiceQuestion(
                        instructions="Select tone.",
                        criteria={"dark": "Dark", "mid": "Gray", "light": "Bright"},
                    )
                },
            ),
            processor,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        console.print(f"[green]Warmup finished in {time.perf_counter() - tw:.1f}s[/green]")

    app = create_app(
        model,
        processor,
        model_name=args.checkpoint,
        device=args.device,
        compiled=args.compile,
        allow_local_image_paths=args.allow_local_image_paths,
    )
    console.print(f"[bold green]Listening on http://{args.host}:{args.port} (/health, /v1/decisions, /v1/systemone)[/bold green]")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
