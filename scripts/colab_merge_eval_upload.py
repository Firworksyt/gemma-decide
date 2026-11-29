"""Merge a LoRA Gemma Decide checkpoint, verify equivalence, run n<=400 eval, and upload to HF.

Designed to run directly on a Colab G4/H100 VM after training so large merged checkpoints
(e.g. 52 GB for 26B-A4B, 16 GB for E4B) upload over Google's datacenter link directly into a
private HuggingFace staging repository instead of streaming over SSH.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

WORK_DIR = Path("/content/gemma-decide")
if WORK_DIR.exists():
    os.chdir(WORK_DIR)
    if str(WORK_DIR / "src") not in sys.path:
        sys.path.insert(0, str(WORK_DIR / "src"))

import torch
from huggingface_hub import HfApi
from PIL import Image

from gemma_decide.eval import (
    BENCHMARK_LOADERS,
    evaluate_choice_flip_rate,
    evaluate_model,
)
from gemma_decide.model import GemmaDecideModel
from gemma_decide.schema import ChoiceQuestion, DecisionRequest, NoulQuestion, ScoreQuestion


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
    parser = argparse.ArgumentParser(description="Merge, verify, evaluate (n<=400), and upload to HF.")
    parser.add_argument("--ckpt-dir", type=str, required=True)
    parser.add_argument("--base-model-id", type=str, required=True)
    parser.add_argument("--merged-dir", type=str, required=True)
    parser.add_argument("--eval-out", type=str, required=True)
    parser.add_argument("--hf-repo-id", type=str, required=True)
    parser.add_argument("--max-samples", type=int, default=400)
    parser.add_argument("--private", action="store_true", default=True)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0 = time.perf_counter()
    print(f"[merge-upload] 1/4 Loading unmerged LoRA checkpoint: {args.ckpt_dir}", flush=True)
    model, processor = GemmaDecideModel.from_checkpoint(
        args.ckpt_dir,
        base_model_id=args.base_model_id,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=True,
        merge_lora=False,
    )

    verify_reqs = [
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
    ref_resps = [model.decide(req, processor) for req in verify_reqs]

    merged_dir = Path(args.merged_dir)
    print(f"[merge-upload] 2/4 Merging & saving standalone checkpoint -> {merged_dir}", flush=True)
    model.save_merged(merged_dir, processor=processor)
    size_gb = sum(f.stat().st_size for f in merged_dir.rglob("*") if f.is_file()) / 1e9
    print(f"[merge-upload] Saved merged checkpoint ({size_gb:.2f} GB) in {time.perf_counter()-t0:.1f}s", flush=True)

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    print("[merge-upload] Reloading standalone merged checkpoint (zero PEFT) for verification + eval...", flush=True)
    reloaded, reloaded_proc = GemmaDecideModel.from_checkpoint(
        merged_dir,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=True,
    )
    reloaded.eval()
    for i, (req, ref) in enumerate(zip(verify_reqs, ref_resps)):
        got = reloaded.decide(req, reloaded_proc)
        diff = _max_prob_diff(ref, got)
        print(f"  verify[{i}] max_prob_diff={diff:.5f} | latency={got.latency_ms:.1f}ms", flush=True)
        if diff > 0.05:
            raise RuntimeError(f"Merged checkpoint diverged on verify[{i}]: max_prob_diff={diff:.5f}")
    print("[merge-upload] Merge verification PASSED!", flush=True)

    print(f"[merge-upload] 3/4 Running full 7-benchmark eval (n<={args.max_samples}/bench)...", flush=True)
    benchmarks = ["typed_decisions", "sst2", "sst5", "mnli", "mmstar", "banking77", "mmlu_pro"]
    eval_metrics = []
    md_rows = []
    for bname in benchmarks:
        samples = BENCHMARK_LOADERS[bname](max_samples=args.max_samples)
        m = evaluate_model(reloaded, reloaded_proc, samples)
        entry = dict(m.__dict__)
        flip_str = ""
        if bname in ("mnli", "typed_decisions", "mmstar", "mmlu_pro", "banking77"):
            fr, n_chk = evaluate_choice_flip_rate(reloaded, reloaded_proc, samples, max_questions=60)
            entry["choice_flip_rate"] = fr
            entry["choice_flip_checked"] = n_chk
            flip_str = f" | flip={fr * 100:.1f}% ({n_chk}Q)"
        eval_metrics.append(entry)
        sel80 = m.selective_acc.get("0.80")
        sel_str = (
            f" | @0.80: {sel80['accuracy'] * 100:.1f}% ({sel80['coverage'] * 100:.0f}% cov)"
            if sel80 and sel80["coverage"] > 0
            else ""
        )
        print(
            f"  {bname:16s} | n={m.n_questions:4d} | acc={m.accuracy * 100:5.1f}% | "
            f"ece={m.ece:.3f} | brier={m.brier:.3f} | p50={m.latency_p50_ms:.1f}ms{sel_str}{flip_str}",
            flush=True,
        )
        md_rows.append(
            f"| `{bname}` | {m.n_questions} | **{m.accuracy * 100:.1f}%** | {m.ece:.3f} | "
            f"{m.brier:.3f} | {m.latency_p50_ms:.1f} ms |"
        )

    eval_out = Path(args.eval_out)
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(json.dumps(eval_metrics, indent=2) + "\n")
    print(f"[merge-upload] Saved full eval JSON -> {eval_out}", flush=True)

    # Free GPU before HF upload
    del reloaded, reloaded_proc
    gc.collect()
    torch.cuda.empty_cache()

    # Write staging README.md inside merged_dir
    readme_text = (
        "---\n"
        "license: cc-by-nc-4.0\n"
        "base_model:\n"
        f"  - {args.base_model_id}\n"
        "tags:\n"
        "  - gemma4\n"
        "  - gemma-decide\n"
        "  - decision-model\n"
        "  - system-1\n"
        "---\n\n"
        f"# {args.hf_repo_id}\n\n"
        f"Standalone merged `bf16` Gemma Decide checkpoint adapted from `{args.base_model_id}`.\n\n"
        f"## Evaluation (`n<={args.max_samples}/bench`, eager `bf16`)\n\n"
        "| Benchmark | Questions | Accuracy | ECE | Brier | p50 Latency |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: |\n"
        + "\n".join(md_rows)
        + "\n\nCode: https://github.com/firworksyt/gemma-decide\n"
    )
    (merged_dir / "README.md").write_text(readme_text)

    print(
        f"[merge-upload] 4/4 Uploading {merged_dir} ({size_gb:.2f} GB) -> "
        f"{args.hf_repo_id} (private={args.private})...",
        flush=True,
    )
    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    api.create_repo(repo_id=args.hf_repo_id, repo_type="model", private=args.private, exist_ok=True)
    t_up = time.perf_counter()
    api.upload_folder(
        folder_path=str(merged_dir),
        repo_id=args.hf_repo_id,
        repo_type="model",
        commit_message=f"Upload standalone merged bf16 {args.hf_repo_id}",
    )
    print(
        f"[merge-upload] UPLOAD COMPLETE -> https://huggingface.co/{args.hf_repo_id} "
        f"in {time.perf_counter() - t_up:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
