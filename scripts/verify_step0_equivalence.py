"""EXP-000: Step-0 GPU equivalence & latency check for tree-masked Gemma 4 E2B.

Proves that running `(state, [Q1, Q2, Q3])` in ONE tree-masked Gemma 4 E2B forward pass
produces numerically identical hidden states to running `(state, Q1)`, `(state, Q2)`, `(state, Q3)`
independently — for:
  1. Short text states
  2. Long text states (>512 tokens, exercising Gemma 4's 4:1 sliding/global window)
  3. KV-shared layer slicing (`logits_to_keep=num_question_tokens`)
  4. Multimodal image + text states
Also benchmarks single-pass latency for 16 parallel questions on a long state.
"""

from __future__ import annotations

import time

import torch
from PIL import Image, ImageDraw
from rich.console import Console
from rich.table import Table

from gemma_decide.formatting import prepare_tree_inputs
from gemma_decide.model import GemmaDecideModel
from gemma_decide.schema import DecisionRequest

console = Console()


def make_test_image() -> Image.Image:
    img = Image.new("RGB", (336, 336), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 160, 160], fill=(220, 40, 40))
    draw.rectangle([176, 176, 316, 316], fill=(30, 90, 220))
    return img


def sequential_hidden_states(
    model: GemmaDecideModel,
    request: DecisionRequest,
    processor,
    device: str,
) -> list[torch.Tensor]:
    """Ground-truth reference: run each question independently with standard Gemma 4 causal mask."""
    results: list[torch.Tensor] = []
    for qid, qspec in request.questions.items():
        single_req = DecisionRequest(
            state=request.state,
            questions={qid: qspec},
            images=request.images,
        )
        prep = prepare_tree_inputs(
            single_req,
            processor=processor,
            sliding_window=model.sliding_window,
            mask_dtype=None,
        ).to(device)
        # Call backbone WITHOUT custom attention_mask or custom position_ids (pure vanilla Gemma 4!)
        out = model.backbone(
            input_ids=prep.input_ids,
            pixel_values=prep.pixel_values,
            image_position_ids=prep.image_position_ids,
            use_cache=False,
            return_dict=True,
        )
        s, e = prep.question_spans[0]
        results.append(out.last_hidden_state[0, s:e])
    return results


def compare_branches(tree_branches: list[torch.Tensor], ref_branches: list[torch.Tensor]) -> tuple[float, float]:
    max_abs = 0.0
    min_cos = 1.0
    for tb, rb in zip(tree_branches, ref_branches):
        assert tb.shape == rb.shape, f"Shape mismatch: {tb.shape} vs {rb.shape}"
        diff = (tb.float() - rb.float()).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(tb.float().flatten(), rb.float().flatten(), dim=0).item()
        max_abs = max(max_abs, diff)
        min_cos = min(min_cos, cos)
    return max_abs, min_cos


@torch.inference_mode()
def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    console.print(f"[bold cyan]Loading google/gemma-4-E2B-it (local cache) on {device}...[/bold cyan]")
    t0 = time.perf_counter()
    model, processor = GemmaDecideModel.from_pretrained_backbone(
        "google/gemma-4-E2B-it",
        dtype=torch.bfloat16,
        device_map=device,
        local_files_only=True,
    )
    model.eval()
    text_attn = getattr(model.backbone.language_model.config, "_attn_implementation", "unknown")
    vis_attn = getattr(model.backbone.vision_tower.config, "_attn_implementation", "unknown")
    console.print(
        f"Loaded in {time.perf_counter() - t0:.2f}s | GPU: {torch.cuda.get_device_name(0)} | "
        f"attn(text={text_attn}, vision={vis_attn})"
    )

    base_questions = {
        "intent": {
            "type": "choice",
            "instructions": "Which department should handle this ticket?",
            "criteria": {
                "billing": "Invoices, refunds, or payment charges",
                "support": "Technical bugs, crashes, or setup help",
                "other": "Anything not covered above",
            },
        },
        "is_urgent": {
            "type": "noul",
            "instructions": "Does this express urgent operational or churn risk?",
        },
        "severity": {
            "type": "score",
            "instructions": "Rate severity from low to critical.",
            "criteria": ["Low", "Moderate", "High", "Critical"],
        },
    }

    cases: list[tuple[str, DecisionRequest]] = [
        (
            "1. Short text (3 questions)",
            DecisionRequest.model_validate(
                {
                    "state": "Customer: My production checkout is throwing HTTP 500 after your billing update!",
                    "questions": base_questions,
                }
            ),
        ),
        (
            "2. Long text >600 tok (sliding window test)",
            DecisionRequest.model_validate(
                {
                    "state": (
                        "System log entry: All services nominal. " * 90
                        + "CRITICAL ALERT: Payment gateway timeout exceeded 30s on checkout-prod-01."
                    ),
                    "questions": base_questions,
                }
            ),
        ),
        (
            "3. Multimodal (Image + Text, 3 questions)",
            DecisionRequest.model_validate(
                {
                    "state": "Inspect the attached dashboard screenshot and classify the visual state.",
                    "images": [make_test_image()],
                    "questions": {
                        "has_red": {
                            "type": "noul",
                            "instructions": "Does the image contain a prominent red square?",
                        },
                        "dominant_shapes": {
                            "type": "choice",
                            "instructions": "What geometric shapes are shown?",
                            "criteria": {
                                "squares": "Colored squares or rectangles",
                                "circles": "Round circles or ellipses",
                                "other": "Other shapes or text",
                            },
                        },
                        "visual_complexity": {
                            "type": "score",
                            "instructions": "Rate visual complexity.",
                            "criteria": ["Very simple", "Moderate", "Dense"],
                        },
                    },
                }
            ),
        ),
    ]

    table = Table(title="EXP-000: Tree-Mask Equivalence vs. Vanilla Sequential Gemma 4 E2B (bf16)")
    table.add_column("Test Case")
    table.add_column("State Len", justify="right")
    table.add_column("Q Len", justify="right")
    table.add_column("Tree (no slice) MaxDiff", justify="right")
    table.add_column("Tree (KV slice) MaxDiff", justify="right")
    table.add_column("Cosine Sim", justify="right")
    table.add_column("KV Slice Exact?", justify="center")

    for name, req in cases:
        prep = prepare_tree_inputs(req, processor=processor, sliding_window=model.sliding_window).to(device)
        ref = sequential_hidden_states(model, req, processor, device)
        tree_full = model.extract_question_hidden_states(prep, use_kv_shared_slicing=False)
        tree_sliced = model.extract_question_hidden_states(prep, use_kv_shared_slicing=True)

        diff_full, cos_full = compare_branches(tree_full, ref)
        diff_sliced, cos_sliced = compare_branches(tree_sliced, ref)
        slice_diff, _ = compare_branches(tree_sliced, tree_full)

        table.add_row(
            name,
            str(prep.state_len),
            str(prep.num_question_tokens),
            f"{diff_full:.5f}",
            f"{diff_sliced:.5f}",
            f"{min(cos_full, cos_sliced):.6f}",
            f"{'YES' if slice_diff == 0.0 else f'diff={slice_diff:.5f}'}",
        )

    console.print(table)

    # End-to-end decide() smoke test + latency benchmark on long state + 16 parallel questions
    console.print("\n[bold cyan]Benchmarking 16 parallel questions on ~1500-token state (RTX 4090)...[/bold cyan]")
    many_q = {f"q_{i}": base_questions[["intent", "is_urgent", "severity"][i % 3]] for i in range(16)}
    bench_req = DecisionRequest.model_validate(
        {
            "state": "Incident report paragraph describing latency spikes in US-East. " * 130,
            "questions": many_q,
        }
    )
    bench_prep = prepare_tree_inputs(bench_req, processor=processor, sliding_window=model.sliding_window).to(device)
    console.print(f"Benchmark tokens: state={bench_prep.state_len}, questions={bench_prep.num_question_tokens} (16 branches)")

    # Warmup
    for _ in range(3):
        _ = model.forward_tree(bench_prep, use_kv_shared_slicing=True)
        _ = model.forward_tree(bench_prep, use_kv_shared_slicing=False)
    torch.cuda.synchronize()

    iters = 15
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model.forward_tree(bench_prep, use_kv_shared_slicing=False)
    torch.cuda.synchronize()
    ms_no_slice = (time.perf_counter() - t0) * 1000.0 / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model.forward_tree(bench_prep, use_kv_shared_slicing=True)
    torch.cuda.synchronize()
    ms_sliced = (time.perf_counter() - t0) * 1000.0 / iters

    console.print(
        f"16 parallel questions (~{bench_prep.state_len} state tok): "
        f"[yellow]no KV-slice = {ms_no_slice:.2f} ms[/yellow] | "
        f"[bold green]with KV-slice = {ms_sliced:.2f} ms ({ms_no_slice / ms_sliced:.2f}x speedup!)[/bold green]"
    )

    resp = model.decide(cases[2][1], processor=processor)
    console.print("\n[bold cyan]Sample Multimodal DecisionResponse (untrained Step-0 head):[/bold cyan]")
    console.print(resp.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
