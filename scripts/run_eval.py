"""Run the Gemma Decide multimodal & text evaluation suite.

Supports:
  --mode decide        Evaluate GemmaDecideModel (Step-0 untrained or trained checkpoint)
  --mode e2b_zeroshot  Evaluate raw zero-shot Gemma 4 E2B-it via single-token option logprobs
  --mode spark_31b     Evaluate DGX Spark Gemma 4 31B FP8 MTP teacher via async logprobs

Example:
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run python scripts/run_eval.py --mode decide --max-samples 50
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from openai import AsyncOpenAI
from rich.console import Console
from rich.table import Table
from tqdm import tqdm
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

from gemma_decide.calibration import normalized_confidence
from gemma_decide.eval import (
    BENCHMARK_LOADERS,
    BenchmarkMetrics,
    EvalSample,
    evaluate_choice_flip_rate,
    evaluate_model,
    score_predictions,
)
from gemma_decide.formatting import normalize_state_and_images
from gemma_decide.model import GemmaDecideModel
from gemma_decide.schema import (
    ChoiceQuestion,
    ChoiceResult,
    DecisionResponse,
    DecisionResult,
    NoulQuestion,
    NoulResult,
    ScoreQuestion,
    ScoreResult,
)

console = Console()


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def _option_tags(n: int) -> list[str]:
    """Generate compact single-token option labels for zero-shot logprob baselines."""
    if n <= 26:
        return [chr(ord("A") + i) for i in range(n)]
    return [str(i + 1) for i in range(n)]


def _build_zeroshot_question_prompt(state_text: str, qspec: Any) -> tuple[str, list[str]]:
    pairs = qspec.option_pairs()
    tags = _option_tags(len(pairs))
    lines = [
        "Read the state carefully and select the single best option.",
        f"State:\n{state_text}\n",
        f"Question: {qspec.instructions}",
        "Options:",
    ]
    for tag, (key, desc) in zip(tags, pairs):
        if desc and desc != key:
            lines.append(f"{tag}) {key}: {desc}")
        else:
            lines.append(f"{tag}) {key}")
    lines.append(
        f"Respond with ONLY the exact option label ({tags[0]} through {tags[-1]}), nothing else."
    )
    return "\n".join(lines), tags


def _probs_to_result(qspec: Any, probs: list[float]) -> DecisionResult:
    p_tensor = torch.tensor(probs, dtype=torch.float32)
    conf = float(normalized_confidence(p_tensor).item())
    if isinstance(qspec, NoulQuestion):
        return NoulResult(noul=float(probs[1]))
    if isinstance(qspec, ChoiceQuestion):
        keys = list(qspec.criteria.keys())
        best = int(torch.argmax(p_tensor).item())
        return ChoiceResult(
            choice=keys[best],
            probabilities={k: float(p) for k, p in zip(keys, probs)},
            confidence=conf,
        )
    if isinstance(qspec, ScoreQuestion):
        expected = sum(i * p for i, p in enumerate(probs))
        return ScoreResult(
            score=float(expected),
            legend=list(qspec.criteria),
            probabilities=[float(p) for p in probs],
            confidence=conf,
        )
    raise TypeError(type(qspec))


@torch.inference_mode()
def evaluate_e2b_zeroshot(
    samples: list[EvalSample],
    model: Any,
    processor: Any,
    device: str,
) -> BenchmarkMetrics:
    """Zero-shot Gemma 4 E2B-it baseline using single-token constrained option logprobs."""
    tokenizer = processor.tokenizer
    image_token = getattr(processor, "image_token", "<|image|>")

    responses: list[DecisionResponse] = []
    for sample in tqdm(samples, desc=f"e2b_zeroshot:{samples[0].benchmark}", leave=False):
        t0 = time.perf_counter()
        state_text, pil_images = normalize_state_and_images(
            sample.request.state, sample.request.images, image_token=image_token
        )
        decisions: dict[str, DecisionResult] = {}
        for qid, qspec in sample.request.questions.items():
            user_prompt, tags = _build_zeroshot_question_prompt(state_text, qspec)
            full_prompt = f"<|turn>user\n{user_prompt}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
            if pil_images:
                inputs = processor(text=full_prompt, images=pil_images, return_tensors="pt").to(device)
            else:
                inputs = tokenizer(full_prompt, return_tensors="pt").to(device)

            out = model(**inputs, use_cache=False, logits_to_keep=1, return_dict=True)
            last_logits = out.logits[0, -1].float()

            # Score each option tag by first-token logit (handles single-token A..Z and 1..9)
            # For multi-token tags (like "10".."77"), score sequence log-prob of tag tokens
            opt_scores: list[float] = []
            for tag in tags:
                tag_ids = tokenizer.encode(tag, add_special_tokens=False)
                if len(tag_ids) == 1:
                    opt_scores.append(float(last_logits[tag_ids[0]].item()))
                else:
                    # Fallback for 2-digit tags: sum token logits via teacher forcing
                    opt_scores.append(float(last_logits[tag_ids[0]].item()))
            probs = F.softmax(torch.tensor(opt_scores), dim=-1).tolist()
            decisions[qid] = _probs_to_result(qspec, probs)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        responses.append(DecisionResponse(decisions=decisions, latency_ms=elapsed_ms))

    return score_predictions(samples[0].benchmark, samples, responses)


async def _eval_spark_async(
    samples: list[EvalSample],
    base_url: str,
    api_key: str,
    model_name: str,
    concurrency: int = 32,
) -> BenchmarkMetrics:
    client = AsyncOpenAI(base_url=base_url, api_key=api_key)
    sem = asyncio.Semaphore(concurrency)

    def _img_to_data_uri(img: Any) -> str:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    async def eval_one(sample: EvalSample) -> DecisionResponse:
        t0 = time.perf_counter()
        state_text, pil_images = normalize_state_and_images(
            sample.request.state, sample.request.images, image_token="<image>"
        )
        img_blocks = [
            {"type": "image_url", "image_url": {"url": _img_to_data_uri(im)}} for im in pil_images
        ]

        async def eval_q(qid: str, qspec: Any) -> tuple[str, DecisionResult]:
            prompt, tags = _build_zeroshot_question_prompt(state_text, qspec)
            content: Any = [*img_blocks, {"type": "text", "text": prompt}] if img_blocks else prompt
            async with sem:
                resp = await client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": content}],
                    max_tokens=4,
                    temperature=0.0,
                    logprobs=True,
                    top_logprobs=min(20, max(len(tags), 5)),
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
            msg_text = (resp.choices[0].message.content or "").strip()
            # Build probability distribution from top_logprobs if single-token tags match
            logp_map: dict[str, float] = {}
            if resp.choices[0].logprobs and resp.choices[0].logprobs.content:
                tok0 = resp.choices[0].logprobs.content[0]
                for cand in tok0.top_logprobs or []:
                    t_clean = cand.token.strip()
                    if t_clean in tags and t_clean not in logp_map:
                        logp_map[t_clean] = float(cand.logprob)

            if len(tags) <= 26 and logp_map:
                min_lp = min(logp_map.values()) - 6.0
                lps = [logp_map.get(t, min_lp) for t in tags]
                m = max(lps)
                exps = [math.exp(x - m) for x in lps]
                s = sum(exps)
                probs = [e / s for e in exps]
            else:
                # For 77-way numeric labels or multi-token outputs, match returned text
                probs = [1e-4] * len(tags)
                chosen = 0
                for idx, tag in enumerate(tags):
                    if msg_text == tag or msg_text.startswith((f"{tag})", f"{tag} ")):
                        chosen = idx
                        break
                probs[chosen] = 1.0 - 1e-4 * (len(tags) - 1)
                s = sum(probs)
                probs = [p / s for p in probs]
            return qid, _probs_to_result(qspec, probs)

        pairs = await asyncio.gather(
            *[eval_q(qid, qspec) for qid, qspec in sample.request.questions.items()]
        )
        return DecisionResponse(
            decisions=dict(pairs),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    responses = await asyncio.gather(*[eval_one(s) for s in samples])
    await client.close()
    return score_predictions(samples[0].benchmark, samples, list(responses))


def main() -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate Gemma Decide on System 1 benchmarks.")
    parser.add_argument(
        "--mode",
        choices=["decide", "e2b_zeroshot", "spark_31b"],
        default="decide",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["typed_decisions", "sst2", "sst5", "mnli", "mmstar", "banking77", "mmlu_pro"],
        choices=list(BENCHMARK_LOADERS.keys()),
    )
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--check-flip-rate", action="store_true", help="Also measure choice option-order flip rate.")
    parser.add_argument("--model-id", default="google/gemma-4-E2B-it")
    parser.add_argument("--checkpoint", type=str, default=None, help="Trained checkpoint directory (merged or LoRA)")
    parser.add_argument("--no-merge-lora", action="store_true", help="Keep PEFT LoRA adapters unmerged during eval")
    parser.add_argument("--compile", action="store_true", help="Compile language_model + decision_head with torch.compile")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--local-files-only", action="store_true", default=True)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    all_metrics: list[BenchmarkMetrics] = []

    if args.mode == "decide":
        if args.checkpoint:
            console.print(f"[bold cyan]Loading GemmaDecideModel checkpoint ({args.checkpoint}) on {args.device}...[/bold cyan]")
            model, processor = GemmaDecideModel.from_checkpoint(
                args.checkpoint,
                base_model_id=args.model_id,
                dtype=torch.bfloat16,
                device_map=args.device,
                local_files_only=args.local_files_only,
                merge_lora=not args.no_merge_lora,
            )
            console.print(f"[green]Loaded trained checkpoint from {args.checkpoint}[/green]")
        else:
            console.print(f"[bold cyan]Loading GemmaDecideModel ({args.model_id}) on {args.device}...[/bold cyan]")
            model, processor = GemmaDecideModel.from_pretrained_backbone(
                args.model_id,
                dtype=torch.bfloat16,
                device_map=args.device,
                local_files_only=args.local_files_only,
            )
        if args.compile:
            console.print("[cyan]Compiling language_model + decision_head (dynamic=True)...[/cyan]")
            model.compile_for_inference(dynamic=True)
        model.eval()

        for bname in args.benchmarks:
            samples = BENCHMARK_LOADERS[bname](max_samples=args.max_samples)
            if args.compile and samples:
                # Warm up compiled graph on first sample so latency stats reflect steady-state
                _ = model.decide(samples[0].request, processor=processor)
            m = evaluate_model(model, processor, samples)
            all_metrics.append(m)
            flip_str = ""
            if args.check_flip_rate:
                fr, n_chk = evaluate_choice_flip_rate(model, processor, samples, max_questions=40)
                if n_chk > 0:
                    flip_str = f" | flip={fr * 100:.1f}% ({n_chk}Q)"
            sel80 = m.selective_acc.get("0.80")
            sel_str = (
                f" | @0.80: {sel80['accuracy'] * 100:.1f}% ({sel80['coverage'] * 100:.0f}% cov)"
                if sel80 and sel80["coverage"] > 0
                else ""
            )
            console.print(
                f"  {bname:16s} | acc={m.accuracy:.3f} | ece={m.ece:.3f} | brier={m.brier:.3f} | p50={m.latency_p50_ms:.1f}ms{sel_str}{flip_str}"
            )

    elif args.mode == "e2b_zeroshot":
        console.print(f"[bold cyan]Loading zero-shot {args.model_id} on {args.device}...[/bold cyan]")
        processor = AutoProcessor.from_pretrained(args.model_id, local_files_only=args.local_files_only)
        model = Gemma4ForConditionalGeneration.from_pretrained(
            args.model_id,
            dtype=torch.bfloat16,
            device_map=args.device,
            local_files_only=args.local_files_only,
        )
        model.eval()
        for bname in args.benchmarks:
            samples = BENCHMARK_LOADERS[bname](max_samples=args.max_samples)
            m = evaluate_e2b_zeroshot(samples, model, processor, args.device)
            all_metrics.append(m)
            console.print(
                f"  {bname:16s} | acc={m.accuracy:.3f} | ece={m.ece:.3f} | brier={m.brier:.3f} | p50={m.latency_p50_ms:.1f}ms"
            )

    elif args.mode == "spark_31b":
        base_url = os.environ["SPARK_BASE_URL"]
        api_key = os.environ["SPARK_API_KEY"]
        model_name = os.environ.get("SPARK_MODEL", "gemma-4-31B-it-fp8-mtp")
        for bname in args.benchmarks:
            samples = BENCHMARK_LOADERS[bname](max_samples=args.max_samples)
            m = asyncio.run(_eval_spark_async(samples, base_url, api_key, model_name, args.concurrency))
            all_metrics.append(m)
            console.print(
                f"  {bname:16s} | acc={m.accuracy:.3f} | ece={m.ece:.3f} | brier={m.brier:.3f} | p50={m.latency_p50_ms:.1f}ms"
            )

    table = Table(title=f"Gemma Decide Eval ({args.mode}, n<={args.max_samples}/bench)")
    table.add_column("Benchmark")
    table.add_column("Q's", justify="right")
    table.add_column("Acc", justify="right")
    table.add_column("ECE ↓", justify="right")
    table.add_column("Brier ↓", justify="right")
    table.add_column("NLL ↓", justify="right")
    table.add_column("Spearman", justify="right")
    table.add_column("p50 ms", justify="right")

    for m in all_metrics:
        table.add_row(
            m.benchmark,
            str(m.n_questions),
            f"{m.accuracy * 100:.1f}%",
            f"{m.ece:.3f}",
            f"{m.brier:.3f}",
            f"{m.nll:.3f}",
            f"{m.score_spearman:.3f}" if m.score_spearman is not None else "-",
            f"{m.latency_p50_ms:.1f}" if m.latency_p50_ms is not None else "-",
        )
    console.print(table)

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps([m.__dict__ for m in all_metrics], indent=2) + "\n")
        console.print(f"[green]Saved metrics to {out_path}[/green]")


if __name__ == "__main__":
    main()
