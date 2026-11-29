"""LoRA (Language + Vision) + DecisionHead training with proper scoring rules & calibration."""

from __future__ import annotations

import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from rich.console import Console
from tqdm import tqdm

from gemma_decide.calibration import proper_scoring_loss
from gemma_decide.data.dataset import DecisionExample
from gemma_decide.formatting import prepare_tree_inputs
from gemma_decide.model import DecisionHeadConfig, GemmaDecideModel
from gemma_decide.schema import ChoiceQuestion

console = Console()


@dataclass
class TrainConfig:
    model_id: str = "google/gemma-4-E2B-it"
    output_dir: str = "checkpoints/gemma_decide_v1"
    epochs: int = 2
    grad_accum: int = 16
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_lr: float = 1e-4
    head_lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    brier_weight: float = 0.5
    rps_weight: float = 0.5
    train_vision_proj: bool = True
    train_vision_lora: bool = True
    freeze_backbone: bool = False
    grad_checkpointing: bool = True
    shuffle_choice_options: bool = True
    cal_fraction: float = 0.06
    max_cal_bundles: int = 1000
    max_seq_tokens: int = 2048
    prefetch_workers: int = 4
    seed: int = 42
    device: str = "cuda:0"
    local_files_only: bool = False
    log_every: int = 25


def attach_lora_and_freeze(model: GemmaDecideModel, cfg: TrainConfig) -> None:
    """Freeze base backbone & PLE table; attach LoRA unless `freeze_backbone=True`."""
    for p in model.backbone.parameters():
        p.requires_grad = False

    if cfg.freeze_backbone:
        model.backbone.eval()
        for p in model.decision_head.parameters():
            p.requires_grad = True
        return

    # Target active Gemma 4 language layers (and optionally inner `.linear` inside vision ClippableLinear)
    lang_pattern = (
        r"language_model\.layers\.\d+\.(?:self_attn\.|mlp\.)?"
        r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"
        r"|per_layer_input_gate|per_layer_projection)$"
    )
    if cfg.train_vision_lora:
        vision_pattern = (
            r"vision_tower\.encoder\.layers\.\d+\.(?:self_attn\.|mlp\.)"
            r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.linear$"
        )
        target_regex = f"(?:{lang_pattern})|(?:{vision_pattern})"
    else:
        target_regex = lang_pattern

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        target_modules=target_regex,
    )
    model.backbone = get_peft_model(model.backbone, lora_cfg)

    # Unfreeze lightweight vision->text projector (~1.2M params) for multimodal alignment
    base_gemma = model.backbone.base_model.model
    if cfg.train_vision_proj and getattr(base_gemma, "embed_vision", None) is not None:
        for p in base_gemma.embed_vision.parameters():
            p.requires_grad = True

    if cfg.grad_checkpointing:
        base_gemma.enable_input_require_grads()
        base_gemma.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if cfg.train_vision_lora and getattr(base_gemma, "vision_tower", None) is not None:
            base_gemma.vision_tower.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    # DecisionHead is always fully trainable
    for p in model.decision_head.parameters():
        p.requires_grad = True


def _cosine_lr_scale(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def _prepare_example_with_optional_shuffle(
    ex: DecisionExample,
    processor: Any,
    sliding_window: int,
    seed: int,
    shuffle_choice: bool,
) -> tuple[DecisionExample, Any]:
    option_orders: dict[str, list[int]] = {}
    if shuffle_choice:
        local_rng = random.Random(seed)
        for qid, qspec in ex.request.questions.items():
            if isinstance(qspec, ChoiceQuestion):
                perm = list(range(len(qspec.criteria)))
                local_rng.shuffle(perm)
                option_orders[qid] = perm
    prep = prepare_tree_inputs(
        ex.request,
        processor=processor,
        sliding_window=sliding_window,
        mask_dtype=None,
        option_orders=option_orders or None,
    )
    return ex, prep


def save_checkpoint(model: GemmaDecideModel, cfg: TrainConfig, save_dir: Path) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(model.backbone, PeftModel):
        model.backbone.save_pretrained(save_dir / "lora_adapter")
        base_gemma = model.backbone.base_model.model
        if cfg.train_vision_proj and getattr(base_gemma, "embed_vision", None) is not None:
            torch.save(base_gemma.embed_vision.state_dict(), save_dir / "embed_vision.pt")
    model.save_decision_head(save_dir)
    (save_dir / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n")


@torch.inference_mode()
def evaluate_and_calibrate_split(
    model: GemmaDecideModel,
    processor: Any,
    cal_examples: list[DecisionExample],
    cfg: TrainConfig,
) -> tuple[float, float, dict[str, float]]:
    """Compute held-out proper-scoring loss & accuracy, and fit per-bucket temperatures."""
    model.eval()
    logits_by_bucket: dict[str, list[np.ndarray]] = {}
    targets_by_bucket: dict[str, list[np.ndarray]] = {}
    val_losses: list[float] = []
    correct = 0
    total = 0

    for ex in tqdm(cal_examples, desc="val_and_calibrate", leave=False):
        prep = prepare_tree_inputs(ex.request, processor=processor, sliding_window=model.sliding_window)
        if prep.total_len > max(cfg.max_seq_tokens, 3072):
            continue
        logits_list = model.forward_tree(prep.to(cfg.device), use_kv_shared_slicing=True)
        for qid, qspec, lg in zip(prep.question_ids, prep.question_specs, logits_list):
            t_probs = torch.tensor(ex.targets[qid].probs, dtype=torch.float32, device=cfg.device)
            val_losses.append(
                float(
                    proper_scoring_loss(
                        lg,
                        t_probs,
                        is_ordinal=(qspec.type == "score"),
                        brier_weight=cfg.brier_weight,
                        rps_weight=cfg.rps_weight,
                    ).item()
                )
            )
            pred_idx = int(torch.argmax(lg).item())
            if pred_idx == ex.targets[qid].label_idx:
                correct += 1
            total += 1
            bucket = qspec.temperature_bucket()
            logits_by_bucket.setdefault(bucket, []).append(lg.cpu().numpy())
            targets_by_bucket.setdefault(bucket, []).append(
                np.asarray(ex.targets[qid].probs, dtype=np.float64)
            )

    temps = model.temperature_scaler.fit(logits_by_bucket, targets_by_bucket, min_samples=25)
    mean_loss = float(np.mean(val_losses)) if val_losses else 0.0
    acc = float(correct / total) if total else 0.0
    model.train()
    return mean_loss, acc, temps


def _iter_prefetched(
    examples: list[DecisionExample],
    processor: Any,
    sliding_window: int,
    epoch_seed: int,
    shuffle_choice: bool,
    workers: int,
):
    """Background-prefetch tokenization & image preprocessing so GPU never stalls."""
    if workers <= 1:
        for idx, ex in enumerate(examples):
            yield _prepare_example_with_optional_shuffle(
                ex, processor, sliding_window, epoch_seed + idx, shuffle_choice
            )
        return

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = []
        prefetch_depth = workers * 4
        it = enumerate(examples)
        for _ in range(prefetch_depth):
            try:
                idx, ex = next(it)
                pending.append(
                    pool.submit(
                        _prepare_example_with_optional_shuffle,
                        ex,
                        processor,
                        sliding_window,
                        epoch_seed + idx,
                        shuffle_choice,
                    )
                )
            except StopIteration:
                break

        while pending:
            fut = pending.pop(0)
            yield fut.result()
            try:
                idx, ex = next(it)
                pending.append(
                    pool.submit(
                        _prepare_example_with_optional_shuffle,
                        ex,
                        processor,
                        sliding_window,
                        epoch_seed + idx,
                        shuffle_choice,
                    )
                )
            except StopIteration:
                pass


def train_gemma_decide(
    examples: list[DecisionExample],
    cfg: TrainConfig,
    head_config: DecisionHeadConfig | None = None,
) -> dict[str, Any]:
    """Train GemmaDecideModel with proper scoring rules, epoch checkpoints, and calibration."""
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)

    shuffled = list(examples)
    rng.shuffle(shuffled)
    if len(shuffled) >= 100:
        n_cal = min(cfg.max_cal_bundles, max(50, int(len(shuffled) * cfg.cal_fraction)))
    else:
        n_cal = 0
    cal_examples = shuffled[:n_cal]
    train_examples = shuffled[n_cal:]
    console.print(
        f"[bold cyan]Dataset split:[/bold cyan] train={len(train_examples)} bundles, "
        f"val/calibration={len(cal_examples)} bundles"
    )

    model, processor = GemmaDecideModel.from_pretrained_backbone(
        cfg.model_id,
        dtype=torch.bfloat16,
        device_map=cfg.device,
        head_config=head_config,
        local_files_only=cfg.local_files_only,
    )
    attach_lora_and_freeze(model, cfg)

    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = [p for p in model.decision_head.parameters() if p.requires_grad]
    n_bb = sum(p.numel() for p in backbone_params)
    n_hd = sum(p.numel() for p in head_params)
    console.print(
        f"[cyan]Trainable params:[/cyan] backbone/LoRA+vis={n_bb/1e6:.2f}M, "
        f"decision_head={n_hd/1e6:.2f}M (total={(n_bb+n_hd)/1e6:.2f}M) | "
        f"freeze_backbone={cfg.freeze_backbone} | grad_ckpt={cfg.grad_checkpointing} | "
        f"vision_lora={cfg.train_vision_lora}"
    )

    param_groups: list[dict[str, Any]] = []
    if backbone_params:
        param_groups.append(
            {"params": backbone_params, "lr": cfg.lora_lr, "base_lr": cfg.lora_lr, "weight_decay": cfg.weight_decay}
        )
    param_groups.append(
        {"params": head_params, "lr": cfg.head_lr, "base_lr": cfg.head_lr, "weight_decay": cfg.weight_decay}
    )
    optimizer = torch.optim.AdamW(param_groups)
    all_trainable_params = backbone_params + head_params

    steps_per_epoch = max(1, math.ceil(len(train_examples) / cfg.grad_accum))
    total_opt_steps = steps_per_epoch * cfg.epochs
    warmup_steps = max(1, int(total_opt_steps * cfg.warmup_ratio))

    global_opt_step = 0
    micro_step = 0
    skipped = 0
    running_loss = 0.0
    running_q = 0
    t_start = time.perf_counter()
    out_dir = Path(cfg.output_dir)
    epoch_history: list[dict[str, Any]] = []

    model.train()
    if cfg.freeze_backbone:
        model.backbone.eval()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(cfg.epochs):
        rng.shuffle(train_examples)
        pbar = tqdm(
            _iter_prefetched(
                train_examples,
                processor=processor,
                sliding_window=model.sliding_window,
                epoch_seed=cfg.seed + (epoch + 1) * 100_000,
                shuffle_choice=cfg.shuffle_choice_options,
                workers=cfg.prefetch_workers,
            ),
            total=len(train_examples),
            desc=f"epoch {epoch + 1}/{cfg.epochs}",
        )
        for ex, prep in pbar:
            if prep.total_len > cfg.max_seq_tokens:
                skipped += 1
                continue

            prep = prep.to(cfg.device)
            if cfg.freeze_backbone:
                # Zero backbone autograd graph + KV-shared slicing enabled -> inference-speed forward!
                with torch.no_grad():
                    branches = model.extract_question_hidden_states(
                        prep, use_kv_shared_slicing=True
                    )
                logits_list = model.decision_head(branches, prep.option_mask_positions)
            else:
                # Disable KV-shared slicing during backward pass for full gradient compatibility
                logits_list = model.forward_tree(prep, use_kv_shared_slicing=False)

            losses: list[torch.Tensor] = []
            for qid, qspec, lg in zip(prep.question_ids, prep.question_specs, logits_list):
                t_probs = torch.tensor(ex.targets[qid].probs, dtype=torch.float32, device=cfg.device)
                losses.append(
                    proper_scoring_loss(
                        lg,
                        t_probs,
                        is_ordinal=(qspec.type == "score"),
                        brier_weight=cfg.brier_weight,
                        rps_weight=cfg.rps_weight,
                    )
                )

            bundle_loss = torch.stack(losses).mean()
            (bundle_loss / cfg.grad_accum).backward()

            running_loss += float(bundle_loss.item())
            running_q += len(losses)
            micro_step += 1

            if micro_step % cfg.grad_accum == 0:
                scale = _cosine_lr_scale(global_opt_step, warmup_steps, total_opt_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = pg["base_lr"] * scale

                torch.nn.utils.clip_grad_norm_(all_trainable_params, cfg.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

                if global_opt_step % cfg.log_every == 0 or global_opt_step == 1:
                    denom = cfg.grad_accum * (cfg.log_every if global_opt_step > 1 else 1)
                    avg_loss = running_loss / max(1, denom)
                    pbar.set_postfix(
                        step=global_opt_step,
                        loss=f"{avg_loss:.4f}",
                        lr=f"{optimizer.param_groups[-1]['lr']:.2e}",
                    )
                    if global_opt_step > 1:
                        running_loss = 0.0

        # Flush tail gradients at end of epoch
        if micro_step % cfg.grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(all_trainable_params, cfg.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_opt_step += 1

        # End-of-epoch validation + calibration + checkpoint save
        val_loss, val_acc, temps = (0.0, 0.0, {})
        if cal_examples:
            val_loss, val_acc, temps = evaluate_and_calibrate_split(model, processor, cal_examples, cfg)
            if cfg.freeze_backbone:
                model.backbone.eval()
            console.print(
                f"[bold green]Epoch {epoch + 1} val:[/bold green] "
                f"loss={val_loss:.4f} | acc={val_acc * 100:.2f}% | temps={json.dumps({k: round(v, 3) for k, v in temps.items()})}"
            )
        epoch_dir = out_dir / f"epoch_{epoch + 1}"
        save_checkpoint(model, cfg, epoch_dir)
        epoch_history.append(
            {
                "epoch": epoch + 1,
                "opt_step": global_opt_step,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "temperatures": temps,
                "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
            }
        )

    # Save final weights at top-level `out_dir` as well for convenience
    save_checkpoint(model, cfg, out_dir)
    elapsed_min = (time.perf_counter() - t_start) / 60.0
    summary = {
        "output_dir": str(out_dir),
        "train_bundles": len(train_examples),
        "cal_bundles": len(cal_examples),
        "skipped_long": skipped,
        "opt_steps": global_opt_step,
        "total_questions_seen": running_q,
        "elapsed_min": round(elapsed_min, 2),
        "epochs": epoch_history,
        "temperatures": epoch_history[-1]["temperatures"] if epoch_history else {},
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    console.print(f"[bold green]Saved Gemma Decide checkpoint to {out_dir} ({elapsed_min:.2f} min)[/bold green]")
    return summary
