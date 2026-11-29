"""Gemma Decide: Tree-masked Gemma 4 E2B backbone + 2-layer bidirectional Decision Head."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoProcessor, Gemma4Model

from gemma_decide.calibration import BucketTemperatureScaler, normalized_confidence
from gemma_decide.formatting import PreparedTreeInputs, prepare_tree_inputs
from gemma_decide.schema import (
    ChoiceQuestion,
    ChoiceResult,
    DecisionRequest,
    DecisionResponse,
    DecisionResult,
    NoulQuestion,
    NoulResult,
    ScoreQuestion,
    ScoreResult,
)


@dataclass
class DecisionHeadConfig:
    hidden_size: int = 1536
    num_layers: int = 2
    num_heads: int = 8
    ffn_dim: int = 2048
    dropout: float = 0.05
    rms_norm_eps: float = 1e-6


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class BidirectionalDecisionLayer(nn.Module):
    """Pre-norm bidirectional transformer block for cross-option interaction."""

    def __init__(self, cfg: DecisionHeadConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        if self.head_dim * self.num_heads != cfg.hidden_size:
            raise ValueError(f"hidden_size {cfg.hidden_size} not divisible by num_heads {cfg.num_heads}")

        self.attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.qkv_proj = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size, bias=False)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.dropout = cfg.dropout

        self.ffn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.ffn_dim, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.ffn_dim, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_dim, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.BoolTensor) -> torch.Tensor:
        """
        Args:
            x: [N_q, L, D]
            key_padding_mask: [N_q, L] where True = valid token, False = pad
        """
        b, seq_len, d = x.shape
        h = self.attn_norm(x)
        qkv = self.qkv_proj(h).view(b, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Broadcast [B, 1, 1, L] valid mask for bidirectional attention
        attn_mask = key_padding_mask[:, None, None, :]
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, seq_len, d)
        x = x + F.dropout(self.o_proj(attn_out), p=self.dropout, training=self.training)

        h2 = self.ffn_norm(x)
        ffn_out = self.down_proj(F.gelu(self.gate_proj(h2), approximate="tanh") * self.up_proj(h2))
        x = x + F.dropout(ffn_out, p=self.dropout, training=self.training)
        return x


class DecisionHead(nn.Module):
    """2-layer bidirectional transformer + option-marker MLP scorer (Laya-style)."""

    def __init__(self, cfg: DecisionHeadConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList([BidirectionalDecisionLayer(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        mid = cfg.hidden_size // 2
        self.scorer = nn.Sequential(
            nn.Linear(cfg.hidden_size, mid),
            nn.GELU(approximate="tanh"),
            nn.Dropout(cfg.dropout),
            nn.Linear(mid, 1),
        )

    def forward(
        self,
        branch_hidden_list: list[torch.Tensor],
        option_mask_positions: list[list[int]],
    ) -> list[torch.Tensor]:
        """Score all question branches in one batched bidirectional pass.

        Args:
            branch_hidden_list: list of K tensors, each [L_i, D]
            option_mask_positions: list of K lists of relative token indices for each option's `<mask>`

        Returns:
            List of K logit tensors, each of shape [num_options_i] in float32.
        """
        num_q = len(branch_hidden_list)
        if num_q == 0:
            return []

        device = branch_hidden_list[0].device
        dtype = branch_hidden_list[0].dtype
        d = branch_hidden_list[0].shape[-1]
        max_len = max(h.shape[0] for h in branch_hidden_list)

        padded = torch.zeros((num_q, max_len, d), dtype=dtype, device=device)
        valid_mask = torch.zeros((num_q, max_len), dtype=torch.bool, device=device)
        for i, h in enumerate(branch_hidden_list):
            length = h.shape[0]
            padded[i, :length] = h
            valid_mask[i, :length] = True

        x = padded
        for layer in self.layers:
            x = layer(x, valid_mask)
        x = self.final_norm(x)

        logits_per_q: list[torch.Tensor] = []
        for i, opt_positions in enumerate(option_mask_positions):
            idx = torch.tensor(opt_positions, dtype=torch.long, device=device)
            opt_vecs = x[i, idx, :]  # [num_opts, D]
            opt_logits = self.scorer(opt_vecs).squeeze(-1).float()  # [num_opts]
            logits_per_q.append(opt_logits)

        return logits_per_q


class GemmaDecideModel(nn.Module):
    """Multimodal System 1 decision model wrapping Gemma 4 E2B + DecisionHead."""

    def __init__(
        self,
        backbone: Gemma4Model,
        head_config: DecisionHeadConfig | None = None,
        temperature_scaler: BucketTemperatureScaler | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        text_cfg = backbone.config.get_text_config()
        self.sliding_window = int(text_cfg.sliding_window)

        if head_config is None:
            hidden_size = int(text_cfg.hidden_size)
            # Keep E2B (1536 -> 2048) exact while scaling FFN proportionally for 4B/26B/31B backbones.
            ffn_dim = max(2048, ((int(hidden_size * 4 // 3) + 255) // 256) * 256)
            num_heads = 8 if hidden_size % 8 == 0 else (16 if hidden_size % 16 == 0 else 4)
            head_config = DecisionHeadConfig(
                hidden_size=hidden_size, num_heads=num_heads, ffn_dim=ffn_dim
            )
        self.decision_head = DecisionHead(head_config)
        self.decision_head.to(device=next(backbone.parameters()).device, dtype=next(backbone.parameters()).dtype)
        self.temperature_scaler = temperature_scaler or BucketTemperatureScaler()

    @classmethod
    def from_pretrained_backbone(
        cls,
        model_id: str = "google/gemma-4-E2B-it",
        *,
        dtype: torch.dtype = torch.bfloat16,
        device_map: str | dict[str, Any] | None = None,
        attn_implementation: str | dict[str, str] | None = None,
        head_config: DecisionHeadConfig | None = None,
        local_files_only: bool = False,
    ) -> tuple[GemmaDecideModel, Any]:
        """Load Gemma 4 E2B backbone (without lm_head) + processor and attach DecisionHead."""
        processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
        load_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "device_map": device_map,
            "local_files_only": local_files_only,
        }
        if attn_implementation is not None:
            load_kwargs["attn_implementation"] = attn_implementation
        backbone = Gemma4Model.from_pretrained(model_id, **load_kwargs)
        model = cls(backbone=backbone, head_config=head_config)
        return model, processor

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        *,
        base_model_id: str = "google/gemma-4-E2B-it",
        dtype: torch.dtype = torch.bfloat16,
        device_map: str | dict[str, Any] | None = "cuda:0",
        attn_implementation: str | dict[str, str] | None = None,
        local_files_only: bool = False,
        merge_lora: bool = True,
    ) -> tuple[GemmaDecideModel, Any]:
        """Load either a standalone merged Gemma Decide checkpoint or a LoRA checkpoint.

        Accepts a local directory path OR a HuggingFace Hub repo ID (downloaded automatically
        via `huggingface_hub.snapshot_download` when not found on local disk).

        - Merged checkpoints contain a `backbone/` directory (no PEFT dependency required).
        - LoRA checkpoints contain `lora_adapter/` (+ optional `embed_vision.pt`); when
          `merge_lora=True` (default), adapters are folded into base weights immediately
          via `merge_and_unload()` for ~40% faster inference.
        """
        ckpt = Path(checkpoint_dir)
        if not ckpt.exists():
            from huggingface_hub import snapshot_download

            ckpt = Path(
                snapshot_download(
                    repo_id=str(checkpoint_dir),
                    local_files_only=local_files_only,
                )
            )
        merged_backbone_dir = ckpt / "backbone"

        if merged_backbone_dir.exists():
            model, processor = cls.from_pretrained_backbone(
                str(merged_backbone_dir),
                dtype=dtype,
                device_map=device_map,
                attn_implementation=attn_implementation,
                local_files_only=True,
            )
            model.load_decision_head(ckpt)
            model.eval()
            return model, processor

        model, processor = cls.from_pretrained_backbone(
            base_model_id,
            dtype=dtype,
            device_map=device_map,
            attn_implementation=attn_implementation,
            local_files_only=local_files_only,
        )
        lora_dir = ckpt / "lora_adapter"
        if lora_dir.exists():
            from peft import PeftModel

            model.backbone = PeftModel.from_pretrained(model.backbone, lora_dir)
            vis_proj_path = ckpt / "embed_vision.pt"
            base_mod = model.backbone.base_model.model
            if vis_proj_path.exists() and getattr(base_mod, "embed_vision", None) is not None:
                device = next(model.backbone.parameters()).device
                base_mod.embed_vision.load_state_dict(
                    torch.load(vis_proj_path, map_location=device, weights_only=True)
                )
            if merge_lora:
                model.backbone = model.backbone.merge_and_unload()

        model.load_decision_head(ckpt)
        model.eval()
        return model, processor

    def merge_lora_weights(self) -> None:
        """Fold PEFT LoRA adapters into base backbone weights in-place (if present)."""
        if hasattr(self.backbone, "merge_and_unload"):
            self.backbone = self.backbone.merge_and_unload()

    def compile_for_inference(
        self,
        *,
        mode: str = "default",
        dynamic: bool = True,
        compile_vision_encoder: bool = True,
    ) -> None:
        """Compile `language_model`, `decision_head`, and `vision_tower.encoder` with `torch.compile`.

        Compiles `vision_tower.encoder` (27 ViT layers) while keeping `patch_embedder` eager
        so variable-aspect-ratio NaViT padding sentinels never trip Inductor `one_hot` asserts.
        Cuts RTX 4090 latency to ~30-39ms (text, 1-5 Qs) and ~65ms (multimodal images) with
        zero recompiles across varying sequence lengths and aspect ratios.
        """
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.merge_lora_weights()
        self.eval()
        self.backbone.language_model = torch.compile(
            self.backbone.language_model, mode=mode, dynamic=dynamic
        )
        # Compile the fixed-structure transformer layers and scorer rather than the outer
        # Python list loop over variable option counts, avoiding Dynamo recompile limits.
        for i, layer in enumerate(self.decision_head.layers):
            self.decision_head.layers[i] = torch.compile(layer, mode=mode, dynamic=dynamic)
        self.decision_head.scorer = torch.compile(self.decision_head.scorer, mode=mode, dynamic=dynamic)
        if (
            compile_vision_encoder
            and getattr(self.backbone, "vision_tower", None) is not None
            and getattr(self.backbone.vision_tower, "encoder", None) is not None
        ):
            self.backbone.vision_tower.encoder = torch.compile(
                self.backbone.vision_tower.encoder, mode=mode, dynamic=dynamic
            )

    def save_merged(self, save_dir: str | Path, processor: Any | None = None) -> Path:
        """Merge any LoRA adapters and save a standalone, zero-PEFT inference checkpoint."""
        self.merge_lora_weights()
        out = Path(save_dir)
        backbone_dir = out / "backbone"
        backbone_dir.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(backbone_dir, safe_serialization=True)
        if processor is not None:
            processor.save_pretrained(backbone_dir)
        self.save_decision_head(out)
        manifest = {
            "format": "gemma_decide_merged_v1",
            "sliding_window": self.sliding_window,
            "decision_head": asdict(self.decision_head.cfg),
            "temperatures": dict(self.temperature_scaler.temperatures),
        }
        (out / "gemma_decide_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return out

    def extract_question_hidden_states(
        self,
        prepared: PreparedTreeInputs,
        *,
        use_kv_shared_slicing: bool = True,
    ) -> list[torch.Tensor]:
        """Run one tree-masked Gemma 4 E2B forward pass and slice out each question branch.

        When `use_kv_shared_slicing=True`, passes `logits_to_keep=num_question_tokens` so
        Gemma 4 E2B's 20 KV-shared layers (layers 15..34) skip computing state tokens
        while keeping the result 100% mathematically identical.
        """
        num_q_tokens = prepared.num_question_tokens
        logits_to_keep = num_q_tokens if (use_kv_shared_slicing and num_q_tokens > 0) else 0

        outputs = self.backbone(
            input_ids=prepared.input_ids,
            pixel_values=prepared.pixel_values,
            image_position_ids=prepared.image_position_ids,
            attention_mask=prepared.attention_mask,
            position_ids=prepared.position_ids,
            use_cache=False,
            logits_to_keep=logits_to_keep,
            return_dict=True,
        )
        hidden = outputs.last_hidden_state[0]  # [seq_out, D]

        # If Gemma 4 sliced the output to the last `num_q_tokens` before KV-shared layers,
        # spans shift left by `state_len`.
        offset = prepared.state_len if hidden.shape[0] == num_q_tokens else 0
        branches: list[torch.Tensor] = []
        for start, end in prepared.question_spans:
            branches.append(hidden[start - offset : end - offset])
        return branches

    def forward_tree(
        self,
        prepared: PreparedTreeInputs,
        *,
        use_kv_shared_slicing: bool = True,
    ) -> list[torch.Tensor]:
        """Return raw unscaled option logits [num_options_i] for every question in the request."""
        branches = self.extract_question_hidden_states(
            prepared, use_kv_shared_slicing=use_kv_shared_slicing
        )
        return self.decision_head(branches, prepared.option_mask_positions)

    @torch.inference_mode()
    def decide(
        self,
        request: DecisionRequest,
        processor: Any,
        *,
        apply_temperature: bool = True,
        use_kv_shared_slicing: bool = True,
    ) -> DecisionResponse:
        """Run single-pass inference and return Jev/Laya-compatible calibrated decisions."""
        t0 = time.perf_counter()
        device = next(self.backbone.parameters()).device
        attn_impl = getattr(self.backbone.language_model.config, "_attn_implementation", "sdpa")
        mask_dtype = next(self.backbone.parameters()).dtype if attn_impl == "eager" else None

        prepared = prepare_tree_inputs(
            request,
            processor=processor,
            sliding_window=self.sliding_window,
            mask_dtype=mask_dtype,
        ).to(device)

        raw_logits_list = self.forward_tree(prepared, use_kv_shared_slicing=use_kv_shared_slicing)

        decisions: dict[str, DecisionResult] = {}
        for qid, qspec, logits in zip(prepared.question_ids, prepared.question_specs, raw_logits_list):
            if apply_temperature:
                logits = self.temperature_scaler.scale_logits(logits, qspec.temperature_bucket())
            probs = F.softmax(logits, dim=-1)
            probs_list = [float(p) for p in probs.tolist()]
            conf = float(normalized_confidence(probs).item())

            if isinstance(qspec, NoulQuestion):
                decisions[qid] = NoulResult(noul=probs_list[1])
            elif isinstance(qspec, ChoiceQuestion):
                keys = list(qspec.criteria.keys())
                best_idx = int(torch.argmax(probs).item())
                decisions[qid] = ChoiceResult(
                    choice=keys[best_idx],
                    probabilities={k: p for k, p in zip(keys, probs_list)},
                    confidence=conf,
                )
            elif isinstance(qspec, ScoreQuestion):
                expected = sum(idx * p for idx, p in enumerate(probs_list))
                decisions[qid] = ScoreResult(
                    score=float(expected),
                    legend=list(qspec.criteria),
                    probabilities=probs_list,
                    confidence=conf,
                )
            else:
                raise TypeError(f"Unsupported question spec: {type(qspec)}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DecisionResponse(decisions=decisions, latency_ms=elapsed_ms)

    def save_decision_head(self, save_dir: str | Path) -> None:
        """Save decision head weights, config, and per-bucket temperature calibration."""
        path = Path(save_dir)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.decision_head.state_dict(), path / "decision_head.pt")
        (path / "decision_head_config.json").write_text(
            json.dumps(asdict(self.decision_head.cfg), indent=2) + "\n"
        )
        self.temperature_scaler.save(path / "temperature_calibration.json")

    def load_decision_head(self, save_dir: str | Path) -> None:
        path = Path(save_dir)
        cfg = DecisionHeadConfig(**json.loads((path / "decision_head_config.json").read_text()))
        device = next(self.backbone.parameters()).device
        dtype = next(self.backbone.parameters()).dtype
        self.decision_head = DecisionHead(cfg).to(device=device, dtype=dtype)
        state = torch.load(path / "decision_head.pt", map_location=device, weights_only=True)
        self.decision_head.load_state_dict(state)
        cal_path = path / "temperature_calibration.json"
        if cal_path.exists():
            self.temperature_scaler = BucketTemperatureScaler.load(cal_path)
