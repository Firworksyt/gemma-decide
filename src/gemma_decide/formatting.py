"""Multimodal state formatting, question branch packing, and logical tree attention masks."""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from gemma_decide.schema import (
    ChoiceQuestion,
    DecisionRequest,
    NoulQuestion,
    QuestionSpec,
    ScoreQuestion,
)


@dataclass
class PreparedTreeInputs:
    """Single-pass tree-masked inputs ready for Gemma4Model."""

    input_ids: torch.LongTensor  # [1, total_len]
    position_ids: torch.LongTensor  # [1, total_len]
    attention_mask: dict[str, torch.Tensor]  # {"full_attention": [1,1,T,T], "sliding_attention": [1,1,T,T]}
    state_len: int
    question_ids: list[str]
    question_specs: list[QuestionSpec]
    question_spans: list[tuple[int, int]]  # (start, end) indices in total_len
    option_mask_positions: list[list[int]]  # per-question token indices relative to each branch start
    pixel_values: torch.Tensor | None = None
    image_position_ids: torch.LongTensor | None = None

    @property
    def total_len(self) -> int:
        return int(self.input_ids.shape[1])

    @property
    def num_question_tokens(self) -> int:
        return self.total_len - self.state_len

    def to(self, device: torch.device | str) -> PreparedTreeInputs:
        return PreparedTreeInputs(
            input_ids=self.input_ids.to(device),
            position_ids=self.position_ids.to(device),
            attention_mask={k: v.to(device) for k, v in self.attention_mask.items()},
            state_len=self.state_len,
            question_ids=self.question_ids,
            question_specs=self.question_specs,
            question_spans=self.question_spans,
            option_mask_positions=self.option_mask_positions,
            pixel_values=self.pixel_values.to(device) if self.pixel_values is not None else None,
            image_position_ids=(
                self.image_position_ids.to(device) if self.image_position_ids is not None else None
            ),
        )


MAX_INLINE_IMAGE_BYTES = 25 * 1024 * 1024  # 25 MB safety limit for base64 data URIs


def _load_image(img: Any, *, allow_local_paths: bool = True) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, str) and img.startswith("data:image/"):
        header, sep, b64_data = img.partition(",")
        if not sep or ";base64" not in header.lower():
            raise ValueError("Image data URI must be base64-encoded (data:image/...;base64,...).")
        if len(b64_data) > (MAX_INLINE_IMAGE_BYTES * 4) // 3 + 16:
            raise ValueError("Inline base64 image exceeds 25 MB limit.")
        raw = base64.b64decode(b64_data, validate=True)
        if len(raw) > MAX_INLINE_IMAGE_BYTES:
            raise ValueError("Decoded image exceeds 25 MB limit.")
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if isinstance(img, (str, Path)):
        if not allow_local_paths:
            raise ValueError(
                "Local filesystem image paths are disabled on HTTP endpoints; "
                "pass a base64 data URI (data:image/png;base64,...)."
            )
        return Image.open(img).convert("RGB")
    raise TypeError(f"Unsupported image input type: {type(img).__name__}")


def normalize_state_and_images(
    state: Any,
    images: list[Any] | None,
    image_token: str,
    *,
    allow_local_paths: bool = True,
) -> tuple[str, list[Image.Image]]:
    """Normalize text/JSON/content-block state and optional images into (text, PIL images)."""
    collected_images: list[Image.Image] = []

    if isinstance(state, list) and state and all(isinstance(x, dict) and "type" in x for x in state):
        parts: list[str] = []
        for block in state:
            btype = block["type"]
            if btype == "text":
                parts.append(str(block.get("text", "")))
            elif btype in ("image", "image_url"):
                img_obj = block.get("image", block.get("url"))
                if img_obj is None and isinstance(block.get("image_url"), dict):
                    img_obj = block["image_url"].get("url")
                collected_images.append(_load_image(img_obj, allow_local_paths=allow_local_paths))
                parts.append(image_token)
            else:
                parts.append(json.dumps(block, ensure_ascii=False))
        state_text = "\n".join(parts)
    elif isinstance(state, str):
        state_text = state
    else:
        state_text = json.dumps(state, indent=2, ensure_ascii=False)

    if images:
        for img in images:
            collected_images.append(_load_image(img, allow_local_paths=allow_local_paths))

    # Ensure the number of image_token placeholders matches the number of attached images
    n_placeholders = state_text.count(image_token)
    if len(collected_images) > n_placeholders:
        missing = len(collected_images) - n_placeholders
        prefix = "\n".join([image_token] * missing)
        state_text = f"{prefix}\n{state_text}" if state_text else prefix
    elif len(collected_images) < n_placeholders:
        raise ValueError(
            f"State contains {n_placeholders} {image_token} placeholders but only "
            f"{len(collected_images)} images were provided."
        )

    return state_text, collected_images


def _sanitize_text(text: str, mask_token: str) -> str:
    """Prevent user text from accidentally colliding with the option marker token."""
    return text.replace(mask_token, "[mask]") if mask_token in text else text


def encode_question_branch(
    question: QuestionSpec,
    tokenizer: Any,
    mask_token_id: int,
    mask_token: str,
    option_order: list[int] | None = None,
) -> tuple[list[int], list[int]]:
    """Tokenize a single question branch and return (token_ids, option_mask_positions).

    Places `<mask>` at the END of each option line so the 35-layer causal Gemma 4 backbone
    encodes (state + instructions + option description) into each marker before the 2-layer
    bidirectional Decision Head compares all options together.

    If `option_order` is provided (permutation of range(num_options) for training-time
    order augmentation on `choice`), options are emitted in that order and the returned
    `option_mask_positions` are mapped BACK to canonical option index order!
    """
    instr = _sanitize_text(question.instructions.strip(), mask_token)
    if isinstance(question, NoulQuestion):
        header = f"\n[Decision: noul]\nStatement: {instr}\nOptions:\n"
    elif isinstance(question, ChoiceQuestion):
        header = f"\n[Decision: choice]\nQuestion: {instr}\nOptions:\n"
    elif isinstance(question, ScoreQuestion):
        header = f"\n[Decision: score]\nRubric: {instr}\nLevels (lowest to highest):\n"
    else:
        raise TypeError(f"Unsupported question type: {type(question)}")

    pairs = question.option_pairs()
    num_opts = len(pairs)
    if option_order is None:
        order = list(range(num_opts))
    else:
        if sorted(option_order) != list(range(num_opts)):
            raise ValueError(f"Invalid option_order permutation: {option_order}")
        order = list(option_order)

    line_prefixes: list[str] = []
    for canonical_idx in order:
        key, desc = pairs[canonical_idx]
        key_s = _sanitize_text(str(key).strip(), mask_token)
        desc_s = _sanitize_text(str(desc).strip(), mask_token)
        if not desc_s or desc_s == key_s:
            line_prefixes.append(f"- {key_s} ")
        else:
            line_prefixes.append(f"- {key_s}: {desc_s} ")

    # Batch-tokenize header, option prefixes, and newline in a single fast tokenizer call
    # (saves ~8-10ms on high-cardinality 77+ option choice menus).
    batch_texts = [header, "\n", *line_prefixes]
    if callable(tokenizer):
        batch_ids: list[list[int]] = tokenizer(batch_texts, add_special_tokens=False)["input_ids"]
    else:
        batch_ids = [tokenizer.encode(t, add_special_tokens=False) for t in batch_texts]

    token_ids: list[int] = list(batch_ids[0])
    newline_ids: list[int] = batch_ids[1]
    # Track exact position of each canonical option's <mask> token
    mask_pos_by_canonical: list[int] = [-1] * num_opts

    for canonical_idx, prefix_ids in zip(order, batch_ids[2:]):
        token_ids.extend(prefix_ids)
        mask_pos_by_canonical[canonical_idx] = len(token_ids)
        token_ids.append(mask_token_id)
        token_ids.extend(newline_ids)

    return token_ids, mask_pos_by_canonical


def build_tree_attention_masks(
    state_len: int,
    branch_lengths: list[int],
    sliding_window: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> tuple[torch.LongTensor, dict[str, torch.Tensor]]:
    """Build logical tree position_ids and 4D masks for Gemma 4's full & sliding layers.

    - State tokens occupy positions 0 .. state_len - 1 (branch_id = -1)
    - Each question branch i occupies logical positions state_len .. state_len + L_i - 1
      and attends ONLY to state + its own causal prefix (zero cross-question attention).
    - Local sliding-window mask uses logical tree distance (pos_q - pos_k < sliding_window),
      making every question branch mathematically identical to a standalone sequential forward pass.

    If `dtype` is None, returns boolean masks (True = attend, ideal for SDPA).
    If `dtype` is a floating dtype (e.g. bfloat16/float32), returns additive masks (0.0 / min_dtype),
    compatible with both SDPA and eager attention.
    """
    total_len = state_len + sum(branch_lengths)
    pos_parts = [torch.arange(state_len, dtype=torch.long, device=device)]
    branch_parts = [torch.full((state_len,), -1, dtype=torch.long, device=device)]

    for b_idx, b_len in enumerate(branch_lengths):
        pos_parts.append(torch.arange(state_len, state_len + b_len, dtype=torch.long, device=device))
        branch_parts.append(torch.full((b_len,), b_idx, dtype=torch.long, device=device))

    pos_1d = torch.cat(pos_parts, dim=0)  # [T]
    branch_1d = torch.cat(branch_parts, dim=0)  # [T]

    in_state_k = (branch_1d == -1).unsqueeze(0)  # [1, T]
    same_branch = branch_1d.unsqueeze(1) == branch_1d.unsqueeze(0)  # [T, T]
    dist = pos_1d.unsqueeze(1) - pos_1d.unsqueeze(0)  # [T, T] = pos_q - pos_k
    causal_pos = dist >= 0

    full_bool = (in_state_k | same_branch) & causal_pos
    sliding_bool = full_bool & (dist < sliding_window)

    if dtype is None:
        full_mask = full_bool.view(1, 1, total_len, total_len)
        sliding_mask = sliding_bool.view(1, 1, total_len, total_len)
    else:
        min_val = torch.finfo(dtype).min
        zero = torch.tensor(0.0, dtype=dtype, device=device)
        neg_inf = torch.tensor(min_val, dtype=dtype, device=device)
        full_mask = torch.where(full_bool, zero, neg_inf).view(1, 1, total_len, total_len)
        sliding_mask = torch.where(sliding_bool, zero, neg_inf).view(1, 1, total_len, total_len)

    return pos_1d.unsqueeze(0), {
        "full_attention": full_mask,
        "sliding_attention": sliding_mask,
    }


def prepare_tree_inputs(
    request: DecisionRequest,
    processor: Any,
    sliding_window: int = 512,
    mask_dtype: torch.dtype | None = None,
    option_orders: dict[str, list[int]] | None = None,
) -> PreparedTreeInputs:
    """Encode a multimodal DecisionRequest into single-pass tree-masked Gemma 4 inputs."""
    tokenizer = processor.tokenizer
    image_token = getattr(processor, "image_token", "<|image|>")
    mask_token = getattr(tokenizer, "mask_token", "<mask>") or "<mask>"
    mask_token_id = tokenizer.convert_tokens_to_ids(mask_token)
    if mask_token_id is None or mask_token_id < 0:
        raise ValueError(f"Tokenizer does not contain mask token {mask_token!r}")

    state_text, pil_images = normalize_state_and_images(
        request.state, request.images, image_token=image_token
    )
    state_prompt = f"<|turn>user\n[State]\n{state_text}\n[/State]"

    if pil_images:
        proc_out = processor(text=state_prompt, images=pil_images, return_tensors="pt")
        state_ids = proc_out["input_ids"]  # [1, state_len]
        pixel_values = proc_out.get("pixel_values")
        image_position_ids = proc_out.get("image_position_ids")
    else:
        state_ids = tokenizer(state_prompt, return_tensors="pt")["input_ids"]
        pixel_values = None
        image_position_ids = None

    state_len = int(state_ids.shape[1])

    q_ids_list: list[str] = []
    q_specs_list: list[QuestionSpec] = []
    q_spans: list[tuple[int, int]] = []
    q_mask_positions: list[list[int]] = []
    branch_token_tensors: list[torch.LongTensor] = []
    branch_lengths: list[int] = []

    cursor = state_len
    for qid, qspec in request.questions.items():
        perm = option_orders.get(qid) if option_orders else None
        b_tokens, mask_rel_pos = encode_question_branch(
            qspec,
            tokenizer=tokenizer,
            mask_token_id=mask_token_id,
            mask_token=mask_token,
            option_order=perm,
        )
        b_len = len(b_tokens)
        q_ids_list.append(qid)
        q_specs_list.append(qspec)
        q_spans.append((cursor, cursor + b_len))
        q_mask_positions.append(mask_rel_pos)
        branch_token_tensors.append(torch.tensor([b_tokens], dtype=torch.long))
        branch_lengths.append(b_len)
        cursor += b_len

    all_input_ids = torch.cat([state_ids, *branch_token_tensors], dim=1)
    position_ids, attn_mask_dict = build_tree_attention_masks(
        state_len=state_len,
        branch_lengths=branch_lengths,
        sliding_window=sliding_window,
        device=all_input_ids.device,
        dtype=mask_dtype,
    )

    return PreparedTreeInputs(
        input_ids=all_input_ids,
        position_ids=position_ids,
        attention_mask=attn_mask_dict,
        state_len=state_len,
        question_ids=q_ids_list,
        question_specs=q_specs_list,
        question_spans=q_spans,
        option_mask_positions=q_mask_positions,
        pixel_values=pixel_values,
        image_position_ids=image_position_ids,
    )
