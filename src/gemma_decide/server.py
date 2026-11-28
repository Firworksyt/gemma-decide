"""FastAPI Jev/Laya-compatible multimodal System 1 decision server."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import FastAPI, HTTPException, Query

from gemma_decide.formatting import _load_image
from gemma_decide.schema import DecisionRequest, DecisionResponse


def _sanitize_request_images(
    request: DecisionRequest, *, allow_local_paths: bool
) -> DecisionRequest:
    """Decode and validate inline images at the HTTP boundary (blocking local file reads by default)."""
    new_images: list[Any] | None = None
    if request.images is not None:
        new_images = [_load_image(img, allow_local_paths=allow_local_paths) for img in request.images]

    new_state = request.state
    if isinstance(new_state, list) and new_state and all(
        isinstance(x, dict) and "type" in x for x in new_state
    ):
        sanitized_blocks: list[dict[str, Any]] = []
        for block in new_state:
            btype = block["type"]
            if btype in ("image", "image_url"):
                img_obj = block.get("image", block.get("url"))
                if img_obj is None and isinstance(block.get("image_url"), dict):
                    img_obj = block["image_url"].get("url")
                pil = _load_image(img_obj, allow_local_paths=allow_local_paths)
                sanitized_blocks.append({"type": "image", "image": pil})
            else:
                sanitized_blocks.append(block)
        new_state = sanitized_blocks

    return DecisionRequest(state=new_state, questions=request.questions, images=new_images)


def create_app(
    model: Any,
    processor: Any,
    *,
    model_name: str = "gemma-decide-e2b",
    device: str = "unknown",
    compiled: bool = False,
    allow_local_image_paths: bool = False,
) -> FastAPI:
    """Create a FastAPI app exposing `/health`, `/v1/decisions`, and `/v1/systemone`."""
    app = FastAPI(
        title="Gemma Decide API",
        version="0.1.0",
        description="Multimodal System 1 decision model (Jev/Laya-compatible noul, choice, score).",
    )
    gpu_lock = asyncio.Lock()

    @app.get("/health")
    async def health() -> dict[str, Any]:
        scaler = getattr(model, "temperature_scaler", None)
        temps = dict(scaler.temperatures) if scaler is not None else {}
        return {
            "status": "ok",
            "model": model_name,
            "device": device,
            "compiled": compiled,
            "sliding_window": getattr(model, "sliding_window", None),
            "temperatures": temps,
        }

    async def _run_decide(
        request: DecisionRequest,
        apply_temperature: bool = True,
    ) -> DecisionResponse:
        try:
            clean_req = _sanitize_request_images(
                request, allow_local_paths=allow_local_image_paths
            )
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        async with gpu_lock:
            return await asyncio.to_thread(
                model.decide,
                clean_req,
                processor,
                apply_temperature=apply_temperature,
            )

    @app.post("/v1/decisions", response_model=DecisionResponse)
    async def decisions_endpoint(
        request: DecisionRequest,
        apply_temperature: bool = Query(
            default=True,
            description="Apply per-bucket temperature calibration to logits.",
        ),
    ) -> DecisionResponse:
        return await _run_decide(request, apply_temperature=apply_temperature)

    @app.post("/v1/systemone", response_model=DecisionResponse)
    async def systemone_endpoint(
        request: DecisionRequest,
        apply_temperature: bool = Query(
            default=True,
            description="Apply per-bucket temperature calibration to logits.",
        ),
    ) -> DecisionResponse:
        return await _run_decide(request, apply_temperature=apply_temperature)

    return app
