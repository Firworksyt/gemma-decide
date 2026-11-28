"""High-concurrency multimodal & text Gemma-Decide dataset generator backed by DGX Spark 31B.

Two-stage System 2 -> System 1 distillation pipeline:
  Stage A: Synthesize a diverse bundle of 4-6 typed questions (`noul`, `choice`, `score`)
           tailored to each seed state (text, structured software/agent JSON, or image).
  Stage B: Extract order-debiased soft probability distributions from Gemma 4 31B using
           two-permutation single-token logprob averaging (with prefix-cache reuse on state).

Built for unattended overnight runs:
  - Bounded streaming worker pool so examples flush continuously to JSONL
  - Automatic retries with exponential backoff on transient API/network hiccups
  - Crash-proof resume via existing example IDs
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import APIError, AsyncOpenAI
from PIL import Image
from pydantic import ValidationError

from gemma_decide.data.dataset import DecisionExample, QuestionTargetRecord, save_jsonl_example
from gemma_decide.schema import ChoiceQuestion, DecisionRequest, NoulQuestion, ScoreQuestion

TEXT_SCHEMA_SYNTH_PROMPT = """You are designing a System 1 decision bundle for the given State.
Create a JSON object with a single key `"questions"` mapping 4 to 6 short snake_case IDs to typed decision questions.
Include ALL THREE types with strong diversity:
1. TWO `"noul"` questions (binary yes/no propositions):
   `{"type": "noul", "instructions": "...", "negative_label": "...", "positive_label": "..."}`
   Make one clearly true-or-false grounded in the state (e.g., policy violation, needs human review, factual claim, safety/risk trigger, constraint check) and the other nuanced or genuinely borderline/uncertain.
2. ONE OR TWO `"choice"` questions (mutually exclusive categories):
   `{"type": "choice", "instructions": "...", "criteria": {"key1": "clear description", ...}}`
   Vary the option count across bundles — sometimes 3-5 options, sometimes 6-12 fine-grained options, often including an `"other"` option when natural.
3. ONE OR TWO `"score"` questions (ordered rubric scale from lowest to highest):
   `{"type": "score", "instructions": "...", "criteria": ["level 0 desc", "level 1 desc", ...]}`
   Vary the scale length between 3 and 6 ordered levels (urgency, severity, risk, confidence, quality, relevance, complexity).

Rules:
- Every question must be directly grounded in the State.
- Keep instructions and option descriptions concise, clear, and non-overlapping.
- Output ONLY valid JSON, no markdown fences, no commentary.

State:
"""

VISION_SCHEMA_SYNTH_PROMPT = """You are designing a multimodal System 1 decision bundle for the attached image (and accompanying context if any).
Create a JSON object with a single key `"questions"` mapping 4 to 5 short snake_case IDs to typed visual/multimodal decision questions.
Include ALL THREE types:
1. TWO `"noul"` questions (binary visual yes/no propositions):
   `{"type": "noul", "instructions": "...", "negative_label": "No", "positive_label": "Yes"}`
   Test concrete visual facts (object presence, text/number verification, chart trend, layout/UI state, safety/quality), including at least one subtle or false/borderline claim.
2. ONE OR TWO `"choice"` questions (3 to 8 mutually exclusive visual/semantic categories):
   `{"type": "choice", "instructions": "...", "criteria": {"key1": "desc", ...}}`
3. ONE `"score"` question (3 to 5 ordered visual rubric levels):
   `{"type": "score", "instructions": "...", "criteria": ["lowest...", "...", "highest..."]}`

Rules:
- Every question MUST require looking closely at the image (objects, counts, OCR text, chart trends, document fields, diagrams, spatial relations, scene type, visual quality).
- Output ONLY valid JSON, no markdown fences, no commentary.
"""

SYNTH_SOFTWARE_STATE_PROMPT = """Generate a realistic, compact software/agent JSON state payload for domain: {domain}.
Include realistic fields (logs, user messages, metadata, constraints, tool calls, amounts, timestamps, or edge cases).
Target scenario mood: {mood}.
Keep the JSON concise (100-220 words total). Output ONLY valid JSON, no markdown fences."""

SCENARIO_MOODS = [
    "clearly routine, safe, and benign (no intervention needed)",
    "clearly urgent, risky, or policy-violating (immediate action needed)",
    "genuinely borderline or ambiguous (reasonable reviewers could disagree)",
    "partially successful with minor warnings or edge cases requiring careful judgment",
]

SOFTWARE_DOMAINS = [
    "autonomous coding agent trace with tool calls and constraints",
    "customer support escalation ticket with billing and account history",
    "cloud infrastructure incident alert with metrics and recent deploys",
    "B2B invoice and purchase order validation payload",
    "security operations SIEM alert and shell command audit log",
    "LLM guardrail check on user prompt and assistant draft response",
    "pull request code diff review with CI test summary",
    "e-commerce fraud and chargeback risk event",
    "database migration and SQL query approval request",
    "API routing request with user query and available tools",
    "RAG retrieval grounding check comparing source chunks and draft claim",
    "PII and HIPAA sensitive data leak audit on outbound payload",
    "content moderation and trust-and-safety user report",
    "B2B sales lead qualification and routing record",
    "enterprise SLA breach warning and support queue metadata",
    "software bug report triage with stack trace and reproduction notes",
    "payment webhook anomaly and retry storm diagnostic event",
    "vendor contract clause risk and legal review summary",
    "healthcare patient portal message triage and urgency intake",
    "financial AML transaction monitoring compliance alert",
    "CI/CD production release gate checklist and canary metrics",
    "search query intent disambiguation with session context",
    "corporate email phishing and spoofed domain inspection payload",
    "industrial IoT sensor telemetry anomaly and maintenance log",
]


@dataclass
class SeedState:
    seed_id: str
    source: str
    state: Any
    images: list[Image.Image] | None = None


def _pil_to_data_uri(img: Image.Image, max_side: int = 768) -> str:
    im = img.convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _extract_json_obj(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _tags_for(n: int) -> list[str]:
    if n <= 26:
        return [chr(ord("A") + i) for i in range(n)]
    raise ValueError(f"Spark single-token logprob labeler supports <=26 options, got {n}")


class SparkTeacherGenerator:
    """Async high-concurrency Gemma 4 31B teacher generator with retries & resume."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str = "gemma-4-31B-it-fp8-mtp",
        concurrency: int = 48,
        num_permutations: int = 2,
        max_retries: int = 3,
        seed: int = 42,
    ) -> None:
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=150.0)
        self.model = model
        self.sem = asyncio.Semaphore(concurrency)
        self.num_permutations = num_permutations
        self.max_retries = max_retries
        self.rng = random.Random(seed)
        self._error_log_count = 0

    async def close(self) -> None:
        await self.client.close()

    async def check_connection(self) -> list[str]:
        """Fast preflight check against vLLM /v1/models before starting a long run."""
        models = await self.client.models.list()
        return [m.id for m in models.data]

    async def _chat_with_retry(self, **kwargs: Any) -> Any | None:
        for attempt in range(self.max_retries):
            async with self.sem:
                try:
                    return await self.client.chat.completions.create(model=self.model, **kwargs)
                except (APIError, TimeoutError, OSError) as exc:
                    if attempt + 1 >= self.max_retries:
                        if self._error_log_count < 5:
                            self._error_log_count += 1
                            print(f"[spark_generator] request failed after {self.max_retries} attempts: {type(exc).__name__}: {exc}")
                        return None
            await asyncio.sleep(1.5 * (2**attempt))
        return None

    async def synthesize_software_state(self, idx: int) -> SeedState | None:
        domain = SOFTWARE_DOMAINS[idx % len(SOFTWARE_DOMAINS)]
        mood = SCENARIO_MOODS[(idx // len(SOFTWARE_DOMAINS)) % len(SCENARIO_MOODS)]
        resp = await self._chat_with_retry(
            messages=[
                {
                    "role": "user",
                    "content": SYNTH_SOFTWARE_STATE_PROMPT.format(domain=domain, mood=mood),
                }
            ],
            max_tokens=1200,
            temperature=0.9,
            response_format={"type": "json_object"},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        if resp is None:
            return None
        obj = _extract_json_obj(resp.choices[0].message.content or "")
        if obj is None:
            return None
        return SeedState(seed_id=f"soft_{idx:06d}", source="spark_software_json", state=obj)

    async def synthesize_questions(self, seed: SeedState) -> dict[str, Any] | None:
        state_str = (
            seed.state if isinstance(seed.state, str) else json.dumps(seed.state, indent=2, ensure_ascii=False)
        )
        if seed.images:
            img_blocks = [
                {"type": "image_url", "image_url": {"url": _pil_to_data_uri(im)}} for im in seed.images
            ]
            prompt = VISION_SCHEMA_SYNTH_PROMPT
            if state_str.strip():
                prompt += f"\nAccompanying context:\n{state_str[:1500]}"
            content: Any = [*img_blocks, {"type": "text", "text": prompt}]
        else:
            content = TEXT_SCHEMA_SYNTH_PROMPT + state_str[:3000]

        resp = await self._chat_with_retry(
            messages=[{"role": "user", "content": content}],
            max_tokens=1800,
            temperature=0.8,
            response_format={"type": "json_object"},
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        if resp is None:
            return None

        obj = _extract_json_obj(resp.choices[0].message.content or "")
        if not obj or not isinstance(obj.get("questions"), dict):
            return None

        valid_q: dict[str, Any] = {}
        for qid, qraw in obj["questions"].items():
            if not isinstance(qraw, dict):
                continue
            try:
                req_check = DecisionRequest.model_validate({"state": "ok", "questions": {qid: qraw}})
                qspec = req_check.questions[qid]
                if len(qspec.option_pairs()) <= 20:
                    valid_q[str(qid)] = qspec
            except (ValidationError, ValueError, TypeError):
                pass
        return valid_q if valid_q else None

    async def _label_one_permutation(
        self,
        state_str: str,
        img_blocks: list[dict[str, Any]],
        qspec: NoulQuestion | ChoiceQuestion | ScoreQuestion,
        perm: list[int],
    ) -> list[float] | None:
        pairs = qspec.option_pairs()
        n = len(pairs)
        tags = _tags_for(n)

        lines = [
            "Evaluate the state carefully and pick the single best option.",
            f"State:\n{state_str[:3500]}\n",
            f"Question: {qspec.instructions}",
            "Options:",
        ]
        for tag, orig_idx in zip(tags, perm):
            key, desc = pairs[orig_idx]
            if desc and desc != key:
                lines.append(f"{tag}) {key}: {desc}")
            else:
                lines.append(f"{tag}) {key}")
        lines.append(f"Answer with ONLY one letter ({tags[0]}-{tags[-1]}).")
        prompt = "\n".join(lines)
        content: Any = [*img_blocks, {"type": "text", "text": prompt}] if img_blocks else prompt

        resp = await self._chat_with_retry(
            messages=[{"role": "user", "content": content}],
            max_tokens=1,
            temperature=0.0,
            logprobs=True,
            top_logprobs=min(20, max(n + 4, 8)),
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        if resp is None:
            return None

        lp_content = resp.choices[0].logprobs.content if resp.choices[0].logprobs else None
        if not lp_content:
            return None

        logp_by_tag: dict[str, float] = {}
        for cand in lp_content[0].top_logprobs or []:
            tok = cand.token.strip().upper()
            if tok in tags and tok not in logp_by_tag:
                logp_by_tag[tok] = float(cand.logprob)
        if not logp_by_tag:
            return None

        floor_lp = min(logp_by_tag.values()) - 8.0
        lps = [logp_by_tag.get(t, floor_lp) for t in tags]
        m = max(lps)
        exps = [math.exp(x - m) for x in lps]
        s = sum(exps)
        perm_probs = [e / s for e in exps]

        canonical = [0.0] * n
        for p_val, orig_idx in zip(perm_probs, perm):
            canonical[orig_idx] = p_val
        return canonical

    async def label_question(
        self,
        state_str: str,
        img_blocks: list[dict[str, Any]],
        qspec: NoulQuestion | ChoiceQuestion | ScoreQuestion,
    ) -> QuestionTargetRecord | None:
        n = len(qspec.option_pairs())
        perms: list[list[int]] = [list(range(n))]
        if self.num_permutations >= 2:
            rev = list(reversed(range(n)))
            perms.append(rev)
            if not isinstance(qspec, ScoreQuestion) and n > 2 and self.num_permutations > 2:
                shuf = list(range(n))
                self.rng.shuffle(shuf)
                perms.append(shuf)

        results = await asyncio.gather(
            *[self._label_one_permutation(state_str, img_blocks, qspec, p) for p in perms]
        )
        valid = [r for r in results if r is not None]
        if not valid:
            return None

        avg_probs = [sum(r[i] for r in valid) / len(valid) for i in range(n)]
        total = sum(avg_probs)
        avg_probs = [p / total for p in avg_probs]
        label_idx = max(range(n), key=lambda i: avg_probs[i])
        return QuestionTargetRecord(qtype=qspec.type, label_idx=label_idx, probs=avg_probs)

    async def generate_example(
        self,
        seed: SeedState,
        images_dir: Path | None = None,
    ) -> DecisionExample | None:
        qmap = await self.synthesize_questions(seed)
        if not qmap:
            return None

        state_str = (
            seed.state if isinstance(seed.state, str) else json.dumps(seed.state, indent=2, ensure_ascii=False)
        )
        img_blocks = (
            [{"type": "image_url", "image_url": {"url": _pil_to_data_uri(im)}} for im in seed.images]
            if seed.images
            else []
        )

        labeled_pairs = await asyncio.gather(
            *[self.label_question(state_str, img_blocks, qspec) for qspec in qmap.values()]
        )

        final_q: dict[str, Any] = {}
        final_t: dict[str, QuestionTargetRecord] = {}
        for (qid, qspec), target in zip(qmap.items(), labeled_pairs):
            if target is not None:
                final_q[qid] = qspec
                final_t[qid] = target

        if not final_q:
            return None

        saved_rel_paths: list[str] | None = None
        if seed.images and images_dir is not None:
            images_dir.mkdir(parents=True, exist_ok=True)
            saved_rel_paths = []
            for idx, im in enumerate(seed.images):
                fname = f"{seed.seed_id}_{idx}.jpg"
                out_im = im.convert("RGB")
                if max(out_im.size) > 768:
                    out_im.thumbnail((768, 768))
                out_im.save(images_dir / fname, format="JPEG", quality=90)
                saved_rel_paths.append(f"images/{fname}")

        req = DecisionRequest(state=seed.state, questions=final_q, images=seed.images)
        return DecisionExample(
            example_id=f"gd_{seed.seed_id}",
            source=seed.source,
            request=req,
            targets=final_t,
            image_paths=saved_rel_paths,
        )

    async def run_batch(
        self,
        seeds: list[SeedState],
        output_jsonl: Path,
        *,
        images_dir: Path | None = None,
        existing_ids: set[str] | None = None,
        progress_cb: Any = None,
        bundle_concurrency: int = 12,
    ) -> dict[str, int]:
        """Stream bundles through a bounded worker pool with crash-proof resume."""
        done_ids = existing_ids or set()
        pending = [s for s in seeds if f"gd_{s.seed_id}" not in done_ids]
        skipped = len(seeds) - len(pending)
        written = 0
        failed = 0

        if not pending:
            return {"written": 0, "skipped": skipped, "failed": 0}

        lock = asyncio.Lock()
        queue: asyncio.Queue[SeedState | None] = asyncio.Queue()
        for s in pending:
            queue.put_nowait(s)
        n_workers = max(1, min(bundle_concurrency, len(pending)))
        for _ in range(n_workers):
            queue.put_nowait(None)

        async def _worker() -> None:
            nonlocal written, failed
            while True:
                seed = await queue.get()
                if seed is None:
                    queue.task_done()
                    break
                ex = await self.generate_example(seed, images_dir=images_dir)
                if ex is not None:
                    async with lock:
                        save_jsonl_example(output_jsonl, ex)
                        done_ids.add(ex.example_id)
                        written += 1
                else:
                    failed += 1
                if progress_cb is not None:
                    progress_cb(ex is not None)
                queue.task_done()

        await asyncio.gather(*[_worker() for _ in range(n_workers)])
        return {"written": written, "skipped": skipped, "failed": failed}
