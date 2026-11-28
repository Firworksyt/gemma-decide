"""Unified training dataset format and zero-leakage public train-split adapters."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import load_dataset
from PIL import Image

from gemma_decide.schema import ChoiceQuestion, DecisionRequest, NoulQuestion, ScoreQuestion


@dataclass
class QuestionTargetRecord:
    qtype: str
    label_idx: int
    probs: list[float]


@dataclass
class DecisionExample:
    """Single multimodal or text state paired with K questions and soft probability targets."""

    example_id: str
    source: str
    request: DecisionRequest
    targets: dict[str, QuestionTargetRecord]
    image_paths: list[str] | None = None

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "id": self.example_id,
            "source": self.source,
            "state": self.request.state,
            "image_paths": self.image_paths or [],
            "questions": {
                qid: qspec.model_dump() for qid, qspec in self.request.questions.items()
            },
            "targets": {
                qid: {
                    "type": t.qtype,
                    "label_idx": t.label_idx,
                    "probs": t.probs,
                }
                for qid, t in self.targets.items()
            },
        }

    @classmethod
    def from_json_dict(cls, data: dict[str, Any], base_dir: Path | None = None) -> DecisionExample:
        raw_paths = data.get("image_paths") or []
        resolved_paths: list[str] = []
        pil_images: list[Image.Image] = []
        for p in raw_paths:
            full_p = Path(p)
            if not full_p.is_absolute() and base_dir is not None:
                full_p = base_dir / full_p
            resolved_paths.append(str(full_p))
            if full_p.exists():
                pil_images.append(Image.open(full_p).convert("RGB"))

        req = DecisionRequest.model_validate(
            {
                "state": data["state"],
                "questions": data["questions"],
                "images": pil_images if pil_images else None,
            }
        )
        targets = {
            qid: QuestionTargetRecord(
                qtype=str(t["type"]),
                label_idx=int(t["label_idx"]),
                probs=[float(x) for x in t["probs"]],
            )
            for qid, t in data["targets"].items()
        }
        return cls(
            example_id=str(data["id"]),
            source=str(data.get("source", "unknown")),
            request=req,
            targets=targets,
            image_paths=resolved_paths if resolved_paths else None,
        )


def load_existing_ids(path: str | Path) -> set[str]:
    """Scan an existing JSONL file and return all already-written example IDs for resume."""
    p = Path(path)
    if not p.exists():
        return set()
    ids: set[str] = set()
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "id" in obj:
                    ids.add(str(obj["id"]))
            except json.JSONDecodeError:
                continue
    return ids


def save_jsonl_example(path: Path, example: DecisionExample) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(example.to_json_dict(), ensure_ascii=False) + "\n")


def load_jsonl_dataset(path: str | Path, max_examples: int | None = None) -> list[DecisionExample]:
    p = Path(path)
    base_dir = p.parent
    examples: list[DecisionExample] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            examples.append(DecisionExample.from_json_dict(json.loads(line), base_dir=base_dir))
            if max_examples is not None and len(examples) >= max_examples:
                break
    return examples


def _one_hot(idx: int, n: int) -> list[float]:
    v = [0.0] * n
    v[idx] = 1.0
    return v


def _save_anchor_image(img: Image.Image, images_dir: Path, fname: str, max_side: int = 768) -> str:
    images_dir.mkdir(parents=True, exist_ok=True)
    out_path = images_dir / fname
    if not out_path.exists():
        im = img.convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side))
        im.save(out_path, format="JPEG", quality=90)
    return f"images/{fname}"


def build_public_train_anchors(
    *,
    n_sst2: int = 800,
    n_sst5: int = 1000,
    n_mnli: int = 1500,
    n_mnli_noul: int = 0,
    n_boolq: int = 0,
    n_banking77: int = 1500,
    n_sciq: int = 800,
    n_arc: int = 0,
    n_aokvqa: int = 0,
    n_scienceqa: int = 0,
    images_dir: Path | None = None,
    existing_ids: set[str] | None = None,
    seed: int = 42,
) -> list[DecisionExample]:
    """Build strictly train-split ground-truth anchors (zero leakage into held-out evals).

    Held-out OOD benchmarks NEVER included here:
      - LocalLLaMA/typed-decisions
      - Lin-Chen/MMStar
      - TIGER-Lab/MMLU-Pro
    """
    skip = existing_ids or set()
    examples: list[DecisionExample] = []

    if n_sst2 > 0:
        r = random.Random(seed + 101)
        ds = load_dataset("SetFit/sst2", split="train")
        idxs = r.sample(range(len(ds)), min(n_sst2, len(ds)))
        for i in idxs:
            eid = f"anchor_sst2_{i}"
            if eid in skip:
                continue
            row = ds[i]
            lbl = int(row["label"])
            examples.append(
                DecisionExample(
                    example_id=eid,
                    source="sst2_train",
                    request=DecisionRequest(
                        state=row["text"],
                        questions={
                            "positive": NoulQuestion(
                                instructions="This review expresses positive sentiment.",
                                negative_label="Negative sentiment",
                                positive_label="Positive sentiment",
                            )
                        },
                    ),
                    targets={"positive": QuestionTargetRecord("noul", lbl, _one_hot(lbl, 2))},
                )
            )

    if n_boolq > 0:
        r = random.Random(seed + 102)
        ds = load_dataset("google/boolq", split="train")
        idxs = r.sample(range(len(ds)), min(n_boolq, len(ds)))
        for i in idxs:
            eid = f"anchor_boolq_{i}"
            if eid in skip:
                continue
            row = ds[i]
            lbl = 1 if bool(row["answer"]) else 0
            q_txt = str(row["question"]).strip()
            if not q_txt.endswith("?"):
                q_txt += "?"
            examples.append(
                DecisionExample(
                    example_id=eid,
                    source="boolq_train",
                    request=DecisionRequest(
                        state=str(row["passage"])[:2500],
                        questions={
                            "answer": NoulQuestion(
                                instructions=q_txt,
                                negative_label="No / False based on the passage",
                                positive_label="Yes / True based on the passage",
                            )
                        },
                    ),
                    targets={"answer": QuestionTargetRecord("noul", lbl, _one_hot(lbl, 2))},
                )
            )

    if n_sst5 > 0:
        r = random.Random(seed + 103)
        ds = load_dataset("SetFit/sst5", split="train")
        idxs = r.sample(range(len(ds)), min(n_sst5, len(ds)))
        rubric = [
            "Very negative sentiment",
            "Negative sentiment",
            "Neutral or mixed sentiment",
            "Positive sentiment",
            "Very positive sentiment",
        ]
        for i in idxs:
            eid = f"anchor_sst5_{i}"
            if eid in skip:
                continue
            row = ds[i]
            lbl = int(row["label"])
            examples.append(
                DecisionExample(
                    example_id=eid,
                    source="sst5_train",
                    request=DecisionRequest(
                        state=row["text"],
                        questions={
                            "sentiment": ScoreQuestion(
                                instructions="Rate the overall sentiment of this review.",
                                criteria=rubric,
                            )
                        },
                    ),
                    targets={"sentiment": QuestionTargetRecord("score", lbl, _one_hot(lbl, 5))},
                )
            )

    if n_mnli > 0 or n_mnli_noul > 0:
        r = random.Random(seed + 104)
        ds = load_dataset("nyu-mll/glue", "mnli", split="train")
        total_need = min(n_mnli + n_mnli_noul, len(ds))
        idxs = r.sample(range(len(ds)), total_need)
        choice_idxs = idxs[: min(n_mnli, len(idxs))]
        noul_idxs = idxs[min(n_mnli, len(idxs)) :]

        criteria = {
            "entailment": "The hypothesis logically follows from and is guaranteed true given the premise.",
            "neutral": "The hypothesis might be true or false; the premise neither confirms nor contradicts it.",
            "contradiction": "The hypothesis directly contradicts or is incompatible with the premise.",
        }
        for i in choice_idxs:
            eid = f"anchor_mnli_{i}"
            if eid in skip:
                continue
            row = ds[i]
            lbl = int(row["label"])
            examples.append(
                DecisionExample(
                    example_id=eid,
                    source="mnli_train",
                    request=DecisionRequest(
                        state={"premise": row["premise"], "hypothesis": row["hypothesis"]},
                        questions={
                            "nli": ChoiceQuestion(
                                instructions="What is the logical relationship between the premise and the hypothesis?",
                                criteria=criteria,
                            )
                        },
                    ),
                    targets={"nli": QuestionTargetRecord("choice", lbl, _one_hot(lbl, 3))},
                )
            )

        for i in noul_idxs:
            eid = f"anchor_mnli_noul_{i}"
            if eid in skip:
                continue
            row = ds[i]
            raw_lbl = int(row["label"])
            # Alternate between testing entailment (0) vs contradiction (2) so noul covers factual verification
            if i % 2 == 0:
                lbl = 1 if raw_lbl == 0 else 0
                q = NoulQuestion(
                    instructions="The hypothesis is logically entailed (guaranteed true) by the premise.",
                    negative_label="Not entailed",
                    positive_label="Entailed by premise",
                )
            else:
                lbl = 1 if raw_lbl == 2 else 0
                q = NoulQuestion(
                    instructions="The hypothesis directly contradicts the premise.",
                    negative_label="Does not contradict",
                    positive_label="Directly contradicts premise",
                )
            examples.append(
                DecisionExample(
                    example_id=eid,
                    source="mnli_noul_train",
                    request=DecisionRequest(
                        state={"premise": row["premise"], "hypothesis": row["hypothesis"]},
                        questions={"verify": q},
                    ),
                    targets={"verify": QuestionTargetRecord("noul", lbl, _one_hot(lbl, 2))},
                )
            )

    if n_banking77 > 0:
        r = random.Random(seed + 105)
        ds = load_dataset("PolyAI/banking77", split="train")
        label_names: list[str] = list(ds.features["label"].names)
        idxs = r.sample(range(len(ds)), min(n_banking77, len(ds)))
        for i in idxs:
            eid = f"anchor_b77_{i}"
            if eid in skip:
                continue
            row = ds[i]
            lbl = int(row["label"])
            # Mix full 77-way (40%) and medium/large subsets of 6-25 options (60%)
            if r.random() < 0.4:
                chosen_ids = list(range(len(label_names)))
            else:
                k = r.choice([6, 8, 10, 15, 25])
                distractors = r.sample([x for x in range(len(label_names)) if x != lbl], k - 1)
                chosen_ids = [lbl, *distractors]
                r.shuffle(chosen_ids)
            criteria = {label_names[j]: label_names[j].replace("_", " ") for j in chosen_ids}
            local_lbl = chosen_ids.index(lbl)
            examples.append(
                DecisionExample(
                    example_id=eid,
                    source="banking77_train",
                    request=DecisionRequest(
                        state=row["text"],
                        questions={
                            "intent": ChoiceQuestion(
                                instructions="Classify this banking customer query into the exact intent category.",
                                criteria=criteria,
                            )
                        },
                    ),
                    targets={
                        "intent": QuestionTargetRecord(
                            "choice", local_lbl, _one_hot(local_lbl, len(chosen_ids))
                        )
                    },
                )
            )

    if n_sciq > 0:
        r = random.Random(seed + 106)
        ds = load_dataset("allenai/sciq", split="train")
        idxs = r.sample(range(len(ds)), min(n_sciq, len(ds)))
        for i in idxs:
            eid = f"anchor_sciq_{i}"
            if eid in skip:
                continue
            row = ds[i]
            opts = [
                row["correct_answer"],
                row["distractor1"],
                row["distractor2"],
                row["distractor3"],
            ]
            if any(not o or not str(o).strip() for o in opts):
                continue
            order = list(range(4))
            r.shuffle(order)
            criteria = {chr(ord("A") + pos): str(opts[orig]) for pos, orig in enumerate(order)}
            correct_pos = order.index(0)
            state_txt = row["support"].strip() if row.get("support") else "Use general scientific knowledge."
            examples.append(
                DecisionExample(
                    example_id=eid,
                    source="sciq_train",
                    request=DecisionRequest(
                        state=state_txt,
                        questions={
                            "answer": ChoiceQuestion(
                                instructions=str(row["question"]),
                                criteria=criteria,
                            )
                        },
                    ),
                    targets={"answer": QuestionTargetRecord("choice", correct_pos, _one_hot(correct_pos, 4))},
                )
            )

    if n_arc > 0:
        r = random.Random(seed + 107)
        arc_rows: list[tuple[str, dict[str, Any]]] = []
        for cfg in ("ARC-Challenge", "ARC-Easy"):
            ds = load_dataset("allenai/ai2_arc", cfg, split="train")
            for i, row in enumerate(ds):
                arc_rows.append((f"anchor_arc_{cfg}_{i}", dict(row)))
        r.shuffle(arc_rows)
        for eid, row in arc_rows[:n_arc]:
            if eid in skip:
                continue
            labels = list(row["choices"]["label"])
            texts = list(row["choices"]["text"])
            ans = str(row["answerKey"]).strip()
            if len(texts) < 2 or ans not in labels:
                continue
            lbl_idx = labels.index(ans)
            criteria = {str(lbl): str(txt) for lbl, txt in zip(labels, texts)}
            examples.append(
                DecisionExample(
                    example_id=eid,
                    source="ai2_arc_train",
                    request=DecisionRequest(
                        state="Use scientific reasoning and world knowledge to answer the question.",
                        questions={
                            "answer": ChoiceQuestion(
                                instructions=str(row["question"]),
                                criteria=criteria,
                            )
                        },
                    ),
                    targets={"answer": QuestionTargetRecord("choice", lbl_idx, _one_hot(lbl_idx, len(texts)))},
                )
            )

    if n_aokvqa > 0:
        r = random.Random(seed + 108)
        ds = load_dataset("HuggingFaceM4/A-OKVQA", split="train")
        idxs = r.sample(range(len(ds)), min(n_aokvqa, len(ds)))
        for i in idxs:
            eid = f"anchor_aokvqa_{i}"
            if eid in skip:
                continue
            row = ds[i]
            choices = list(row.get("choices") or [])
            lbl = row.get("correct_choice_idx")
            img = row.get("image")
            if img is None or len(choices) < 2 or lbl is None:
                continue
            lbl_int = int(lbl)
            criteria = {chr(ord("A") + j): str(c) for j, c in enumerate(choices)}
            rel_paths = (
                [_save_anchor_image(img, images_dir, f"aokvqa_{i:06d}.jpg")]
                if images_dir is not None
                else None
            )
            examples.append(
                DecisionExample(
                    example_id=eid,
                    source="aokvqa_train",
                    request=DecisionRequest(
                        state="Inspect the attached image carefully and answer the question.",
                        images=[img.convert("RGB")],
                        questions={
                            "answer": ChoiceQuestion(
                                instructions=str(row["question"]),
                                criteria=criteria,
                            )
                        },
                    ),
                    targets={
                        "answer": QuestionTargetRecord(
                            "choice", lbl_int, _one_hot(lbl_int, len(choices))
                        )
                    },
                    image_paths=rel_paths,
                )
            )

    if n_scienceqa > 0:
        # ScienceQA-IMG only ships validation & test splits; never used in our MMStar eval!
        r = random.Random(seed + 109)
        ds = load_dataset("lmms-lab/ScienceQA", "ScienceQA-IMG", split="validation")
        idxs = r.sample(range(len(ds)), min(n_scienceqa, len(ds)))
        for i in idxs:
            eid = f"anchor_scienceqa_{i}"
            if eid in skip:
                continue
            row = ds[i]
            choices = list(row.get("choices") or [])
            lbl = row.get("answer")
            img = row.get("image")
            if img is None or len(choices) < 2 or lbl is None:
                continue
            lbl_int = int(lbl)
            if lbl_int < 0 or lbl_int >= len(choices):
                continue
            criteria = {chr(ord("A") + j): str(c) for j, c in enumerate(choices)}
            hint = str(row.get("hint") or "").strip()
            state_txt = (
                f"Context: {hint[:1000]}"
                if hint
                else "Examine the attached science figure or diagram carefully."
            )
            rel_paths = (
                [_save_anchor_image(img, images_dir, f"scienceqa_{i:06d}.jpg")]
                if images_dir is not None
                else None
            )
            examples.append(
                DecisionExample(
                    example_id=eid,
                    source="scienceqa_img",
                    request=DecisionRequest(
                        state=state_txt,
                        images=[img.convert("RGB")],
                        questions={
                            "answer": ChoiceQuestion(
                                instructions=str(row["question"]),
                                criteria=criteria,
                            )
                        },
                    ),
                    targets={
                        "answer": QuestionTargetRecord(
                            "choice", lbl_int, _one_hot(lbl_int, len(choices))
                        )
                    },
                    image_paths=rel_paths,
                )
            )

    random.Random(seed + 999).shuffle(examples)
    return examples
