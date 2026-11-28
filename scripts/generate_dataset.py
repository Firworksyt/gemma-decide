"""Generate a multimodal + text Gemma-Decide dataset using DGX Spark Gemma 4 31B + train anchors.

Crash-proof & fully resumable: re-running the exact same command skips every completed
software state, Spark bundle, and public anchor automatically!

Overnight v1 preset (~22,000 bundles / ~48,000+ calibrated questions, ~7-8h on DGX Spark):
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run python scripts/generate_dataset.py --preset v1_overnight

Quick dry-run verification:
  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run python scripts/generate_dataset.py --preset dry_run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset
from rich.console import Console
from rich.table import Table
from tqdm import tqdm

from gemma_decide.data.dataset import (
    build_public_train_anchors,
    load_existing_ids,
    save_jsonl_example,
)
from gemma_decide.data.spark_generator import SeedState, SparkTeacherGenerator

console = Console()

PRESETS: dict[str, dict[str, Any]] = {
    "v1_overnight": {
        "output": "data/generated/gemma_decide_v1.jsonl",
        "n_software": 2000,
        "n_text": 2000,
        "n_vision": 2000,
        "n_anchors": 12000,
        "n_aokvqa": 3000,
        "n_scienceqa": 1000,
        "vision_dataset": "multi",
        "concurrency": 48,
        "bundle_concurrency": 16,
        "permutations": 2,
    },
    "pilot": {
        "output": "data/generated/pilot_v1.jsonl",
        "n_software": 80,
        "n_text": 80,
        "n_vision": 60,
        "n_anchors": 1500,
        "n_aokvqa": 400,
        "n_scienceqa": 200,
        "vision_dataset": "multi",
        "concurrency": 48,
        "bundle_concurrency": 12,
        "permutations": 2,
    },
    "dry_run": {
        "output": "data/generated/_dry_run_test.jsonl",
        "n_software": 2,
        "n_text": 2,
        "n_vision": 4,
        "n_anchors": 16,
        "n_aokvqa": 2,
        "n_scienceqa": 2,
        "vision_dataset": "multi",
        "concurrency": 16,
        "bundle_concurrency": 4,
        "permutations": 2,
    },
}


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def _load_cached_software_seeds(cache_path: Path) -> dict[str, SeedState]:
    seeds: dict[str, SeedState] = {}
    if not cache_path.exists():
        return seeds
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                seeds[obj["seed_id"]] = SeedState(
                    seed_id=obj["seed_id"],
                    source=obj.get("source", "spark_software_json"),
                    state=obj["state"],
                )
            except (json.JSONDecodeError, KeyError):
                continue
    return seeds


def _append_software_seed(cache_path: Path, seed: SeedState) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {"seed_id": seed.seed_id, "source": seed.source, "state": seed.state},
                ensure_ascii=False,
            )
            + "\n"
        )


def collect_text_seeds(n: int, seed: int = 42) -> list[SeedState]:
    if n <= 0:
        return []
    rng = random.Random(seed)
    seeds: list[SeedState] = []

    sources = [
        ("Firworks/no_robots-gemmafy", None, "nr", "spark_no_robots", max(1, n // 2)),
        ("Firworks/wildchat-1m-gemmafy", None, "wc", "spark_wildchat", n),
    ]
    for repo, cfg, prefix, src_name, quota in sources:
        rem = min(quota, n - len(seeds))
        if rem <= 0:
            continue
        try:
            ds = load_dataset(repo, cfg, split="train") if cfg else load_dataset(repo, split="train")
            idxs = rng.sample(range(len(ds)), min(rem, len(ds)))
            for idx in idxs:
                row = ds[idx]
                if "messages" in row or "conversation" in row:
                    msgs = row.get("messages") or row.get("conversation") or []
                    txt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs[:4])
                else:
                    txt = str(row.get("text") or "")
                if txt.strip():
                    seeds.append(SeedState(f"{prefix}_{idx:06d}", src_name, txt[:2500]))
        except (OSError, ValueError, RuntimeError) as e:
            console.print(f"[yellow]Skipping {repo}: {e}[/yellow]")

    return seeds[:n]


def _collect_from_single_vision_ds(
    repo: str,
    cfg: str | None,
    split: str,
    prefix: str,
    n: int,
    rng: random.Random,
) -> list[SeedState]:
    if n <= 0:
        return []
    ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
    idxs = rng.sample(range(len(ds)), min(n * 2, len(ds)))
    out: list[SeedState] = []
    for idx in idxs:
        if len(out) >= n:
            break
        row = ds[idx]
        img = row.get("image")
        if img is None and isinstance(row.get("images"), list) and row["images"]:
            img = row["images"][0]
        if img is None:
            continue
        context = ""
        for k in ("hint", "query", "question", "caption", "text", "context"):
            if row.get(k) and isinstance(row[k], str):
                context = row[k][:500]
                break
        out.append(
            SeedState(
                seed_id=f"{prefix}_{idx:06d}",
                source=f"spark_vision_{prefix}",
                state=context or "Evaluate the attached image.",
                images=[img.convert("RGB")],
            )
        )
    return out


def collect_vision_seeds(n: int, vision_dataset: str, seed: int = 42) -> list[SeedState]:
    """Pull diverse image states from 4 public vision sources (never MMStar!)."""
    if n <= 0:
        return []
    rng = random.Random(seed + 7)
    if vision_dataset == "multi":
        # Balanced 4-domain mix: real photos + charts + documents/OCR + science diagrams
        per = max(1, n // 4)
        rem = n - per * 3
        specs = [
            ("HuggingFaceM4/A-OKVQA", None, "train", "vis_aok", per),
            ("HuggingFaceM4/ChartQA", None, "train", "vis_chart", per),
            ("HuggingFaceM4/DocumentVQA", None, "train", "vis_doc", per),
            ("lmms-lab/ScienceQA", "ScienceQA-IMG", "validation", "vis_sci", rem),
        ]
        seeds: list[SeedState] = []
        for repo, cfg, split, prefix, count in specs:
            try:
                got = _collect_from_single_vision_ds(repo, cfg, split, prefix, count, rng)
                console.print(f"  [cyan]{repo}[/cyan]: collected {len(got)} image seeds")
                seeds.extend(got)
            except (OSError, ValueError, RuntimeError) as e:
                console.print(f"  [yellow]Skipping {repo}: {e}[/yellow]")
        rng.shuffle(seeds)
        return seeds[:n]

    if ":" in vision_dataset:
        repo, cfg = vision_dataset.split(":", 1)
    else:
        repo, cfg = vision_dataset, None
    return _collect_from_single_vision_ds(repo, cfg, "train", "vis", n, rng)


def print_dataset_summary(jsonl_path: Path) -> None:
    if not jsonl_path.exists():
        return
    by_source: Counter[str] = Counter()
    by_qtype: Counter[str] = Counter()
    n_mm = 0
    n_bundles = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            n_bundles += 1
            by_source[obj.get("source", "unknown")] += 1
            if obj.get("image_paths"):
                n_mm += 1
            for q in (obj.get("questions") or {}).values():
                by_qtype[q.get("type", "unknown")] += 1

    table = Table(title=f"Dataset Summary: {jsonl_path} ({n_bundles} bundles, {sum(by_qtype.values())} questions, {n_mm} multimodal)")
    table.add_column("Source")
    table.add_column("Bundles", justify="right")
    for src, cnt in by_source.most_common():
        table.add_row(src, str(cnt))
    console.print(table)
    console.print(f"Question type breakdown: {dict(by_qtype)}")


async def run_generation(args: argparse.Namespace) -> None:
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    images_dir = out_path.parent / "images"
    soft_cache_path = out_path.with_suffix(".software_seeds.jsonl")

    existing_ids = load_existing_ids(out_path)
    if existing_ids:
        console.print(
            f"[bold green]Resume mode:[/bold green] found {len(existing_ids)} already-completed bundles in {out_path}"
        )

    gen = SparkTeacherGenerator(
        base_url=os.environ["SPARK_BASE_URL"],
        api_key=os.environ["SPARK_API_KEY"],
        model=os.environ.get("SPARK_MODEL", "gemma-4-31B-it-fp8-mtp"),
        concurrency=args.concurrency,
        num_permutations=args.permutations,
        seed=args.seed,
    )

    need_spark = (args.n_software > 0) or (args.n_text > 0) or (args.n_vision > 0)
    try:
        if need_spark:
            models = await gen.check_connection()
            console.print(f"[green]Spark preflight OK:[/green] {os.environ['SPARK_BASE_URL']} -> {models}")
        seeds: list[SeedState] = []

        if args.n_software > 0:
            cached_soft = _load_cached_software_seeds(soft_cache_path)
            missing_idxs = [i for i in range(args.n_software) if f"soft_{i:06d}" not in cached_soft]
            if cached_soft:
                console.print(
                    f"[cyan]Loaded {len(cached_soft)} cached software states ({len(missing_idxs)} remaining to synthesize).[/cyan]"
                )
            if missing_idxs:
                console.print(
                    f"[cyan]Synthesizing {len(missing_idxs)} structured software/agent JSON states on Spark...[/cyan]"
                )
                pbar = tqdm(total=len(missing_idxs), desc="synth_software_states")
                soft_lock = asyncio.Lock()

                async def _gen_soft(i: int) -> None:
                    s = await gen.synthesize_software_state(i)
                    if s is not None:
                        async with soft_lock:
                            _append_software_seed(soft_cache_path, s)
                            cached_soft[s.seed_id] = s
                    pbar.update(1)

                await asyncio.gather(*[_gen_soft(i) for i in missing_idxs])
                pbar.close()

            for i in range(args.n_software):
                sid = f"soft_{i:06d}"
                if sid in cached_soft:
                    seeds.append(cached_soft[sid])

        if args.n_text > 0:
            text_seeds = collect_text_seeds(args.n_text, seed=args.seed)
            console.print(f"[cyan]Collected {len(text_seeds)} real text/conversation seeds.[/cyan]")
            seeds.extend(text_seeds)

        if args.n_vision > 0:
            vis_seeds = collect_vision_seeds(args.n_vision, args.vision_dataset, seed=args.seed)
            console.print(f"[cyan]Collected {len(vis_seeds)} multimodal image seeds.[/cyan]")
            seeds.extend(vis_seeds)

        if seeds:
            pending_count = sum(1 for s in seeds if f"gd_{s.seed_id}" not in existing_ids)
            console.print(
                f"[bold cyan]Spark labeling:[/bold cyan] {pending_count} pending / {len(seeds)} total bundles "
                f"(concurrency={args.concurrency}, bundle_workers={args.bundle_concurrency}, perms={args.permutations})"
            )
            pbar = tqdm(total=pending_count, desc="spark_label_bundles")
            stats = await gen.run_batch(
                seeds,
                out_path,
                images_dir=images_dir,
                existing_ids=existing_ids,
                bundle_concurrency=args.bundle_concurrency,
                progress_cb=lambda ok: pbar.update(1),
            )
            pbar.close()
            console.print(
                f"[green]Spark stage done:[/green] written={stats['written']}, "
                f"resumed_skipped={stats['skipped']}, failed={stats['failed']}"
            )
    finally:
        await gen.close()

    if args.n_anchors > 0 or args.n_aokvqa > 0 or args.n_scienceqa > 0:
        # Balanced non-sentiment-heavy anchor mix (fixes noul generalization!)
        # Shares across 7 text anchor sources sum to ~1.0
        a = args.n_anchors
        anchors = build_public_train_anchors(
            n_sst2=int(a * 0.08),
            n_boolq=int(a * 0.16),
            n_mnli_noul=int(a * 0.16),
            n_sst5=int(a * 0.14),
            n_mnli=int(a * 0.16),
            n_banking77=int(a * 0.16),
            n_sciq=int(a * 0.07),
            n_arc=int(a * 0.07),
            n_aokvqa=args.n_aokvqa,
            n_scienceqa=args.n_scienceqa,
            images_dir=images_dir,
            existing_ids=existing_ids,
            seed=args.seed,
        )
        for ex in anchors:
            save_jsonl_example(out_path, ex)
        console.print(f"[green]Appended {len(anchors)} new ground-truth train anchors to {out_path}[/green]")

    print_dataset_summary(out_path)


def main() -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(description="Generate multimodal + text Gemma-Decide dataset.")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--n-software", type=int, default=None)
    parser.add_argument("--n-text", type=int, default=None)
    parser.add_argument("--n-vision", type=int, default=None)
    parser.add_argument("--n-anchors", type=int, default=None)
    parser.add_argument("--n-aokvqa", type=int, default=None)
    parser.add_argument("--n-scienceqa", type=int, default=None)
    parser.add_argument("--vision-dataset", type=str, default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--bundle-concurrency", type=int, default=None)
    parser.add_argument("--permutations", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    defaults = PRESETS[args.preset] if args.preset else PRESETS["pilot"]
    for key, val in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, val)

    asyncio.run(run_generation(args))


if __name__ == "__main__":
    main()
