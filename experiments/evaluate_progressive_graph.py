"""Evaluate progressive query-graph completion on the full Visual Genome gallery.

Protocol
--------
For every selected query, remove three query-side triplets to form G0, then
restore them one by one to obtain G1, G2, and G3 (the complete query graph).
The IRESG checkpoint and the FAISS gallery stay fixed.  Relevance is defined by
the multi-ground-truth lists in ``Target.json``.

Run this file from the repository root, for example:

    python Controller/IRESGController/experiments/evaluate_progressive_graph.py

Use ``--dry-run`` first to validate paths and create the reproducible 200-query
cohort without loading the model or encoding the full gallery.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from config import Checkpoint, ConfigData
from Controller.IRESGController.config_run import (
    activation,
    backbone,
    d_ffn,
    dilation,
    dropout,
    hidden_dim,
    lr_backbone,
    masks,
    max_lenght,
    max_triplet,
    nhead,
    nlayer,
    pre_train,
    random_erasing_prob,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
PROTOCOL_VERSION = 1


def make_evaluation_transform():
    """Match the validation transform used by the IRESG training pipeline."""
    import Controller.IRESGController.dataset.transform as dataset_transforms

    return dataset_transforms.Compose(
        [
            dataset_transforms.RandomResize([512], max_size=544),
            dataset_transforms.ToTensor(),
            dataset_transforms.Normalize(
                [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
            ),
        ]
    )


class GalleryDataset(Dataset):
    def __init__(self, image_root: Path, image_ids: Sequence[str]):
        self.image_root = image_root
        self.image_ids = list(image_ids)
        self.transform = make_evaluation_transform()

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int):
        image_id = self.image_ids[index]
        image_path = self.image_root / image_id
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            tensor, _ = self.transform(image, target=None)
        return image_id, tensor


def gallery_collate(batch):
    image_ids, tensors = zip(*batch)
    return list(image_ids), list(tensors)


def parse_args() -> argparse.Namespace:
    vg_root = Path(ConfigData.root) / "VisualGenome"
    default_output = PROJECT_ROOT / "workdirs" / "iresg_progressive_graph_full_gallery"

    parser = argparse.ArgumentParser(
        description=(
            "Run G0-G3 progressive graph evaluation with the project IRESG "
            "model and the complete Visual Genome gallery."
        )
    )
    parser.add_argument("--image-root", type=Path, default=vg_root / "VG_100K")
    parser.add_argument(
        "--split-file", type=Path, default=vg_root / "anno_iresg" / "test.json"
    )
    parser.add_argument("--target-file", type=Path, default=vg_root / "Target.json")
    parser.add_argument("--checkpoint", type=Path, default=Path(Checkpoint.ckpt_IRESG))
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument(
        "--removal-seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46]
    )
    parser.add_argument("--remove-count", type=int, default=3)
    parser.add_argument("--min-triplets", type=int, default=4)
    parser.add_argument("--ks", type=int, nargs="+", default=[10, 20, 50])
    parser.add_argument("--gallery-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use CUDA float16 autocast while encoding gallery/query images.",
    )
    parser.add_argument(
        "--rebuild-gallery", action="store_true", help="Ignore an existing cache."
    )
    parser.add_argument(
        "--regenerate-cohort", action="store_true", help="Replace selected_queries.json."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data and create the cohort without loading model/gallery.",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} was not found: {path}")


def collect_gallery_image_ids(
    image_root: Path,
) -> tuple[list[str], list[dict[str, Any]]]:
    if not image_root.is_dir():
        raise FileNotFoundError(f"Visual Genome image directory was not found: {image_root}")
    image_paths = sorted(
        (
            path
            for path in image_root.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name,
    )
    excluded_images: list[dict[str, Any]] = []
    image_ids: list[str] = []
    for path in image_paths:
        size = path.stat().st_size
        if size == 0:
            excluded_images.append(
                {"image_id": path.name, "size_bytes": size, "reason": "empty_file"}
            )
        else:
            image_ids.append(path.name)
    if not image_ids:
        raise RuntimeError(f"No gallery images were found in {image_root}")
    if len(image_ids) != len(set(image_ids)):
        raise RuntimeError("Duplicate gallery filenames were found.")
    return image_ids, excluded_images


def load_target_map(path: Path) -> dict[str, list[str]]:
    rows = load_json(path)
    target_map: dict[str, list[str]] = {}
    for row_number, row in enumerate(rows):
        if not isinstance(row, dict) or "image_query" not in row:
            raise ValueError(f"Invalid Target.json row at index {row_number}")
        targets = row.get("target")
        if not isinstance(targets, list) or not targets:
            raise ValueError(f"Missing targets at Target.json row {row_number}")
        query_id = str(row["image_query"])
        unique_targets = list(dict.fromkeys(map(str, targets)))
        previous = target_map.get(query_id)
        if previous is not None and previous != unique_targets:
            raise ValueError(f"Conflicting target lists for query {query_id}")
        target_map[query_id] = unique_targets
    return target_map


def deduplicate_split_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    by_query: dict[str, dict[str, Any]] = {}
    for row_number, row in enumerate(rows):
        try:
            query_id = str(row["qe"]["image_id"])
            query_triplets = list(map(str, row["qe"]["trip"]))
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Invalid split row at index {row_number}") from exc

        normalized = {
            "query_id": query_id,
            "triplets": query_triplets,
            "paired_target": str(row["rev"]["image_id"]),
        }
        previous = by_query.get(query_id)
        if previous is not None and previous != normalized:
            raise ValueError(f"Query {query_id} has conflicting duplicate records")
        by_query[query_id] = normalized
    return list(by_query.values())


def stratified_sample(
    records: Sequence[dict[str, Any]], sample_size: int, seed: int
) -> list[dict[str, Any]]:
    """Sample proportionally by query triplet count using largest remainders."""
    if sample_size <= 0:
        raise ValueError("num-samples must be positive")
    if sample_size > len(records):
        raise ValueError(
            f"Requested {sample_size} samples, but only {len(records)} are eligible"
        )

    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[len(record["triplets"])].append(record)

    exact = {
        key: sample_size * len(group) / len(records) for key, group in groups.items()
    }
    quotas = {key: min(len(groups[key]), math.floor(value)) for key, value in exact.items()}
    remaining = sample_size - sum(quotas.values())
    priority = sorted(groups, key=lambda key: (-(exact[key] - quotas[key]), key))
    while remaining:
        progressed = False
        for key in priority:
            if quotas[key] < len(groups[key]):
                quotas[key] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            raise RuntimeError("Unable to allocate the requested stratified sample")

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for key in sorted(groups):
        candidates = sorted(groups[key], key=lambda item: item["query_id"])
        selected.extend(rng.sample(candidates, quotas[key]))
    return sorted(selected, key=lambda item: item["query_id"])


def cohort_signature(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "split_file": str(args.split_file.resolve()),
        "target_file": str(args.target_file.resolve()),
        "num_samples": args.num_samples,
        "sample_seed": args.sample_seed,
        "min_triplets": args.min_triplets,
    }


def load_or_create_cohort(
    args: argparse.Namespace, target_map: dict[str, list[str]]
) -> list[dict[str, Any]]:
    cohort_path = args.output_dir / "selected_queries.json"
    expected_signature = cohort_signature(args)
    if cohort_path.is_file() and not args.regenerate_cohort:
        payload = load_json(cohort_path)
        if payload.get("metadata") != expected_signature:
            raise RuntimeError(
                f"Existing cohort metadata does not match this run: {cohort_path}. "
                "Use --regenerate-cohort to replace it."
            )
        queries = payload.get("queries", [])
        if len(queries) != args.num_samples:
            raise RuntimeError(f"Invalid saved cohort size in {cohort_path}")
        return queries

    split_records = deduplicate_split_rows(load_json(args.split_file))
    eligible = [
        record
        for record in split_records
        if len(record["triplets"]) >= args.min_triplets
        and record["query_id"] in target_map
    ]
    selected = stratified_sample(eligible, args.num_samples, args.sample_seed)
    for record in selected:
        record["targets"] = target_map[record["query_id"]]
    write_json(
        cohort_path,
        {
            "metadata": expected_signature,
            "eligible_queries": len(eligible),
            "queries": selected,
        },
    )
    return selected


def validate_cohort_against_gallery(
    cohort: Sequence[dict[str, Any]], gallery_image_ids: Sequence[str]
) -> None:
    gallery_set = set(gallery_image_ids)
    missing_queries = sorted(
        record["query_id"] for record in cohort if record["query_id"] not in gallery_set
    )
    missing_targets = sorted(
        {
            target
            for record in cohort
            for target in record["targets"]
            if target not in gallery_set
        }
    )
    if missing_queries:
        raise RuntimeError(f"Query images missing from gallery: {missing_queries[:10]}")
    if missing_targets:
        raise RuntimeError(f"Target images missing from gallery: {missing_targets[:10]}")
    self_relevant = sorted(
        record["query_id"]
        for record in cohort
        if record["query_id"] in set(record["targets"])
    )
    if self_relevant:
        raise RuntimeError(
            f"Query images unexpectedly appear in their own target sets: {self_relevant[:10]}"
        )


def build_iresg_model(checkpoint_path: Path, device: torch.device):
    from Controller.IRESGController.model.model_v2 import build

    print("Building the project IRESG model...")
    model, _ = build(
        hidden_dim,
        lr_backbone,
        masks,
        backbone,
        dilation,
        nhead,
        nlayer,
        d_ffn,
        dropout,
        random_erasing_prob,
        activation,
        pre_train,
    )
    print(f"Loading checkpoint with strict=True: {checkpoint_path}")
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True, mmap=True
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    del checkpoint
    model.to(device)
    model.eval()
    return model


def gallery_cache_metadata(
    args: argparse.Namespace, gallery_image_ids: Sequence[str]
) -> dict[str, Any]:
    checkpoint_stat = args.checkpoint.stat()
    return {
        "protocol_version": PROTOCOL_VERSION,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_size": checkpoint_stat.st_size,
        "checkpoint_mtime_ns": checkpoint_stat.st_mtime_ns,
        "image_root": str(args.image_root.resolve()),
        "image_count": len(gallery_image_ids),
        "embedding_dim": hidden_dim,
        "normalized": True,
        "amp": args.amp,
        "transform": "IRESG make_coco_transforms(val)",
    }


def load_cached_gallery(
    cache_dir: Path, expected_metadata: dict[str, Any]
) -> tuple[Any, list[str]] | None:
    import faiss

    metadata_path = cache_dir / "gallery_metadata.json"
    ids_path = cache_dir / "gallery_image_ids.json"
    index_path = cache_dir / "gallery.index"
    embeddings_path = cache_dir / "gallery_embeddings.npy"
    if not all(path.is_file() for path in (metadata_path, ids_path, index_path, embeddings_path)):
        return None
    if load_json(metadata_path) != expected_metadata:
        return None
    image_ids = list(map(str, load_json(ids_path)))
    index = faiss.read_index(str(index_path))
    if index.ntotal != len(image_ids) or index.d != hidden_dim:
        return None
    return index, image_ids


def build_or_load_gallery(
    args: argparse.Namespace,
    model,
    device: torch.device,
    gallery_image_ids: Sequence[str],
):
    import faiss

    cache_dir = args.cache_dir or (args.output_dir / "gallery_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata = gallery_cache_metadata(args, gallery_image_ids)
    if not args.rebuild_gallery:
        cached = load_cached_gallery(cache_dir, metadata)
        if cached is not None:
            print(f"Loaded fixed FAISS gallery from {cache_dir}")
            return cached

    dataset = GalleryDataset(args.image_root, gallery_image_ids)
    loader = DataLoader(
        dataset,
        batch_size=args.gallery_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=gallery_collate,
        persistent_workers=args.num_workers > 0,
    )
    embeddings = np.empty((len(dataset), hidden_dim), dtype=np.float32)
    offset = 0
    started = time.time()
    print(f"Encoding full gallery: {len(dataset):,} images")
    with torch.inference_mode():
        for batch_number, (_, image_tensors) in enumerate(loader, start=1):
            image_tensors = [tensor.to(device, non_blocking=True) for tensor in image_tensors]
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=args.amp and device.type == "cuda",
            ):
                z_image, _, _ = model.models.vision_encoder(image_tensors)
                z_image = model.models.proj(z_image[:, 0])
            z_image = F.normalize(z_image.float(), p=2, dim=-1)
            batch_embeddings = z_image.cpu().numpy().astype(np.float32, copy=False)
            embeddings[offset : offset + len(batch_embeddings)] = batch_embeddings
            offset += len(batch_embeddings)
            if batch_number % 100 == 0 or offset == len(dataset):
                elapsed = max(time.time() - started, 1e-6)
                print(
                    f"  gallery {offset:,}/{len(dataset):,} "
                    f"({offset / elapsed:.2f} images/s)"
                )

    if offset != len(dataset):
        raise RuntimeError("Gallery encoding ended before all images were processed")
    index = faiss.IndexFlatIP(hidden_dim)
    index.add(embeddings)
    np.save(cache_dir / "gallery_embeddings.npy", embeddings)
    write_json(cache_dir / "gallery_image_ids.json", list(gallery_image_ids))
    write_json(cache_dir / "gallery_metadata.json", metadata)
    faiss.write_index(index, str(cache_dir / "gallery.index"))
    print(f"Saved fixed gallery cache to {cache_dir}")
    return index, list(gallery_image_ids)


def encode_graph(triplets: Sequence[str], tokenizer) -> dict[str, torch.Tensor]:
    if len(triplets) > max_triplet:
        raise ValueError(
            f"Graph has {len(triplets)} triplets, above max_triplet={max_triplet}"
        )
    if triplets:
        encoded = tokenizer(
            list(triplets),
            padding="max_length",
            truncation=True,
            max_length=max_lenght,
            return_tensors="pt",
        )
        trip_ids = encoded["input_ids"]
        trip_mask = encoded["attention_mask"]
    else:
        trip_ids = torch.zeros((0, max_lenght), dtype=torch.long)
        trip_mask = torch.zeros((0, max_lenght), dtype=torch.long)

    padding = max_triplet - trip_ids.size(0)
    if padding:
        trip_ids = torch.cat(
            [trip_ids, torch.zeros((padding, max_lenght), dtype=torch.long)], dim=0
        )
        trip_mask = torch.cat(
            [trip_mask, torch.zeros((padding, max_lenght), dtype=torch.long)], dim=0
        )
    return {"trip_ids": trip_ids, "trip_mask": trip_mask}


def make_progressive_variants(
    record: dict[str, Any],
    removal_seeds: Sequence[int],
    remove_count: int,
    tokenizer,
) -> list[dict[str, Any]]:
    triplets = record["triplets"]
    if len(triplets) < remove_count:
        raise ValueError(f"Query {record['query_id']} has too few triplets")

    variants: list[dict[str, Any]] = []
    for seed in removal_seeds:
        rng = random.Random(f"{seed}:{record['query_id']}")
        removed_indices = rng.sample(range(len(triplets)), remove_count)
        removed_triplets = [triplets[index] for index in removed_indices]
        for stage in range(remove_count + 1):
            restored = set(removed_indices[:stage])
            active_triplets = [
                triplet
                for index, triplet in enumerate(triplets)
                if index not in removed_indices or index in restored
            ]
            variants.append(
                {
                    "seed": seed,
                    "stage": stage,
                    "label": f"G{stage}",
                    "removed_indices": removed_indices,
                    "removed_triplets": removed_triplets,
                    "active_triplets": active_triplets,
                    "encoded": encode_graph(active_triplets, tokenizer),
                }
            )
    return variants


def encode_query_variants(
    model,
    device: torch.device,
    query_tensor: torch.Tensor,
    variants: Sequence[dict[str, Any]],
    amp: bool,
) -> np.ndarray:
    graph_batch = [
        {key: value.to(device) for key, value in variant["encoded"].items()}
        for variant in variants
    ]
    query_tensor = query_tensor.unsqueeze(0).to(device)
    with torch.inference_mode():
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp and device.type == "cuda",
        ):
            z_image, image_mask, _ = model.models.vision_encoder(query_tensor)
            z_graph, _ = model.models.graph_encoder_o(graph_batch)
            batch_size = len(graph_batch)
            z_image = z_image.expand(batch_size, -1, -1)
            image_mask = image_mask.expand(batch_size, -1)
            z_cross, _ = model.models.attn_graph_o(
                query=z_graph,
                key=z_image,
                value=z_image,
                key_padding_mask=image_mask,
            )
            z_query = model.models.proj(z_cross[:, 0])
        z_query = F.normalize(z_query.float(), p=2, dim=-1)
    return z_query.cpu().numpy().astype(np.float32, copy=False)


def remove_self_matches(
    indices: np.ndarray,
    gallery_image_ids: Sequence[str],
    query_id: str,
    required_count: int,
) -> list[list[str]]:
    rankings: list[list[str]] = []
    for row in indices:
        ranking = [gallery_image_ids[index] for index in row if gallery_image_ids[index] != query_id]
        if len(ranking) < required_count:
            raise RuntimeError("FAISS returned too few candidates after self-match removal")
        rankings.append(ranking[:required_count])
    return rankings


def compute_metrics(
    ranking: Sequence[str], targets: Sequence[str], ks: Sequence[int]
) -> dict[str, float]:
    target_set = set(targets)
    result: dict[str, float] = {}
    for k in ks:
        top_k = ranking[:k]
        relevance = [1.0 if image_id in target_set else 0.0 for image_id in top_k]
        result[f"hit@{k}"] = float(any(relevance))
        dcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(relevance, start=1))
        ideal_hits = min(len(target_set), k)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        result[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    return result


def summarize_results(
    values: dict[tuple[int, int], dict[str, list[float]]],
    removal_seeds: Sequence[int],
    stage_count: int,
    metric_names: Sequence[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    per_seed: list[dict[str, Any]] = []
    for seed in removal_seeds:
        for stage in range(stage_count):
            row: dict[str, Any] = {"seed": seed, "stage": stage, "graph": f"G{stage}"}
            for metric in metric_names:
                samples = values[(seed, stage)][metric]
                row[metric] = statistics.fmean(samples)
                row["queries"] = len(samples)
            per_seed.append(row)

    overall: list[dict[str, Any]] = []
    for stage in range(stage_count):
        row = {"stage": stage, "graph": f"G{stage}"}
        stage_rows = [item for item in per_seed if item["stage"] == stage]
        for metric in metric_names:
            seed_means = [item[metric] for item in stage_rows]
            row[f"{metric}_mean"] = statistics.fmean(seed_means)
            row[f"{metric}_std"] = statistics.pstdev(seed_means)
        overall.append(row)
    return per_seed, overall


def write_summary_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: Sequence[dict[str, Any]], ks: Sequence[int]) -> None:
    metrics = [f"hit@{k}" for k in ks] + [f"ndcg@{k}" for k in ks]
    header = ["Graph"] + metrics
    print("\n" + " | ".join(header))
    print(" | ".join(["---"] * len(header)))
    for row in rows:
        cells = [row["graph"]]
        for metric in metrics:
            cells.append(
                f"{row[f'{metric}_mean']:.5f} +/- {row[f'{metric}_std']:.5f}"
            )
        print(" | ".join(cells))


def main() -> None:
    args = parse_args()
    args.image_root = args.image_root.resolve()
    args.split_file = args.split_file.resolve()
    args.target_file = args.target_file.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.cache_dir is not None:
        args.cache_dir = args.cache_dir.resolve()

    if args.remove_count != 3:
        print(f"Note: remove-count={args.remove_count} creates G0-G{args.remove_count}.")
    if args.min_triplets < args.remove_count + 1:
        raise ValueError(
            "min-triplets must be at least remove-count + 1 so G0 is not empty"
        )
    if not args.ks or min(args.ks) <= 0:
        raise ValueError("All K values must be positive")
    args.ks = sorted(set(args.ks))
    args.removal_seeds = list(dict.fromkeys(args.removal_seeds))

    require_file(args.split_file, "Evaluation split")
    require_file(args.target_file, "Target annotation")
    require_file(args.checkpoint, "IRESG checkpoint")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    gallery_image_ids, excluded_gallery_images = collect_gallery_image_ids(
        args.image_root
    )
    excluded_gallery_path = args.output_dir / "excluded_gallery_images.json"
    write_json(excluded_gallery_path, excluded_gallery_images)
    target_map = load_target_map(args.target_file)
    cohort = load_or_create_cohort(args, target_map)
    validate_cohort_against_gallery(cohort, gallery_image_ids)
    distribution: dict[int, int] = defaultdict(int)
    for record in cohort:
        distribution[len(record["triplets"])] += 1
    discovered_gallery_count = len(gallery_image_ids) + len(excluded_gallery_images)
    print(
        f"Gallery images: {len(gallery_image_ids):,} usable / "
        f"{discovered_gallery_count:,} discovered"
    )
    if excluded_gallery_images:
        print(
            f"Excluded {len(excluded_gallery_images):,} empty image files; "
            f"manifest: {excluded_gallery_path}"
        )
    print(f"Selected unique queries: {len(cohort):,}")
    print(f"Cohort triplet distribution: {dict(sorted(distribution.items()))}")
    if args.dry_run:
        print(f"Dry run complete. Cohort: {args.output_dir / 'selected_queries.json'}")
        return

    from transformers import BertTokenizer

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    model = build_iresg_model(args.checkpoint, device)
    index, indexed_image_ids = build_or_load_gallery(
        args, model, device, gallery_image_ids
    )
    if indexed_image_ids != gallery_image_ids:
        raise RuntimeError("Cached gallery image ordering does not match the current gallery")

    tokenizer = BertTokenizer.from_pretrained(pre_train)
    query_transform = make_evaluation_transform()
    max_k = max(args.ks)
    search_k = min(index.ntotal, max_k + 1)
    metric_names = [f"hit@{k}" for k in args.ks] + [f"ndcg@{k}" for k in args.ks]
    aggregate: dict[tuple[int, int], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    per_query_path = args.output_dir / "per_query_results.jsonl"
    started = time.time()

    with per_query_path.open("w", encoding="utf-8") as output:
        for query_number, record in enumerate(cohort, start=1):
            query_path = args.image_root / record["query_id"]
            with Image.open(query_path) as image:
                query_image = image.convert("RGB")
                query_tensor, _ = query_transform(query_image, target=None)

            variants = make_progressive_variants(
                record, args.removal_seeds, args.remove_count, tokenizer
            )
            query_embeddings = encode_query_variants(
                model, device, query_tensor, variants, args.amp
            )
            _, neighbor_indices = index.search(query_embeddings, search_k)
            rankings = remove_self_matches(
                neighbor_indices, indexed_image_ids, record["query_id"], max_k
            )

            for variant, ranking in zip(variants, rankings):
                metrics = compute_metrics(ranking, record["targets"], args.ks)
                key = (variant["seed"], variant["stage"])
                for metric, value in metrics.items():
                    aggregate[key][metric].append(value)
                output.write(
                    json.dumps(
                        {
                            "query_id": record["query_id"],
                            "targets": record["targets"],
                            "seed": variant["seed"],
                            "stage": variant["stage"],
                            "graph": variant["label"],
                            "removed_indices": variant["removed_indices"],
                            "removed_triplets": variant["removed_triplets"],
                            "active_triplet_count": len(variant["active_triplets"]),
                            "metrics": metrics,
                            "ranking": ranking,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            if query_number % 10 == 0 or query_number == len(cohort):
                elapsed = max(time.time() - started, 1e-6)
                print(
                    f"  queries {query_number}/{len(cohort)} "
                    f"({query_number / elapsed:.2f} queries/s)"
                )

    per_seed, overall = summarize_results(
        aggregate,
        args.removal_seeds,
        args.remove_count + 1,
        metric_names,
    )
    metadata = {
        "protocol_version": PROTOCOL_VERSION,
        "model": "project IRESG model_v2",
        "checkpoint": str(args.checkpoint),
        "gallery_images": len(indexed_image_ids),
        "gallery_images_discovered": discovered_gallery_count,
        "gallery_images_excluded": len(excluded_gallery_images),
        "excluded_gallery_manifest": str(excluded_gallery_path),
        "queries": len(cohort),
        "sample_seed": args.sample_seed,
        "removal_seeds": args.removal_seeds,
        "remove_count": args.remove_count,
        "ks": args.ks,
        "self_match_removed": True,
        "multi_ground_truth": True,
        "elapsed_seconds_excluding_gallery": time.time() - started,
    }
    write_json(
        args.output_dir / "progressive_results.json",
        {"metadata": metadata, "per_seed": per_seed, "overall": overall},
    )
    write_summary_csv(args.output_dir / "progressive_results.csv", overall)
    print_summary(overall, args.ks)
    print(f"\nResults saved to {args.output_dir}")


if __name__ == "__main__":
    main()
