"""Evaluate controlled non-oracle scene-graph editing operations on IRESG.

This implements ``IJMIR_editing_operations_protocol.md`` with four operations:
object-label replacement, relationship-label replacement, addition of a missing
triplet, and removal of an injected distractor.  Every corrective edit restores
the exact query-side ground-truth graph.  The edit plan is materialized before
the model or retrieval index is loaded, so edit selection cannot depend on
retrieval outcomes.

Run from the repository root:

    python Controller/IRESGController/experiments/evaluate_editing_operations.py --dry-run
    python Controller/IRESGController/experiments/evaluate_editing_operations.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence
from zipfile import ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# The project already has bert-base-uncased cached locally. Avoid long network
# retries on experiment machines with restricted outbound access.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from config import Checkpoint, ConfigData
from Controller.IRESGController.config_run import max_lenght, max_triplet, pre_train
from Controller.IRESGController.experiments import evaluate_progressive_graph as base


PROTOCOL_VERSION = 1
VOCABULARY_VERSION = 1
OPERATIONS = (
    "object_replace",
    "relation_replace",
    "addition",
    "removal",
)
OPERATION_LABELS = {
    "object_replace": "Object-label replacement",
    "relation_replace": "Relationship-label replacement",
    "addition": "Addition",
    "removal": "Removal",
}
PREDICATE_PATTERN = re.compile(
    rb'"predicate"\s*:\s*"((?:\\.|[^"\\])*)"'
)


def parse_args() -> argparse.Namespace:
    vg_root = Path(ConfigData.root) / "VisualGenome"
    progressive_output = (
        PROJECT_ROOT / "workdirs" / "iresg_progressive_graph_full_gallery"
    )
    output_dir = PROJECT_ROOT / "workdirs" / "iresg_editing_operations"
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate object replacement, relation replacement, addition, and "
            "removal under the controlled non-oracle IRESG protocol."
        )
    )
    parser.add_argument("--image-root", type=Path, default=vg_root / "VG_100K")
    parser.add_argument("--target-file", type=Path, default=vg_root / "Target.json")
    parser.add_argument(
        "--vocabulary-annotation", type=Path, default=vg_root / "Rev_v2.json"
    )
    parser.add_argument(
        "--scene-graphs-zip",
        type=Path,
        default=vg_root / "Annotations" / "scene_graphs.json.zip",
    )
    parser.add_argument(
        "--cohort-file", type=Path, default=progressive_output / "selected_queries.json"
    )
    parser.add_argument("--checkpoint", type=Path, default=Path(Checkpoint.ckpt_IRESG))
    parser.add_argument(
        "--cache-dir", type=Path, default=progressive_output / "gallery_cache"
    )
    parser.add_argument("--output-dir", type=Path, default=output_dir)
    parser.add_argument("--edit-seed", type=int, default=42)
    parser.add_argument("--expected-queries", type=int, default=200)
    parser.add_argument("--gallery-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use CUDA float16 autocast for query encoding only.",
    )
    parser.add_argument(
        "--rebuild-gallery",
        action="store_true",
        help="Rebuild the fixed FP32 gallery instead of using its cache.",
    )
    parser.add_argument(
        "--regenerate-vocabulary",
        action="store_true",
        help="Rebuild editing_vocabulary.json from the VG annotations.",
    )
    parser.add_argument(
        "--regenerate-plan",
        action="store_true",
        help="Replace the frozen non-oracle editing_plan.json.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build/validate vocab and edit plan without loading model or FAISS.",
    )
    return parser.parse_args()


def normalize_text(value: str) -> str:
    return " ".join(str(value).strip().lower().split())


def canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def file_signature(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def load_cohort(path: Path, expected_queries: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = base.load_json(path)
    if not isinstance(payload, dict) or not isinstance(payload.get("queries"), list):
        raise ValueError(f"Invalid cohort file: {path}")
    queries = payload["queries"]
    if len(queries) != expected_queries:
        raise RuntimeError(
            f"Expected {expected_queries} fixed queries, found {len(queries)} in {path}"
        )
    query_ids = [str(row["query_id"]) for row in queries]
    if len(query_ids) != len(set(query_ids)):
        raise RuntimeError("The fixed cohort contains duplicate query IDs")
    return payload, queries


def load_target_details(path: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row_number, row in enumerate(base.load_json(path)):
        try:
            query_id = str(row["image_query"])
            targets = list(dict.fromkeys(map(str, row["target"])))
            scores = [float(value) for value in row.get("score", [])]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid Target.json row {row_number}") from exc
        if not targets:
            raise ValueError(f"Target.json row {row_number} has no target")
        detail = {
            "primary_target": targets[0],
            "relevance_targets": targets[:5],
            "jaccard_scores": scores[:5],
        }
        previous = result.get(query_id)
        if previous is not None and previous != detail:
            raise ValueError(f"Conflicting target definitions for query {query_id}")
        result[query_id] = detail
    return result


def extract_official_relation_labels(scene_graphs_zip: Path) -> set[str]:
    """Stream official VG predicates without materializing the 739 MB JSON."""
    relations: set[str] = set()
    carry = b""
    with ZipFile(scene_graphs_zip) as archive:
        names = archive.namelist()
        if "scene_graphs.json" not in names:
            raise RuntimeError(
                f"scene_graphs.json is missing from archive {scene_graphs_zip}"
            )
        with archive.open("scene_graphs.json") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                data = carry + chunk
                for match in PREDICATE_PATTERN.finditer(data):
                    try:
                        relation = json.loads(b'"' + match.group(1) + b'"')
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                    relation = normalize_text(relation)
                    if relation:
                        relations.add(relation)
                # Re-scan this small overlap on the next iteration. Set semantics
                # make duplicates harmless while preserving boundary matches.
                carry = data[-1024:]
    if not relations:
        raise RuntimeError("No relation labels were extracted from scene_graphs.json")
    return relations


def parse_triplet(
    triplet: str, ordered_relations: Sequence[str]
) -> tuple[str, str, str] | None:
    normalized = normalize_text(triplet)
    for relation in ordered_relations:
        marker = f" {relation} "
        offset = normalized.find(marker)
        if offset <= 0:
            continue
        subject = normalized[:offset].strip()
        object_label = normalized[offset + len(marker) :].strip()
        if subject and object_label:
            return subject, relation, object_label
    return None


def vocabulary_signature(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "vocabulary_version": VOCABULARY_VERSION,
        "annotation": file_signature(args.vocabulary_annotation),
        "scene_graphs_zip": file_signature(args.scene_graphs_zip),
        "normalization": "lowercase_and_collapse_whitespace",
        "parser": "longest_official_relation_match",
    }


def build_or_load_vocabulary(args: argparse.Namespace) -> dict[str, Any]:
    cache_path = args.output_dir / "editing_vocabulary.json"
    expected_signature = vocabulary_signature(args)
    if cache_path.is_file() and not args.regenerate_vocabulary:
        cached = base.load_json(cache_path)
        if cached.get("metadata") == expected_signature:
            print(f"Loaded fixed editing vocabulary from {cache_path}")
            return cached

    print("Building fixed object/relation vocabulary from VG annotations...")
    official_relations = extract_official_relation_labels(args.scene_graphs_zip)
    ordered_relations = sorted(
        official_relations,
        key=lambda value: (-len(value.split()), -len(value), value),
    )
    rows = base.load_json(args.vocabulary_annotation)
    triplets = sorted(
        {
            normalize_text(triplet)
            for row in rows
            for side in ("qe", "rev")
            for triplet in row[side]["trip"]
        }
    )
    parsed: dict[str, list[str]] = {}
    failed: list[str] = []
    object_labels: set[str] = set()
    relation_labels: set[str] = set()
    for triplet in triplets:
        parts = parse_triplet(triplet, ordered_relations)
        if parts is None:
            failed.append(triplet)
            continue
        subject, relation, object_label = parts
        parsed[triplet] = [subject, relation, object_label]
        object_labels.update((subject, object_label))
        relation_labels.add(relation)
    if failed:
        raise RuntimeError(
            f"Could not parse {len(failed)} IRESG triplets; examples: {failed[:20]}"
        )
    vocabulary = {
        "metadata": expected_signature,
        "object_labels": sorted(object_labels),
        "relation_labels": sorted(relation_labels),
        "triplet_parts": parsed,
    }
    base.write_json(cache_path, vocabulary)
    print(
        f"Saved vocabulary: {len(object_labels):,} objects, "
        f"{len(relation_labels):,} relations, {len(parsed):,} parsed triplets"
    )
    return vocabulary


def format_triplet(subject: str, relation: str, object_label: str) -> str:
    return f"{subject} {relation} {object_label}"


def choose_non_duplicate(
    candidates: Sequence[str],
    original: str,
    build_triplet,
    gt_set: set[str],
    rng: random.Random,
) -> tuple[str, str]:
    choices = [
        label
        for label in candidates
        if label != original and build_triplet(label) not in gt_set
    ]
    if not choices:
        raise RuntimeError(f"No valid replacement candidate for label {original!r}")
    replacement = rng.choice(choices)
    return replacement, build_triplet(replacement)


def construct_operation(
    gt_graph: Sequence[str],
    operation: str,
    object_labels: Sequence[str],
    relation_labels: Sequence[str],
    triplet_parts: dict[str, Sequence[str]],
    edit_seed: int,
    query_id: str,
) -> dict[str, Any]:
    """Construct an edit from query graph + fixed vocab only (no target input)."""
    gt = [normalize_text(value) for value in gt_graph]
    gt_set = set(gt)
    rng = random.Random(f"{edit_seed}:{query_id}:{operation}")
    selected_index = rng.randrange(len(gt))
    selected_triplet = gt[selected_index]
    if selected_triplet not in triplet_parts:
        raise RuntimeError(f"Triplet missing from fixed vocabulary: {selected_triplet}")
    subject, relation, object_label = triplet_parts[selected_triplet]
    before = list(gt)
    edit_info: dict[str, Any] = {
        "selected_index": selected_index,
        "original_triplet": selected_triplet,
    }

    if operation == "object_replace":
        preferred_side = rng.choice(("subject", "object"))
        sides = (preferred_side, "object" if preferred_side == "subject" else "subject")
        replacement = None
        corrupted_triplet = None
        selected_side = None
        for side in sides:
            if side == "subject":
                build = lambda label: format_triplet(label, relation, object_label)
                original_label = subject
            else:
                build = lambda label: format_triplet(subject, relation, label)
                original_label = object_label
            try:
                replacement, corrupted_triplet = choose_non_duplicate(
                    object_labels, original_label, build, gt_set, rng
                )
                selected_side = side
                break
            except RuntimeError:
                continue
        if corrupted_triplet is None or replacement is None or selected_side is None:
            raise RuntimeError(f"Unable to corrupt an object in query {query_id}")
        before[selected_index] = corrupted_triplet
        edit_info.update(
            {
                "side": selected_side,
                "original_label": subject if selected_side == "subject" else object_label,
                "replacement_label": replacement,
                "corrupted_triplet": corrupted_triplet,
            }
        )

    elif operation == "relation_replace":
        replacement, corrupted_triplet = choose_non_duplicate(
            relation_labels,
            relation,
            lambda label: format_triplet(subject, label, object_label),
            gt_set,
            rng,
        )
        before[selected_index] = corrupted_triplet
        edit_info.update(
            {
                "original_label": relation,
                "replacement_label": replacement,
                "corrupted_triplet": corrupted_triplet,
            }
        )

    elif operation == "addition":
        del before[selected_index]
        edit_info["missing_triplet"] = selected_triplet

    elif operation == "removal":
        replacement, distractor = choose_non_duplicate(
            relation_labels,
            relation,
            lambda label: format_triplet(subject, label, object_label),
            gt_set,
            rng,
        )
        before.append(distractor)
        edit_info.update(
            {
                "original_label": relation,
                "distractor_relation": replacement,
                "distractor_triplet": distractor,
            }
        )
    else:
        raise ValueError(f"Unknown editing operation: {operation}")

    after = list(gt)
    if after != gt:
        raise AssertionError("Corrective edit did not restore the ordered GT graph")
    if operation == "addition" and len(before) != len(gt) - 1:
        raise AssertionError("Addition corruption must remove exactly one triplet")
    if operation == "removal" and len(before) != len(gt) + 1:
        raise AssertionError("Removal corruption must add exactly one distractor")
    if operation in ("object_replace", "relation_replace") and len(before) != len(gt):
        raise AssertionError("Replacement must preserve graph length")
    if before == gt:
        raise AssertionError(f"{operation} did not change query {query_id}")
    return {
        "operation": operation,
        "before_graph": before,
        "after_graph": after,
        "edit_info": edit_info,
    }


def plan_signature(
    args: argparse.Namespace,
    cohort_payload: dict[str, Any],
    vocabulary: dict[str, Any],
) -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "cohort_file": str(args.cohort_file.resolve()),
        "cohort_sha256": canonical_hash(cohort_payload),
        "target_file": file_signature(args.target_file),
        "vocabulary_sha256": canonical_hash(vocabulary),
        "edit_seed": args.edit_seed,
        "operations": list(OPERATIONS),
        "primary_target_rule": "first/highest-Jaccard target in Target.json",
        "relevance_rule": "first five targets in Target.json",
    }


def build_or_load_edit_plan(
    args: argparse.Namespace,
    cohort_payload: dict[str, Any],
    queries: Sequence[dict[str, Any]],
    target_details: dict[str, dict[str, Any]],
    vocabulary: dict[str, Any],
) -> list[dict[str, Any]]:
    plan_path = args.output_dir / "editing_plan.json"
    expected_signature = plan_signature(args, cohort_payload, vocabulary)
    if plan_path.is_file() and not args.regenerate_plan:
        payload = base.load_json(plan_path)
        if payload.get("metadata") != expected_signature:
            raise RuntimeError(
                f"Existing edit plan does not match this run: {plan_path}. "
                "Use --regenerate-plan to replace it."
            )
        plan = payload.get("queries", [])
        if len(plan) != args.expected_queries:
            raise RuntimeError("Saved edit plan has the wrong query count")
        print(f"Loaded frozen non-oracle edit plan from {plan_path}")
        return plan

    object_labels = vocabulary["object_labels"]
    relation_labels = vocabulary["relation_labels"]
    triplet_parts = vocabulary["triplet_parts"]
    plan: list[dict[str, Any]] = []
    for record in queries:
        query_id = str(record["query_id"])
        if query_id not in target_details:
            raise RuntimeError(f"Target.json has no relevance definition for {query_id}")
        gt_graph = [normalize_text(value) for value in record["triplets"]]
        operations = [
            construct_operation(
                gt_graph,
                operation,
                object_labels,
                relation_labels,
                triplet_parts,
                args.edit_seed,
                query_id,
            )
            for operation in OPERATIONS
        ]
        plan.append(
            {
                "query_id": query_id,
                "gt_graph": gt_graph,
                **target_details[query_id],
                "operations": operations,
            }
        )
    base.write_json(plan_path, {"metadata": expected_signature, "queries": plan})
    print(f"Saved frozen non-oracle edit plan to {plan_path}")
    return plan


def validate_plan(plan: Sequence[dict[str, Any]]) -> None:
    for record in plan:
        gt = record["gt_graph"]
        if len(record["relevance_targets"]) > 5:
            raise AssertionError("nDCG relevance set exceeds five targets")
        if record["primary_target"] != record["relevance_targets"][0]:
            raise AssertionError("Primary target must be the top Jaccard target")
        if [item["operation"] for item in record["operations"]] != list(OPERATIONS):
            raise AssertionError("Editing operations are missing or out of order")
        for item in record["operations"]:
            if item["after_graph"] != gt:
                raise AssertionError(
                    f"After graph differs from GT for {record['query_id']} / "
                    f"{item['operation']}"
                )


def encode_graph_variable(triplets: Sequence[str], tokenizer) -> dict[str, torch.Tensor]:
    """Encode N triplets, allowing Removal to create N=max_triplet+1."""
    if not triplets:
        raise ValueError("Editing protocol does not allow an empty graph")
    encoded = tokenizer(
        list(triplets),
        padding="max_length",
        truncation=True,
        max_length=max_lenght,
        return_tensors="pt",
    )
    trip_ids = encoded["input_ids"]
    trip_mask = encoded["attention_mask"]
    padded_triplet_count = max(max_triplet, len(triplets))
    padding = padded_triplet_count - len(triplets)
    if padding:
        trip_ids = torch.cat(
            [trip_ids, torch.zeros((padding, max_lenght), dtype=torch.long)], dim=0
        )
        trip_mask = torch.cat(
            [trip_mask, torch.zeros((padding, max_lenght), dtype=torch.long)], dim=0
        )
    return {"trip_ids": trip_ids, "trip_mask": trip_mask}


def encode_query_graphs(
    model,
    device: torch.device,
    query_tensor: torch.Tensor,
    graphs: Sequence[Sequence[str]],
    tokenizer,
    amp: bool,
) -> np.ndarray:
    # Graph tensors in a single batch must share N. Encode length groups and
    # restore original order because Removal may contain 11 instead of 10 tokens.
    by_length: dict[int, list[int]] = defaultdict(list)
    for index, graph in enumerate(graphs):
        by_length[max(max_triplet, len(graph))].append(index)
    embeddings = np.empty((len(graphs), base.hidden_dim), dtype=np.float32)
    for indices in by_length.values():
        variants = [
            {"encoded": encode_graph_variable(graphs[index], tokenizer)}
            for index in indices
        ]
        group_embeddings = base.encode_query_variants(
            model, device, query_tensor, variants, amp
        )
        for index, embedding in zip(indices, group_embeddings):
            embeddings[index] = embedding
    return embeddings


def load_or_build_fixed_gallery(
    args: argparse.Namespace,
    model,
    device: torch.device,
    gallery_image_ids: Sequence[str],
):
    # Gallery is deliberately FP32 and independent of query-side AMP.
    gallery_args = argparse.Namespace(**vars(args))
    gallery_args.amp = False
    return base.build_or_load_gallery(
        gallery_args, model, device, gallery_image_ids
    )


def ranking_metrics(
    neighbor_indices: Sequence[int],
    gallery_image_ids: Sequence[str],
    query_id: str,
    primary_target: str,
    relevance_targets: Sequence[str],
    target_rank: int,
) -> dict[str, Any]:
    ranking = [
        gallery_image_ids[int(index)]
        for index in neighbor_indices
        if gallery_image_ids[int(index)] != query_id
    ]
    top10 = ranking[:10]
    relevance_set = set(relevance_targets)
    relevance = [1.0 if image_id in relevance_set else 0.0 for image_id in top10]
    dcg = sum(
        value / math.log2(rank + 1)
        for rank, value in enumerate(relevance, start=1)
    )
    ideal_hits = min(len(relevance_set), 10)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return {
        "hit10": float(primary_target in top10),
        "ndcg10": dcg / idcg if idcg else 0.0,
        "target_rank": target_rank,
        "top10": top10,
    }


def retrieve_metrics(
    index,
    query_embeddings: np.ndarray,
    gallery_image_ids: Sequence[str],
    gallery_id_to_index: dict[str, int],
    query_id: str,
    primary_target: str,
    relevance_targets: Sequence[str],
) -> list[dict[str, Any]]:
    """Return top-10 metrics and exact target ranks from the fixed FAISS index.

    Rank is the competition rank: one plus the number of non-self gallery items
    whose inner-product score is strictly greater than the primary target score.
    ``range_search`` avoids sorting all 108k gallery items for every variant.
    """
    search_k = min(index.ntotal, 11)
    _, top_indices = index.search(query_embeddings, search_k)
    target_index = gallery_id_to_index[primary_target]
    query_index = gallery_id_to_index[query_id]
    target_embedding = index.reconstruct(target_index)
    results: list[dict[str, Any]] = []
    for embedding, candidates in zip(query_embeddings, top_indices):
        target_score = np.float32(np.dot(embedding, target_embedding))
        strict_threshold = float(np.nextafter(target_score, np.float32(np.inf)))
        limits, _, labels = index.range_search(
            embedding.reshape(1, -1), strict_threshold
        )
        above_target = labels[int(limits[0]) : int(limits[1])]
        rank = 1 + int(
            np.count_nonzero(
                (above_target != query_index) & (above_target != target_index)
            )
        )
        results.append(
            ranking_metrics(
                candidates,
                gallery_image_ids,
                query_id,
                primary_target,
                relevance_targets,
                rank,
            )
        )
    return results


def summarize(per_query_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_query_rows:
        grouped[row["operation"]].append(row)
    summary: list[dict[str, Any]] = []
    for operation in OPERATIONS:
        rows = grouped[operation]
        if not rows:
            raise RuntimeError(f"No results were recorded for {operation}")
        before_ranks = [row["rank_before"] for row in rows]
        after_ranks = [row["rank_after"] for row in rows]
        improved = sum(after < before for before, after in zip(before_ranks, after_ranks))
        unchanged = sum(after == before for before, after in zip(before_ranks, after_ranks))
        degraded = sum(after > before for before, after in zip(before_ranks, after_ranks))
        row = {
            "operation": operation,
            "label": OPERATION_LABELS[operation],
            "queries": len(rows),
            "hit10_before": statistics.fmean(item["hit10_before"] for item in rows),
            "hit10_after": statistics.fmean(item["hit10_after"] for item in rows),
            "ndcg10_before": statistics.fmean(item["ndcg10_before"] for item in rows),
            "ndcg10_after": statistics.fmean(item["ndcg10_after"] for item in rows),
            "mean_rank_before": statistics.fmean(before_ranks),
            "mean_rank_after": statistics.fmean(after_ranks),
            "median_rank_before": statistics.median(before_ranks),
            "median_rank_after": statistics.median(after_ranks),
            "improved": improved,
            "unchanged": unchanged,
            "degraded": degraded,
            "improvement_rate": improved / len(rows),
        }
        row["delta_hit10"] = row["hit10_after"] - row["hit10_before"]
        row["delta_ndcg10"] = row["ndcg10_after"] - row["ndcg10_before"]
        summary.append(row)
    return summary


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: Sequence[dict[str, Any]]) -> None:
    print(
        "\nOperation | Hit@10 Before | Hit@10 After | nDCG@10 Before | "
        "nDCG@10 After | Improvement Rate"
    )
    print("--- | --- | --- | --- | --- | ---")
    for row in rows:
        print(
            f"{row['label']} | {row['hit10_before']:.5f} | "
            f"{row['hit10_after']:.5f} | {row['ndcg10_before']:.5f} | "
            f"{row['ndcg10_after']:.5f} | {row['improvement_rate']:.5f}"
        )


def main() -> None:
    args = parse_args()
    for name in (
        "image_root",
        "target_file",
        "vocabulary_annotation",
        "scene_graphs_zip",
        "cohort_file",
        "checkpoint",
        "cache_dir",
        "output_dir",
    ):
        setattr(args, name, getattr(args, name).resolve())
    if args.expected_queries <= 0:
        raise ValueError("expected-queries must be positive")
    set_reproducibility(args.edit_seed)
    for path, label in (
        (args.target_file, "Target annotation"),
        (args.vocabulary_annotation, "Vocabulary annotation"),
        (args.scene_graphs_zip, "Official scene-graph archive"),
        (args.cohort_file, "Fixed 200-query cohort"),
        (args.checkpoint, "IRESG checkpoint"),
    ):
        base.require_file(path, label)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cohort_payload, cohort = load_cohort(args.cohort_file, args.expected_queries)
    target_details = load_target_details(args.target_file)
    vocabulary = build_or_load_vocabulary(args)
    plan = build_or_load_edit_plan(
        args, cohort_payload, cohort, target_details, vocabulary
    )
    validate_plan(plan)

    graph_lengths: dict[str, list[int]] = defaultdict(list)
    for record in plan:
        for operation in record["operations"]:
            graph_lengths[operation["operation"]].append(len(operation["before_graph"]))
    print(f"Fixed queries: {len(plan):,}; edit seed: {args.edit_seed}")
    print(
        "Before-graph length ranges: "
        + ", ".join(
            f"{name}={min(values)}..{max(values)}"
            for name, values in graph_lengths.items()
        )
    )
    if args.dry_run:
        print(f"Dry run complete. Frozen plan: {args.output_dir / 'editing_plan.json'}")
        return

    gallery_image_ids, excluded_gallery_images = base.collect_gallery_image_ids(
        args.image_root
    )
    cohort_for_validation = [
        {
            "query_id": row["query_id"],
            "targets": row["relevance_targets"],
        }
        for row in plan
    ]
    base.validate_cohort_against_gallery(cohort_for_validation, gallery_image_ids)
    excluded_path = args.output_dir / "excluded_gallery_images.json"
    base.write_json(excluded_path, excluded_gallery_images)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    model = base.build_iresg_model(args.checkpoint, device)
    index, indexed_image_ids = load_or_build_fixed_gallery(
        args, model, device, gallery_image_ids
    )
    if indexed_image_ids != gallery_image_ids:
        raise RuntimeError("Fixed gallery ordering differs from current gallery")
    gallery_id_to_index = {
        image_id: index for index, image_id in enumerate(indexed_image_ids)
    }

    from transformers import BertTokenizer

    tokenizer = BertTokenizer.from_pretrained(pre_train)
    query_transform = base.make_evaluation_transform()
    per_query_rows: list[dict[str, Any]] = []
    output_path = args.output_dir / "per_query_operation_results.jsonl"
    started = time.time()
    with output_path.open("w", encoding="utf-8") as output:
        for query_number, record in enumerate(plan, start=1):
            query_path = args.image_root / record["query_id"]
            with Image.open(query_path) as image:
                query_image = image.convert("RGB")
                query_tensor, _ = query_transform(query_image, target=None)

            # Encode GT once: it is the shared After state for all operations.
            graphs = [record["gt_graph"]] + [
                operation["before_graph"] for operation in record["operations"]
            ]
            query_embeddings = encode_query_graphs(
                model,
                device,
                query_tensor,
                graphs,
                tokenizer,
                args.amp,
            )
            variant_metrics = retrieve_metrics(
                index,
                query_embeddings,
                indexed_image_ids,
                gallery_id_to_index,
                record["query_id"],
                record["primary_target"],
                record["relevance_targets"],
            )
            after_metrics = variant_metrics[0]

            for offset, operation in enumerate(record["operations"], start=1):
                before_metrics = variant_metrics[offset]
                rank_before = before_metrics["target_rank"]
                rank_after = after_metrics["target_rank"]
                status = (
                    "improved"
                    if rank_after < rank_before
                    else "degraded"
                    if rank_after > rank_before
                    else "unchanged"
                )
                row = {
                    "query_id": record["query_id"],
                    "operation": operation["operation"],
                    "primary_target": record["primary_target"],
                    "relevance_targets": record["relevance_targets"],
                    "jaccard_scores": record["jaccard_scores"],
                    "before_graph": operation["before_graph"],
                    "after_graph": operation["after_graph"],
                    "edit_info": operation["edit_info"],
                    "hit10_before": before_metrics["hit10"],
                    "hit10_after": after_metrics["hit10"],
                    "ndcg10_before": before_metrics["ndcg10"],
                    "ndcg10_after": after_metrics["ndcg10"],
                    "rank_before": rank_before,
                    "rank_after": rank_after,
                    "rank_change": rank_before - rank_after,
                    "status": status,
                    "top10_before": before_metrics["top10"],
                    "top10_after": after_metrics["top10"],
                }
                per_query_rows.append(row)
                output.write(json.dumps(row, ensure_ascii=False) + "\n")

            if query_number % 10 == 0 or query_number == len(plan):
                elapsed = max(time.time() - started, 1e-6)
                print(
                    f"  queries {query_number}/{len(plan)} "
                    f"({query_number / elapsed:.2f} queries/s)"
                )

    summary = summarize(per_query_rows)
    # All After states are the same exact graph and must produce identical scores.
    after_pairs = {
        (
            row["query_id"],
            row["hit10_after"],
            row["ndcg10_after"],
            row["rank_after"],
            tuple(row["top10_after"]),
        )
        for row in per_query_rows
    }
    if len(after_pairs) != len(plan):
        raise AssertionError("After retrieval results differ between editing operations")

    metadata = {
        "protocol_version": PROTOCOL_VERSION,
        "model": "project IRESG model_v2",
        "checkpoint": str(args.checkpoint),
        "cohort_file": str(args.cohort_file),
        "edit_plan": str(args.output_dir / "editing_plan.json"),
        "edit_seed": args.edit_seed,
        "queries": len(plan),
        "gallery_images": len(indexed_image_ids),
        "gallery_images_excluded": len(excluded_gallery_images),
        "primary_target": "highest-Jaccard/first Target.json target",
        "hit10_relevance": "primary target only",
        "ndcg10_relevance": "top-five Target.json targets, binary relevance",
        "target_rank": (
            "exact full-gallery competition rank: 1 + count of non-self "
            "gallery scores strictly greater than primary-target score"
        ),
        "non_oracle": True,
        "shared_after_state": True,
        "query_amp": args.amp,
        "gallery_amp": False,
        "elapsed_seconds_excluding_gallery": time.time() - started,
    }
    base.write_json(
        args.output_dir / "operation_results.json",
        {"metadata": metadata, "summary": summary},
    )
    write_csv(args.output_dir / "operation_results.csv", summary)
    print_summary(summary)
    print(f"\nResults saved to {args.output_dir}")


if __name__ == "__main__":
    main()
