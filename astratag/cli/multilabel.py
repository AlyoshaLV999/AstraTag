#!/usr/bin/env python3
"""Build snapshots, train a candidate and write suggestions to the image library."""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from astratag.core.paths import library_root
from astratag.library.legacy_import import load_legacy_splits

if TYPE_CHECKING:
    from astratag.ml.snapshot import Snapshot


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, help="Override the desktop library location")
    commands = parser.add_subparsers(dest="command", required=True)

    snapshot = commands.add_parser("snapshot", help="Freeze the labeled character dataset")
    snapshot.add_argument("--output", type=Path, required=True)
    snapshot.add_argument(
        "--reviewed-only", action="store_true", help="Use only explicitly reviewed label pairs"
    )
    status = commands.add_parser("review-status", help="Check labeled train/validation evidence")
    trial = commands.add_parser(
        "trial-train", help="Train a candidate on accepted labels without publishing it"
    )
    for cmd in (snapshot, status, trial):
        cmd.add_argument("--namespace", help="Restrict training to one character group")
        cmd.add_argument("--tag-id", type=int, action="append", default=[])
        cmd.add_argument("--seed", type=int, default=3407)
        cmd.add_argument("--legacy-project", type=Path, default=PROJECT_ROOT)
        cmd.add_argument("--previous", type=Path, action="append", default=[])
    for cmd in (status, trial):
        cmd.set_defaults(reviewed_only=False)

    train = commands.add_parser("train", help="Explicitly start or resume a baseline training run")
    train.add_argument("--snapshot", type=Path, required=True)
    train.add_argument("--seed", type=int)
    train.add_argument("--resume", action="store_true")
    trial.set_defaults(resume=False)
    for cmd in (train, trial):
        cmd.add_argument("--run-dir", type=Path, required=True)
        cmd.add_argument("--epochs", type=int)
        cmd.add_argument("--batch-size", type=int)
        cmd.add_argument("--input-size", type=int)
        cmd.add_argument("--learning-rate", type=float)
        cmd.add_argument("--weight-decay", type=float)
        cmd.add_argument("--threshold-precision", type=float)
        cmd.add_argument("--min-calibration-support", type=int)
        cmd.add_argument("--model-name")
        cmd.add_argument("--revision")
        cmd.add_argument("--device", choices=("cpu", "cuda", "auto"))
        cmd.add_argument("--allow-download", action="store_true")
        cmd.add_argument(
            "--cache-root",
            type=Path,
            help="Training image cache; missing entries are built first (default: cache/multilabel)",
        )

    predict = commands.add_parser(
        "predict", help="Generate candidate tags for existing library images"
    )
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--sha256", action="append", default=[])
    predict.add_argument(
        "--state", choices=("unlabeled", "review", "archived", "all"), default="review"
    )
    predict.add_argument("--dataset", help="Restrict prediction to one catalog label group")
    predict.add_argument("--tag-id", type=int, action="append", default=[])
    predict.add_argument("--match-any", action="store_true", help="Match any of the selected tags")
    predict.add_argument("--source-kind")
    predict.add_argument("--source-query")
    predict.add_argument("--rating", choices=("unknown", "sfw", "nsfw"))
    predict.add_argument("--limit", type=int)
    predict.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    predict.add_argument("--batch-size", type=int, default=16)
    predict.add_argument("--allow-download", action="store_true")
    return parser


def _previous_snapshots(args: argparse.Namespace, catalog_id: str) -> Iterator[Snapshot]:
    """Inherit historical splits even when a run has no active model pointer."""
    from astratag.ml.registry import registry_path
    from astratag.ml.snapshot import load_snapshot

    explicit = {path.resolve() for path in args.previous}
    discovered: set[Path] = set()
    if args.command in ("snapshot", "review-status", "trial-train"):
        logs = args.legacy_project / "logs"
        for folder in (
            logs / "multilabel-runs",
            logs / "character-trials" / catalog_id,
            registry_path(args.legacy_project, catalog_id),
        ):
            discovered.update(path.resolve() for path in folder.glob("*/snapshot.json"))
    revisions: set[str] = set()
    for path in sorted(explicit | discovered):
        prior = load_snapshot(path)
        if prior.catalog_id != catalog_id:
            if path in explicit:
                raise ValueError(f"Previous split history belongs to another catalog: {path}")
            continue
        if prior.sha256 not in revisions:
            revisions.add(prior.sha256)
            yield prior


def _catalog_snapshot(args: argparse.Namespace, root: Path) -> tuple[Snapshot, int]:
    """Use one consistent catalog view and lock all supplied historical assignments."""
    from astratag.library import Library
    from astratag.ml.snapshot import build_snapshot

    if args.command == "snapshot" and not args.reviewed_only:
        Library(root)  # Preserve upgrade support for the original snapshot command.
    catalog_id, tags, rows = Library.read_snapshot_data(
        root / "library.sqlite3",
        tag_ids=args.tag_id or None,
        namespace=args.namespace,
        include_excluded=True,
        reviewed_only=args.reviewed_only,
        accepted_labels=not args.reviewed_only,
        training_only=not args.reviewed_only,
        include_out_of_tag=args.command == "snapshot",
    )
    if not tags:
        raise ValueError("select existing character tags within the requested namespace")
    history, manifests = load_legacy_splits(args.legacy_project)
    snapshot = build_snapshot(
        rows,
        tags,
        legacy_split_by_sha=history,
        seed=args.seed,
        catalog_id=catalog_id,
        previous=_previous_snapshots(args, catalog_id),
        reviewed_only=args.reviewed_only,
        accepted_labels=not args.reviewed_only,
    )
    return snapshot, len(manifests)


def _snapshot(args: argparse.Namespace, root: Path) -> dict[str, object]:
    from astratag.ml.snapshot import write_snapshot

    if args.output.exists():
        raise FileExistsError(args.output)
    snapshot, manifests = _catalog_snapshot(args, root)
    write_snapshot(snapshot, args.output)
    return {
        "path": str(args.output.resolve()),
        "sha256": snapshot.sha256,
        "legacy_manifests": manifests,
        "summary": snapshot.stats(),
    }


def _trial_support(snapshot: Snapshot) -> dict[str, object]:
    """Report the trainer's minimum evidence requirement without opening the sealed splits."""
    statistics = snapshot.stats(("train", "val"))
    tags = []
    for tag in snapshot.tags:
        counts = {
            split: {
                key: split_stats["tags"][str(tag.id)][key]
                for key in ("positive_groups", "negative_groups")
            }
            for split, split_stats in statistics.items()
        }
        missing = [
            f"{split}.{key}"
            for split, polarities in counts.items()
            for key, count in polarities.items()
            if not count
        ]
        tags.append(
            {
                "id": tag.id,
                "name": tag.name,
                "namespace": tag.namespace,
                **counts,
                "missing": missing,
                "can_trial_train": not missing,
            }
        )
    return {
        "evidence_policy": snapshot.evidence_policy,
        "snapshot_sha256": snapshot.sha256,
        "can_trial_train": any(tag["can_trial_train"] for tag in tags),
        "tags": tags,
    }


def _review_status(args: argparse.Namespace, root: Path) -> dict[str, object]:
    snapshot, _ = _catalog_snapshot(args, root)
    return _trial_support(snapshot)


def _trial_train(args: argparse.Namespace, root: Path) -> dict[str, object]:
    snapshot, _ = _catalog_snapshot(args, root)
    if not _trial_support(snapshot)["can_trial_train"]:
        raise ValueError(
            "At least one character needs labeled present and absent examples in both train and "
            "validation. Run review-status with the same scope to see missing evidence."
        )
    report = _run_training(args, root, snapshot)
    return {
        "run_dir": str(args.run_dir.resolve()),
        "snapshot_sha256": snapshot.sha256,
        "validation": {
            key: report["validation"][key] for key in ("supported_tags", "macro_average_precision")
        },
    }


def _run_training(args: argparse.Namespace, root: Path, snapshot: Snapshot) -> dict[str, Any]:
    from astratag.ml.training import BaselineConfig, train

    fields = (
        "epochs",
        "batch_size",
        "input_size",
        "learning_rate",
        "weight_decay",
        "threshold_precision",
        "min_calibration_support",
        "seed",
        "model_name",
        "revision",
        "device",
    )
    supplied = {field: getattr(args, field) for field in fields if getattr(args, field) is not None}
    config = BaselineConfig(**supplied, local_files_only=not args.allow_download)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)
    return train(
        snapshot,
        library_root=root,
        run_dir=args.run_dir,
        config=config,
        resume=args.resume,
        cache_root=args.cache_root or PROJECT_ROOT / "cache" / "multilabel",
    )


def _train(args: argparse.Namespace, root: Path) -> dict[str, object]:
    from astratag.library import Library
    from astratag.ml.snapshot import load_snapshot

    snapshot = load_snapshot(args.snapshot)
    if snapshot.catalog_id != Library(root).catalog_id:
        raise ValueError("training snapshot belongs to another catalog")
    return _run_training(args, root, snapshot)


def _predict(args: argparse.Namespace, root: Path) -> dict[str, object]:
    from astratag.library import Library
    from astratag.ml.artifacts import read_artifact
    from astratag.ml.inference import predict

    if args.limit is not None and args.limit < 1:
        raise ValueError("limit must be positive")
    library = Library(root)
    artifact = read_artifact(args.checkpoint)
    if artifact["catalog_id"] != library.catalog_id:
        raise ValueError("checkpoint belongs to another catalog")
    active_tag_ids = library.prediction_tag_ids()
    requested = (
        [library.get_asset(sha) for sha in dict.fromkeys(args.sha256)]
        if args.sha256
        else library.list_assets(
            dataset=args.dataset,
            state=None if args.state == "all" else args.state,
            tag_ids=args.tag_id,
            match_all=not args.match_any,
            source_kind=args.source_kind,
            source_query=args.source_query,
            rating=args.rating,
            include_excluded=False,
            limit=args.limit,
        )
    )
    if any(asset is None for asset in requested):
        raise ValueError("the catalog does not contain every requested asset")
    if any(asset is not None and asset.state == "excluded" for asset in requested):
        raise ValueError("excluded assets must be restored before prediction")
    objects = {
        path: sha
        for sha, path in library.asset_paths(
            asset.sha256 for asset in requested if asset is not None
        ).items()
    }
    statuses = {"ready": 0, "review": 0, "error": 0}
    errors: list[dict[str, str]] = []
    if not objects:
        return {"statuses": statuses, "errors": errors}
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)
    logger = logging.getLogger(__name__)
    logger.info("Predicting %d catalog images", len(objects))
    predictions = predict(
        objects,
        checkpoint_path=args.checkpoint,
        device=args.device,
        batch_size=args.batch_size,
        local_files_only=not args.allow_download,
        active_tag_ids=active_tag_ids,
    )
    for index, item in enumerate(predictions, 1):
        expected = objects[item.path]
        status, error = item.status, item.error
        scores = {
            tag_id: score for tag_id, score in item.scores.items() if tag_id in active_tag_ids
        }
        if item.sha256 is not None and item.sha256 != expected:
            status, error, scores = "error", "managed file digest mismatch", {}
        elif status == "ready" and not scores:
            status = "review"
        library.record_suggestions(
            expected,
            model_version=item.model_version,
            threshold_version=item.threshold_version,
            scores=scores,
            status=status,
            error=error,
        )
        statuses[status] += 1
        if status == "error":
            errors.append({"sha256": expected, "error": error})
        if index % 50 == 0 or index == len(objects):
            logger.info("Processed %d/%d images", index, len(objects))
    return {"statuses": statuses, "errors": errors}


def main(argv: Sequence[str] | None = None) -> int:
    """Run an explicit multi-label workflow step."""
    args = _parser().parse_args(argv)
    try:
        root = library_root(args.library, project_root=PROJECT_ROOT)
        if not (root / "library.sqlite3").is_file():
            raise FileNotFoundError(f"library does not exist: {root}")
        execute = {
            "snapshot": _snapshot,
            "review-status": _review_status,
            "trial-train": _trial_train,
            "train": _train,
            "predict": _predict,
        }[args.command]
        report = execute(args, root)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 2 if report.get("errors") else 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
