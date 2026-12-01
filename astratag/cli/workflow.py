#!/usr/bin/env python3
"""Register originals and run the desktop image classification workflow."""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from astratag.core.paths import library_root
from astratag.library import Library, compact_out_of_tag_library
from astratag.library.legacy_import import ORIGINAL_LABEL_MAP
from astratag.library.original_import import (
    register_original_dataset,
    sync_original_dataset,
)
from astratag.ml.registry import (
    UNIFIED_MODEL,
    register_model,
    registry_path,
)
from astratag.ml.workflow import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CANDIDATES,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_PREDICT_BATCH_SIZE,
    DEFAULT_RESOLUTION,
    DEFAULT_SHUFFLE_COUNT,
    generate_cache,
    infer_input,
    shuffle_input_pool,
    train_catalog,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)

    originals = commands.add_parser("index-originals", help="Register original files in place")
    originals.add_argument("--directory", type=Path, required=True)
    originals.add_argument("--mapping", type=Path, default=PROJECT_ROOT / ORIGINAL_LABEL_MAP)
    sync = commands.add_parser(
        "sync-originals",
        help="Reconcile moved, renamed, or deleted files in the original dataset directory",
    )
    sync.add_argument(
        "--directory", type=Path, help="Original dataset root (defaults to registered root)"
    )
    sync.add_argument(
        "--verify-hashes",
        action="store_true",
        help="Re-hash every file instead of reusing unchanged (path, size) entries",
    )
    register = commands.add_parser(
        "register-model", help="Publish an existing unified training run"
    )
    register.add_argument("--run-dir", type=Path, required=True)
    register.add_argument("--name")
    register.add_argument("--models-root", type=Path, default=None)

    cache = commands.add_parser("cache", help="Generate reusable image cache for one dataset group")
    cache.add_argument("--dataset", required=True)
    cache.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    cache.add_argument("--cache-root", type=Path, default=None)

    train = commands.add_parser("train", help="Train and register the unified classifier")
    train.add_argument("--from-model", help="Seed the unified model from a registered revision")
    train.add_argument("--standalone", action="store_true", help="Register a separate model")
    train.add_argument("--group", action="append", help="Train a tag group (repeatable)")
    train.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    train.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    train.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    train.add_argument(
        "--lora-blocks",
        type=int,
        default=None,
        help="Number of final DINOv3 blocks to fine-tune with LoRA (0 = frozen backbone)",
    )
    train.add_argument(
        "--reuse-lora",
        action="store_true",
        help="Freeze and reuse the existing LoRA backbone from the prior model, fine-tuning only the head",
    )
    train.add_argument(
        "--ready-replay-ratio",
        type=float,
        default=1.0,
        help="Per-epoch replay ratio in [0, 1] for tags already >=95%% ready (1.0 = full dataset)",
    )
    train.add_argument(
        "--ready-replay-min",
        type=int,
        default=20,
        help="Minimum replay images per ready tag when ready-replay-ratio is in (0, 1)",
    )
    train.add_argument(
        "--ready-replay-max",
        type=int,
        default=120,
        help="Maximum replay images per ready tag when ready-replay-ratio is in (0, 1) (0 = unlimited)",
    )
    train.add_argument(
        "--early-stopping",
        type=int,
        default=0,
        help="Stop early if Val mAP does not improve for N epochs (0 = disabled)",
    )
    train.add_argument(
        "--no-deferred-calibration",
        action="store_true",
        help="Calibrate and save best.pt on every new-best epoch instead of once at the end",
    )
    train.add_argument(
        "--no-realtime-register",
        action="store_true",
        help="Only register/activate the unified model after training finishes",
    )
    train.add_argument(
        "--keep-models",
        type=int,
        default=0,
        help="Keep only the newest N registered models in the registry (0 = keep all)",
    )
    train.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps")
    train.add_argument("--model-name", default=None, help="Pretrained DINOv3 model ID or local path")
    train.add_argument(
        "--offline",
        action="store_true",
        help="Load the DINOv3 backbone strictly from local cache/files",
    )
    train.add_argument("--cache-root", type=Path, default=None, help="Training feature/image cache root")
    train.add_argument("--models-root", type=Path, default=None, help="Model registry root")
    predict = commands.add_parser("predict", help="Infer images into Output")
    predict.add_argument("--model", default=UNIFIED_MODEL, help="Unified model or revision ID")
    predict.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory of images to infer (defaults to project input/)",
    )
    predict.add_argument("--fallback-candidates", type=int, default=DEFAULT_CANDIDATES)
    predict.add_argument(
        "--offline",
        action="store_true",
        help="Load the DINOv3 backbone strictly from local cache/files",
    )
    predict.add_argument("--cache-root", type=Path, default=None, help="Image/feature cache root")
    predict.add_argument("--models-root", type=Path, default=None, help="Model registry root")
    train.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    train.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    predict.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    predict.add_argument("--batch-size", type=int, default=DEFAULT_PREDICT_BATCH_SIZE)
    shuffle = commands.add_parser(
        "shuffle-input",
        help="Shuffle top-level jpg/png images between input/ and one or more pool directories",
    )
    shuffle.add_argument(
        "--pool-dir",
        action="append",
        type=Path,
        required=True,
        help="Pool directory to shuffle with input/ (repeatable)",
    )
    shuffle.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Input directory to shuffle into (defaults to project input/)",
    )
    shuffle.add_argument("--count", type=int, default=DEFAULT_SHUFFLE_COUNT)
    compact = commands.add_parser(
        "compact-outoftag",
        help="Convert existing archived OUTOFTAG images into compact <=512px WebP files",
    )
    compact.add_argument("--out-of-tag-root", type=Path, default=PROJECT_ROOT / "datasets")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)
    try:
        library = Library(library_root(args.library, project_root=PROJECT_ROOT))
        match args.command:
            case "index-originals":
                report = register_original_dataset(library, args.directory, args.mapping)
            case "sync-originals":
                report = sync_original_dataset(
                    library, args.directory, verify_hashes=args.verify_hashes
                )
            case "register-model":
                registry = registry_path(
                    PROJECT_ROOT, library.catalog_id, models_root=args.models_root
                )
                model = register_model(registry, library.catalog_id, args.run_dir, name=args.name)
                report = {"model": model.id, "name": model.name, "trained_tags": model.trained_tags}
            case "cache":
                report = generate_cache(
                    library,
                    PROJECT_ROOT,
                    args.dataset,
                    resolution=args.resolution,
                    cache_root=args.cache_root,
                )
            case "train":
                report = train_catalog(
                    library,
                    PROJECT_ROOT,
                    from_model=args.from_model,
                    groups=args.group,
                    resolution=args.resolution,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    device=args.device,
                    unified=not args.standalone,
                    lora_blocks=args.lora_blocks,
                    grad_accum=args.grad_accum,
                    reuse_existing_lora=args.reuse_lora,
                    ready_replay_ratio=args.ready_replay_ratio,
                    ready_replay_min=args.ready_replay_min,
                    ready_replay_max=args.ready_replay_max,
                    early_stopping_patience=args.early_stopping,
                    deferred_calibration=not args.no_deferred_calibration,
                    realtime_register=not args.no_realtime_register,
                    keep_models=args.keep_models,
                    model_name=args.model_name,
                    local_files_only=args.offline,
                    cache_root=args.cache_root,
                    models_root=args.models_root,
                )
            case "predict":
                report = infer_input(
                    library,
                    PROJECT_ROOT,
                    args.model,
                    input_dir=args.input_dir,
                    device=args.device,
                    batch_size=args.batch_size,
                    fallback_candidates=args.fallback_candidates,
                    cache_root=args.cache_root,
                    models_root=args.models_root,
                    local_files_only=args.offline,
                )
            case "shuffle-input":
                report = shuffle_input_pool(
                    PROJECT_ROOT,
                    args.pool_dir,
                    count=args.count,
                    input_dir=args.input_dir,
                )
            case "compact-outoftag":
                report = dataclasses.asdict(
                    compact_out_of_tag_library(
                        library,
                        out_of_tag_root=args.out_of_tag_root,
                    )
                )
        print(json.dumps(report, ensure_ascii=False, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
