"""Desktop operations for input inference, dataset cache, and unified training."""

from __future__ import annotations

import logging
import sys
import time
import unicodedata
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from ..library import Library
from ..library.legacy_import import ORIGINAL_LABEL_MAP, load_legacy_splits, read_confirmed_map
from ..library.objects import is_redirect
from ..library.original_import import sync_original_dataset
from .input_pool import (
    DEFAULT_SHUFFLE_COUNT,
    _iter_input_images,
    shuffle_input_pool,
)
from .registry import (
    UNIFIED_MODEL,
    activate_unified_model,
    get_model,
    get_unified_model,
    list_models,
    prune_models,
    register_model,
    registry_path,
)

if TYPE_CHECKING:
    from ..library import Tag
    from .training import BaselineConfig

__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_CANDIDATES",
    "DEFAULT_EPOCHS",
    "DEFAULT_GRAD_ACCUM",
    "DEFAULT_LEARNING_RATE",
    "DEFAULT_LORA_BLOCKS",
    "DEFAULT_PREDICT_BATCH_SIZE",
    "DEFAULT_RESOLUTION",
    "DEFAULT_SHUFFLE_COUNT",
    "generate_cache",
    "infer_input",
    "shuffle_input_pool",
    "train_catalog",
    "training_tag_groups",
]

DEFAULT_RESOLUTION = 384
DEFAULT_BATCH_SIZE = 8
DEFAULT_PREDICT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 30
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_CANDIDATES = 0
DEFAULT_LORA_BLOCKS = 8
DEFAULT_GRAD_ACCUM = 2
LOG = logging.getLogger(__name__)


def infer_input(
    library: Library,
    project: Path,
    model_id: str = UNIFIED_MODEL,
    *,
    input_dir: Path | None = None,
    device: str = "auto",
    batch_size: int = DEFAULT_PREDICT_BATCH_SIZE,
    fallback_candidates: int = DEFAULT_CANDIDATES,
    cache_root: Path | None = None,
    models_root: Path | None = None,
    local_files_only: bool = False,
) -> dict[str, int]:
    """Queue every successful unique prediction from input_dir (default project input/) into Output."""
    from .artifacts import read_artifact
    from .inference import predict

    started_at = time.monotonic()
    model = get_model(registry_path(project, library.catalog_id, models_root=models_root), model_id)
    if read_artifact(model.checkpoint)["catalog_id"] != library.catalog_id:
        raise ValueError("The registered model belongs to another catalog")
    target_input = project / "input" if input_dir is None else Path(input_dir)
    if input_dir is not None:
        if is_redirect(target_input):
            raise ValueError(f"推理输入目录不能是符号链接或目录联接：{target_input}")
        if not target_input.is_dir():
            raise ValueError(f"推理输入目录不存在或不可访问：{target_input}")
    files = _iter_input_images(target_input)
    report = {
        "files": len(files),
        "output": 0,
        "no_tags": 0,
        "archived": 0,
        "duplicates": 0,
        "errors": 0,
    }
    if not files:
        LOG.info("[推理准备] 目录 %s 中未找到可推理图片。", target_input)
        return report

    reconciled = library.reconcile_restored_deletions()
    if reconciled.restored:
        LOG.info("[推理准备] 从回收站恢复并重接入 %d 张图片。", len(reconciled.restored))
    LOG.info("[推理准备] 扫描并校验 %d 张图片（目录：%s）...", len(files), target_input)
    imported, import_errors = library.import_workflow_inputs(files)
    for path, error in import_errors:
        report["errors"] += 1
        LOG.warning("Skipped %s: %s", path, error)

    visited: set[str] = set()
    unique_items: list[tuple[Path, str, str]] = []
    archived_candidates: list[str] = []
    for path, asset in imported:
        if asset.sha256 in visited:
            report["duplicates"] += 1
            continue
        visited.add(asset.sha256)
        unique_items.append((path, asset.sha256, asset.state))
        if asset.state == "archived":
            archived_candidates.append(asset.sha256)

    live_archived = library.live_original_shas(archived_candidates) if archived_candidates else set()
    tagged_archived = (
        set(library.get_present_tags_batch(archived_candidates)) if archived_candidates else set()
    )

    eligible_shas: list[str] = []
    for path, sha, state in unique_items:
        if state == "excluded":
            report["archived"] += 1
            continue
        if state == "archived":
            has_live = sha in live_archived
            has_active_tag = sha in tagged_archived
            if has_live and has_active_tag:
                report["archived"] += 1
                continue
            if not has_live:
                library.demote_missing_original(sha)
                LOG.info("Re-queuing %s: archived original no longer exists on disk", path.name)
            else:
                library.reopen_untagged_archived(sha)
                LOG.info("Re-queuing %s: archived original has no active tags", path.name)
        eligible_shas.append(sha)

    if not eligible_shas:
        return report

    resolved_paths = library.asset_paths(eligible_shas)
    selected: list[Path] = []
    objects: dict[Path, str] = {}
    for sha in eligible_shas:
        managed = resolved_paths[sha]
        objects[managed] = sha
        selected.append(managed)

    active = library.prediction_tag_ids()
    effective_cache = (
        cache_root.expanduser() if cache_root is not None else project / "cache" / "multilabel"
    )
    LOG.info(
        "[推理开始] 待推理 %d 张（跳过已归档/排除 %d 张，重复 %d 张） | 批量 %d",
        len(selected),
        report["archived"],
        report["duplicates"],
        batch_size,
    )

    pending_records: list[tuple[str, str, str, Mapping[int, float], str, str]] = []

    def flush_records() -> None:
        if not pending_records:
            return
        queued, untagged = library.record_suggestions_batch(pending_records, to_output=True)
        report["output"] += queued
        report["no_tags"] += untagged
        pending_records.clear()

    for item in predict(
        selected,
        checkpoint_path=model.checkpoint,
        device=device,
        batch_size=batch_size,
        local_files_only=local_files_only,
        fallback_candidates=fallback_candidates,
        active_tag_ids=active,
        cache_root=effective_cache,
        known_shas=dict(objects),
        progress_desc="[推理] 识别图片",
    ):
        expected = objects.pop(item.path)
        if item.status == "error" or item.sha256 != expected:
            report["errors"] += 1
            LOG.warning("Skipped %s: %s", item.path, item.error or "file SHA-256 mismatch")
            continue
        pending_records.append(
            (
                expected,
                item.model_version,
                item.threshold_version,
                item.scores,
                item.status,
                item.error,
            )
        )
        if len(pending_records) >= 64:
            flush_records()

    flush_records()
    elapsed = time.monotonic() - started_at
    LOG.info(
        "[推理完成] 耗时 %.1fs（平均 %.1f 张/秒） | 命中标签 %d 张，未达阈值 %d 张",
        elapsed,
        len(selected) / max(elapsed, 1e-3),
        report["output"] - report["no_tags"],
        report["no_tags"],
    )
    return report


def _sync_originals_if_mounted(library: Library) -> None:
    reconciled = library.reconcile_restored_deletions()
    if reconciled.restored:
        LOG.info("Restored %d tombstoned assets before training/caching.", len(reconciled.restored))
    original_root = library.original_dataset_root()
    if original_root is None or not original_root.is_dir():
        return
    summary = sync_original_dataset(library, original_root)
    changes = (
        summary["moved"]
        + summary["added"]
        + summary["restored"]
        + summary["removed_paths"]
        + summary["missing_excluded"]
        + summary["demoted_archived"]
    )
    if changes:
        LOG.info(
            "Synced originals (%s): moved=%d, added=%d, restored=%d, removed_paths=%d, missing_excluded=%d, demoted=%d",
            original_root,
            summary["moved"],
            summary["added"],
            summary["restored"],
            summary["removed_paths"],
            summary["missing_excluded"],
            summary["demoted_archived"],
        )


def generate_cache(
    library: Library,
    project: Path,
    dataset: str,
    *,
    resolution: int = DEFAULT_RESOLUTION,
    cache_root: Path | None = None,
) -> dict[str, int]:
    """Convert only the selected group into reusable, lossless model-input images."""
    from PIL import Image

    from .encoding import PREPROCESSING_VERSION, cache_image

    if not dataset.strip() or resolution < 16 or resolution % 16 or resolution > 1024:
        raise ValueError("Choose a dataset group and a resolution divisible by 16 (16–1024)")
    _sync_originals_if_mounted(library)
    groups = {group.casefold(): group for group in library.training_datasets()}
    selected = groups.get(dataset.casefold())
    if selected is None:
        raise ValueError(f"Unknown training dataset group: {dataset}")
    assets = library.training_assets(selected)
    if not assets:
        raise ValueError(f"No training images in dataset group {dataset}")
    paths = library.asset_paths(asset.sha256 for asset in assets)
    report = {"files": len(assets), "generated": 0, "reused": 0, "errors": 0}
    root = cache_root.expanduser() if cache_root is not None else project / "cache" / "multilabel"

    def convert(sha: str) -> str:
        try:
            return "generated" if cache_image(paths[sha], sha, root, resolution) else "reused"
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            LOG.warning("Skipped %s: %s", paths[sha], error)
            return "errors"

    from tqdm import tqdm

    LOG.info("[缓存] 生成分组 %s 缓存：共 %d 张（%d px）...", dataset, len(assets), resolution)
    (root / PREPROCESSING_VERSION / str(resolution)).mkdir(parents=True, exist_ok=True)
    with (
        ThreadPoolExecutor(max_workers=4) as pool,
        tqdm(
            total=len(assets),
            desc=f"[缓存] {dataset} {resolution}px",
            unit="img",
            file=sys.stderr,
            dynamic_ncols=False,
            ncols=96,
            mininterval=0.5,
            leave=True,
            disable=False,
        ) as progress,
    ):
        for group in batched(paths, 100):
            for status in pool.map(convert, group):
                report[status] += 1
                progress.update(1)
            progress.set_postfix(
                复用=report["reused"],
                新生成=report["generated"],
                refresh=False,
            )
    return report


def training_tag_groups(library: Library, project: Path) -> dict[str, list[int]]:
    """Resolve active label namespaces and their declared parent dataset groups."""
    namespaces: dict[str, set[int]] = {}
    for tag in library.list_tags(kind="character"):
        namespaces.setdefault(tag.namespace, set()).add(tag.id)
    groups = {namespace: ids.copy() for namespace, ids in namespaces.items()}
    mapping_path = project / ORIGINAL_LABEL_MAP
    if mapping_path.is_file():
        try:
            mapping = read_confirmed_map(mapping_path)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid original label map {mapping_path}: {error}") from error
        for (dataset, _folder), specs in mapping.items():
            for spec in specs:
                namespace = unicodedata.normalize("NFC", spec.namespace.strip()).casefold()
                if spec.kind == "character" and namespace in namespaces:
                    groups.setdefault(dataset, set()).update(namespaces[namespace])
    return {group: sorted(groups[group]) for group in sorted(groups)}


def train_catalog(
    library: Library,
    project: Path,
    *,
    from_model: str | None = None,
    groups: list[str] | None = None,
    resolution: int = DEFAULT_RESOLUTION,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    device: str = "auto",
    unified: bool = True,
    lora_blocks: int | None = None,
    grad_accum: int | None = None,
    reuse_existing_lora: bool = False,
    ready_replay_ratio: float = 1.0,
    ready_replay_min: int = 20,
    ready_replay_max: int = 120,
    early_stopping_patience: int = 0,
    deferred_calibration: bool = True,
    realtime_register: bool = True,
    keep_models: int = 0,
    model_name: str | None = None,
    local_files_only: bool = False,
    cache_root: Path | None = None,
    models_root: Path | None = None,
) -> dict[str, object]:
    """Train selected groups and advance one catalog model, or register a standalone run."""
    from . import encoding
    from .training import BaselineConfig, training_lock

    resolved_device = encoding.choose_device(device)
    if reuse_existing_lora:
        effective_lora = 0
    else:
        effective_lora = (
            (DEFAULT_LORA_BLOCKS if resolved_device.type == "cuda" else 0)
            if lora_blocks is None
            else lora_blocks
        )
    effective_accum = (
        (DEFAULT_GRAD_ACCUM if effective_lora > 0 and batch_size <= 16 else 1)
        if grad_accum is None
        else grad_accum
    )
    resolved_model_name = (
        model_name.strip() if isinstance(model_name, str) and model_name.strip() else None
    )
    config = BaselineConfig(
        **(
            {"model_name": resolved_model_name}
            if resolved_model_name is not None
            else {}
        ),
        input_size=resolution,
        batch_size=batch_size,
        epochs=epochs,
        device=device,
        learning_rate=learning_rate,
        local_files_only=local_files_only,
        lora_blocks=effective_lora,
        grad_accum=effective_accum,
        reuse_existing_lora=reuse_existing_lora,
        ready_replay_ratio=ready_replay_ratio,
        ready_replay_min=ready_replay_min,
        ready_replay_max=ready_replay_max,
        early_stopping_patience=early_stopping_patience,
        deferred_calibration=deferred_calibration,
    )
    registry = registry_path(project, library.catalog_id, models_root=models_root)
    with training_lock(registry / ".unified.lock") if unified else nullcontext():
        return _train_catalog(
            library,
            project,
            registry,
            config,
            from_model,
            groups,
            unified,
            realtime_register=realtime_register,
            keep_models=keep_models,
            cache_root=cache_root,
        )


def _train_catalog(
    library: Library,
    project: Path,
    registry: Path,
    config: BaselineConfig,
    from_model: str | None,
    groups: list[str] | None,
    unified: bool,
    *,
    realtime_register: bool = True,
    keep_models: int = 0,
    cache_root: Path | None = None,
) -> dict[str, object]:
    from dataclasses import replace

    from . import encoding
    from .artifacts import ARTIFACT_FORMAT, read_artifact
    from .incremental import learned_columns
    from .replay import build_replay_priority
    from .snapshot import SPLITS, SnapshotTag, build_snapshot, load_snapshot
    from .training import train

    _sync_originals_if_mounted(library)
    current = get_unified_model(registry) if unified else None
    if from_model in {"", "scratch"}:
        previous = None
    elif from_model not in (None, UNIFIED_MODEL):
        previous = get_model(registry, from_model)
    else:
        previous = current
    prior = None
    weights = None
    compatible_previous = False
    history, _ = load_legacy_splits(project)
    if previous is not None:
        previous_snapshot_path = previous.snapshot
        if previous_snapshot_path is None:
            raise ValueError("The registered model has no split history for continued training")
        prior = load_snapshot(previous_snapshot_path)
        weights = read_artifact(previous.checkpoint)
        if prior.catalog_id != library.catalog_id or prior.sha256 != weights["snapshot_sha256"]:
            raise ValueError("Registered split history does not match the model")
        encoder = weights["encoder"]
        compatible_previous = (
            weights.get("format") == ARTIFACT_FORMAT
            and encoder.get("feature_mode") == encoding.FEATURE_MODE_V2
        )
        if compatible_previous:
            config = replace(
                config,
                input_size=encoder["input_size"],
                model_name=encoder["name"],
                revision=encoder["revision"],
            )
            if unified:
                policy = weights["calibration_policy"]
                config = replace(
                    config,
                    threshold_precision=policy["target_observed_precision"],
                    min_calibration_support=min(
                        config.min_calibration_support,
                        int(policy["min_accepted_known_groups"]),
                    ),
                )
        else:
            LOG.info(
                "Upgrading model from %s to %s (%s); keeping split history and active tag groups",
                weights.get("format"),
                ARTIFACT_FORMAT,
                config.model_name,
            )

    tag_ids = None
    if groups is not None:
        available = training_tag_groups(library, project)
        if not groups or set(groups) - available.keys():
            raise ValueError("Select one or more existing training tag groups")
        tag_ids = {tag_id for group in groups for tag_id in available[group]}
        LOG.info("[训练范围] 本轮训练分组：%s", ", ".join(group or "(未分组)" for group in groups))
    descriptions = {tag.id: tag for tag in library.list_tags(kind="character")}
    carried_ids = (
        learned_columns(weights).keys() - (tag_ids or set())
        if unified and weights is not None
        else set()
    )
    active_carried = carried_ids & descriptions.keys()
    query_tag_ids = (tag_ids | active_carried) if tag_ids is not None else None
    # Keep metadata-only rows as connectors for historical work-group assignments.
    tags, rows = library.snapshot_data(
        tag_ids=query_tag_ids, training_only=True, include_excluded=True, accepted_labels=True
    )
    selected = {tag.id for tag in tags if tag_ids is None or tag.id in tag_ids}
    if unified and not selected:
        raise ValueError("There are no active character tags to train")
    vocabulary: list[Tag | SnapshotTag] = list(tags)
    if unified and compatible_previous and weights is not None:
        present_ids = {tag.id for tag in vocabulary}
        for tag in weights["tags"]:
            if tag["id"] in carried_ids and tag["id"] not in present_ids:
                vocabulary.append(descriptions.get(tag["id"]) or SnapshotTag(**tag))
    update_ids = {tag.id for tag in tags} if unified else None
    split_options = (
        {"seed": prior.seed, "fractions": dict(zip(SPLITS, prior.fractions, strict=True))}
        if unified and prior is not None
        else {}
    )
    snapshot = build_snapshot(
        rows,
        vocabulary,
        legacy_split_by_sha=history,
        catalog_id=library.catalog_id,
        previous=prior,
        accepted_labels=True,
        **split_options,
    )
    prefix = UNIFIED_MODEL if unified else "standalone"
    name = f"{prefix}-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    run = project / "logs" / "multilabel-runs" / name
    live_published_id: str | None = None

    def _on_best_saved(run_dir: Path) -> None:
        nonlocal live_published_id
        if not (unified and realtime_register):
            return
        live_model = register_model(registry, library.catalog_id, run_dir, name=name)
        activate_unified_model(registry, live_model)
        live_published_id = live_model.id
        LOG.info(
            "[实时上线] 已将当前最佳模型注册并激活为统一模型：%s（可自动打标 %d/%d）",
            live_model.id[:12],
            live_model.ready_tags,
            live_model.trained_tags,
        )
        if keep_models > 0:
            protected = {live_model.id, *(m.id for m in (previous, current) if m is not None)}
            prune_models(registry, keep_models, protected_ids=protected)

    compare_artifact = weights
    if compare_artifact is None:
        baseline_model = current
        if baseline_model is None and registry.is_dir():
            existing = list_models(registry)
            baseline_model = existing[0] if existing else None
        if baseline_model is not None:
            try:
                compare_artifact = read_artifact(baseline_model.checkpoint)
            except (OSError, ValueError):
                compare_artifact = None

    replay_priority = None
    if config.ready_replay_ratio < 1.0 and previous is not None and compatible_previous:
        manually_edited, recent_archived = library.replay_priority_metadata()
        train_rows = [row for row in snapshot.rows if row.split == "train"]
        replay_priority = build_replay_priority(
            train_rows,
            prior,
            current_tag_ids={tag.id for tag in snapshot.tags},
            manually_edited_shas=manually_edited,
            recent_archive_shas=recent_archived,
        )

    effective_cache = (
        cache_root.expanduser() if cache_root is not None else project / "cache" / "multilabel"
    )
    report = train(
        snapshot,
        library_root=library.root,
        run_dir=run,
        config=config,
        initialize_from=previous.checkpoint if (previous and compatible_previous) else None,
        cache_root=effective_cache,
        update_tag_ids=update_ids,
        on_best_saved=_on_best_saved if (unified and realtime_register) else None,
        compare_artifact=compare_artifact,
        prior_snapshot=prior if (previous and compatible_previous) else None,
        replay_priority=replay_priority,
    )
    updated = report.get("updated_tags", [])
    if unified and not updated:
        if previous is None:
            raise RuntimeError("No selected label qualified for an update and no previous model exists")
        model = previous
        LOG.info("No selected label qualified for an update; keeping revision %s", model.id)
    else:
        model = register_model(registry, library.catalog_id, run, name=name)
    if unified and (current is None or current.id != model.id or live_published_id != model.id):
        activate_unified_model(registry, model)
    if keep_models > 0:
        pruned = prune_models(registry, keep_models, protected_ids={model.id})
        if pruned:
            LOG.info("[清理] 已自动清理 %d 个过期注册模型，保留最新 %d 个", len(pruned), keep_models)
    result = {
        "model": model.id,
        "name": model.name,
        "trained_tags": model.trained_tags,
        "run_dir": str(run),
        "summary_path": str(run / "summary.md"),
        "validation_ap": report["validation"]["macro_average_precision"],
    }
    if unified:
        outcomes = report["update_outcomes"]
        result.update(
            model_alias=UNIFIED_MODEL,
            updated_tags=len(updated),
            deferred_tags=sum(
                status.startswith(("insufficient_", "retained_")) for status in outcomes.values()
            ),
        )
    return result
