"""Snapshot observation tensors, image cache preparation, and feature encoding."""

from __future__ import annotations

import logging
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from PIL import Image
from tqdm import tqdm

from ..core.common import ProjectError
from ..library.maintenance import original_paths
from ..library.schema import connect
from . import encoding
from .snapshot import Snapshot, SnapshotRow

if TYPE_CHECKING:
    from .training import BaselineConfig

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Observations:
    rows: tuple[SnapshotRow, ...]
    targets: torch.Tensor
    known: torch.Tensor


def _observations(snapshot: Snapshot, split: str) -> Observations:
    columns = {tag.id: column for column, tag in enumerate(snapshot.tags)}
    rows = tuple(
        row
        for row in snapshot.rows
        if row.split == split and (row.positive_tag_ids or row.negative_tag_ids)
    )
    targets = torch.zeros((len(rows), len(columns)), dtype=torch.float32)
    known = torch.zeros_like(targets, dtype=torch.bool)
    for index, row in enumerate(rows):
        present = [columns[tag] for tag in row.positive_tag_ids]
        targets[index, present] = 1
        known[index, present + [columns[tag] for tag in row.negative_tag_ids]] = True
    return Observations(rows, targets, known)


def _two_classes(observations: Observations) -> torch.Tensor:
    positives = observations.targets.bool()
    return (observations.known & positives).any(dim=0) & (observations.known & ~positives).any(
        dim=0
    )


def _supported_rows(observations: Observations, trained: torch.Tensor) -> Observations:
    relevant = (observations.known & trained).any(dim=1)
    return Observations(
        tuple(row for row, keep in zip(observations.rows, relevant.tolist(), strict=True) if keep),
        observations.targets[relevant],
        observations.known[relevant],
    )


def _source_paths(rows: Sequence[SnapshotRow], library_root: Path) -> dict[str, Path]:
    """Locate each row's registered original, falling back to the managed library copy."""
    root = library_root.resolve(strict=True)
    db_path = root / "library.sqlite3"
    originals: dict[str, Path] = {}
    if db_path.is_file():
        with connect(db_path, read_only=True) as connection:
            originals = original_paths(connection, (row.sha256 for row in rows))
    paths: dict[str, Path] = {}
    for row in rows:
        path = originals.get(row.sha256)
        if path is None:
            path = (root / row.relative_path).resolve()
            if not path.is_relative_to(root):
                raise ProjectError(f"Managed asset {row.sha256} must resolve inside the library")
        paths[row.sha256] = path
    return paths


def prepare_cache(
    rows: Sequence[SnapshotRow], library_root: Path, cache_root: Path, input_size: int
) -> dict[str, int]:
    """Reuse valid cache entries and build missing ones before any image is encoded."""
    from concurrent.futures import ThreadPoolExecutor

    paths = _source_paths(rows, library_root)
    report = {"files": len(paths), "generated": 0, "reused": 0}
    if not paths:
        return report

    def convert(sha: str) -> bool:
        try:
            return encoding.cache_image(paths[sha], sha, cache_root, input_size)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise ProjectError(f"Cannot cache training image {paths[sha]}: {error}") from error

    LOG.info("[缓存] 检查 %d 张训练图片缓存（%d px）...", len(paths), input_size)
    (cache_root / encoding.PREPROCESSING_VERSION / str(input_size)).mkdir(
        parents=True, exist_ok=True
    )
    with (
        ThreadPoolExecutor(max_workers=4) as pool,
        tqdm(
            pool.map(convert, paths),
            total=len(paths),
            desc=f"[缓存] {input_size}px",
            unit="img",
            file=sys.stderr,
            dynamic_ncols=False,
            ncols=96,
            mininterval=0.5,
            leave=True,
            disable=False,
        ) as progress,
    ):
        for generated in progress:
            report["generated" if generated else "reused"] += 1
            progress.set_postfix(
                复用=report["reused"],
                新生成=report["generated"],
                refresh=False,
            )
    LOG.info(
        "[缓存] 就绪：复用 %d 张，新生成 %d 张", report["reused"], report["generated"]
    )
    return report


def _encode_rows(
    rows: Sequence[SnapshotRow],
    library_root: Path,
    encoder: encoding.Encoder,
    config: BaselineConfig,
    cache_root: Path | None,
    *,
    feature_mode: str = encoding.FEATURE_MODE_V2,
    split_name: str = "split",
    cache_encoder_id: str | None = None,
) -> torch.Tensor:
    feature_dim = encoding.feature_dim_for_encoder(encoder, feature_mode)
    features = torch.empty((len(rows), feature_dim), dtype=torch.float32)
    if not rows:
        return features
    missing_indices: list[int] = []
    cache_paths: dict[int, Path] = {}
    reused = 0
    encoder_cache_key = cache_encoder_id or encoder.identity
    if cache_root is not None:
        for index, row in enumerate(rows):
            feat_path = encoding.feature_cache_file(
                cache_root, encoder_cache_key, feature_mode, config.input_size, row.sha256
            )
            cached = encoding.read_cached_feature(feat_path, feature_dim)
            if cached is not None:
                features[index] = cached
                reused += 1
            else:
                missing_indices.append(index)
                cache_paths[index] = feat_path
    else:
        missing_indices = list(range(len(rows)))

    split_labels = {"train": "训练集", "val": "验证集", "calibration": "校准集"}
    split_label = split_labels.get(split_name, split_name)
    LOG.info(
        "[特征] %s：%d 张（复用特征 %d，待编码 %d）",
        split_label,
        len(rows),
        reused,
        len(missing_indices),
    )
    if not missing_indices:
        return features

    transform = encoding.image_transform(config.input_size)
    paths = _source_paths([rows[i] for i in missing_indices], library_root)

    def load_one(index: int) -> torch.Tensor:
        row = rows[index]
        try:
            path = paths[row.sha256]
            if cache_root is None:
                _, pixels = encoding.read_image(path, transform, row.sha256)
                return pixels
            return encoding.read_training_image(
                path, row.sha256, cache_root, config.input_size, transform
            )
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise ProjectError(f"Cannot encode snapshot asset {row.sha256}: {error}") from error

    encode_batch = config.batch_size
    with (
        ThreadPoolExecutor(max_workers=4) as pool,
        tqdm(
            total=len(missing_indices),
            desc=f"[特征] {split_label}编码",
            unit="img",
            file=sys.stderr,
            dynamic_ncols=False,
            ncols=96,
            mininterval=0.5,
            leave=True,
            disable=len(missing_indices) <= encode_batch,
        ) as progress,
    ):
        for start in range(0, len(missing_indices), encode_batch):
            chunk = missing_indices[start : start + encode_batch]
            batch = list(pool.map(load_one, chunk))
            vectors = encoding.stack_features(encoder, batch, feature_mode=feature_mode)
            for offset, index in enumerate(chunk):
                vec = vectors[offset]
                features[index] = vec
                if index in cache_paths:
                    encoding.write_cached_feature(cache_paths[index], vec)
            progress.update(len(chunk))
    return features
