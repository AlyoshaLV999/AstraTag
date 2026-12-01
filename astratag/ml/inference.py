"""Generate review-only tag proposals without changing catalog state."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterable, Iterator, Mapping, Sized
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import Literal

import torch
from torch import nn
from tqdm import tqdm

from ..library.models import OUT_OF_TAG
from . import encoding
from .artifacts import ARTIFACT_FORMAT_V1, MetricMultiLabelHead, read_artifact

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Prediction:
    path: Path
    sha256: str | None
    model_version: str
    threshold_version: str
    scores: dict[int, float]
    status: str
    error: str = ""


type _LoadedItem = (
    tuple[Literal["cached"], str, torch.Tensor, Path | None]
    | tuple[Literal["decoded"], str, torch.Tensor, Path | None]
    | tuple[Literal["error"], str | None, str, None]
)


def predict(
    image_paths: Iterable[Path],
    *,
    checkpoint_path: Path,
    device: str = "auto",
    batch_size: int = 16,
    local_files_only: bool = False,
    fallback_candidates: int = 0,
    active_tag_ids: set[int] | None = None,
    cache_root: Path | None = None,
    known_shas: Mapping[Path, str] | None = None,
    progress_desc: str | None = None,
) -> Iterator[Prediction]:
    """Yield calibrated proposals and explicit abstentions or decode failures in input order."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Inference batch size must be a positive integer")
    if type(fallback_candidates) is not int or fallback_candidates < 0:
        raise ValueError("Fallback candidate count must be a nonnegative integer")
    artifact = read_artifact(checkpoint_path)
    encoder_info = artifact["encoder"]
    if encoder_info["preprocessing"] != encoding.PREPROCESSING_VERSION:
        raise ValueError("Unsupported preprocessing version in model artifact")

    target_device = encoding.choose_device(device)
    has_lora = "lora_config" in artifact and "lora_state" in artifact
    encoder_kwargs = (
        {"lora_config": artifact["lora_config"], "lora_state": artifact["lora_state"]}
        if has_lora
        else {}
    )
    encoder = encoding.load_encoder(
        encoder_info["name"],
        encoder_info["revision"],
        device=target_device,
        local_files_only=local_files_only,
        **encoder_kwargs,
    )
    if (
        encoder.identity != encoder_info["identity"]
        or encoder.hidden_size != encoder_info["hidden_size"]
    ):
        raise ValueError("Loaded encoder differs from the frozen model artifact")
    cache_encoder_id = (
        f"{encoder.identity}+lora:{artifact['model_version'][:16]}"
        if has_lora
        else encoder.identity
    )
    tag_ids = [tag["id"] for tag in artifact["tags"]]
    is_v1 = artifact["format"] == ARTIFACT_FORMAT_V1
    feature_mode = encoder_info.get(
        "feature_mode", encoding.FEATURE_MODE_V1 if is_v1 else encoding.FEATURE_MODE_V2
    )
    feature_dim = encoding.feature_dim_for_encoder(encoder, feature_mode)
    input_size = int(encoder_info["input_size"])
    prototypes: torch.Tensor | None = None
    sim_gates: torch.Tensor | None = None
    if is_v1:
        head: nn.Module = nn.Linear(encoder.hidden_size, len(tag_ids)).eval().to(target_device)
        head.load_state_dict(artifact["head_state"], strict=True)
    else:
        hc = artifact["head_config"]
        head = MetricMultiLabelHead(
            int(hc["feature_dim"]),
            len(tag_ids),
            hidden_dim=int(hc["hidden_dim"]),
            embed_dim=int(hc["embed_dim"]),
            dropout=float(hc.get("dropout", 0.0)),
            scale=float(hc.get("scale", 16.0)),
        ).eval().to(target_device)
        head.load_state_dict(artifact["head_state"], strict=True)
        prototypes = artifact["prototypes"].to(device=target_device, dtype=torch.float32)
        sim_gates = artifact["similarity_thresholds"].to(device=target_device, dtype=torch.float32)
    transform = encoding.image_transform(input_size)
    model_version, threshold_version = artifact["model_version"], artifact["threshold_version"]
    active_columns = {
        column: tag
        for column, tag in enumerate(artifact["tags"])
        if active_tag_ids is None or tag["id"] in active_tag_ids
    }
    ready_columns = {
        column: artifact["thresholds"][str(tag["id"])]["threshold"]
        for column, tag in active_columns.items()
        if artifact["thresholds"][str(tag["id"])]["status"] == "ready"
    }
    fallback_columns = (
        [
            column
            for column, tag in active_columns.items()
            if not (tag["namespace"] == "" and tag["name"].casefold() == OUT_OF_TAG.casefold())
            and artifact["thresholds"][str(tag["id"])]["status"] != "no_training_support"
        ]
        if fallback_candidates
        else []
    )
    need_scoring = bool(ready_columns or fallback_columns)

    def load_one(path: Path) -> _LoadedItem:
        expected = known_shas.get(path) if known_shas is not None else None
        if cache_root is not None and expected is not None and need_scoring:
            feat_path = encoding.feature_cache_file(
                cache_root, cache_encoder_id, feature_mode, input_size, expected
            )
            if path.is_file():
                cached_vec = encoding.read_cached_feature(feat_path, feature_dim)
                if cached_vec is not None:
                    return ("cached", expected, cached_vec, feat_path)
        try:
            digest, pixels = encoding.read_image(path, transform, expected)
        except (OSError, ValueError, encoding.ImageReadError) as error:
            return ("error", getattr(error, "sha256", None), str(error), None)
        feat_path = (
            encoding.feature_cache_file(
                cache_root, cache_encoder_id, feature_mode, input_size, digest
            )
            if cache_root is not None
            else None
        )
        if feat_path is not None and need_scoring:
            cached_vec = encoding.read_cached_feature(feat_path, feature_dim)
            if cached_vec is not None:
                return ("cached", digest, cached_vec, feat_path)
        return ("decoded", digest, pixels, feat_path)

    workers = min(8, max(2, os.cpu_count() or 4))
    cached_hits = 0
    encoded_new = 0
    total_images = len(image_paths) if isinstance(image_paths, Sized) else None
    with (
        ThreadPoolExecutor(max_workers=workers) as pool,
        tqdm(
            total=total_images,
            desc=progress_desc or "",
            unit="img",
            file=sys.stderr,
            dynamic_ncols=False,
            ncols=96,
            mininterval=0.5,
            leave=True,
            disable=not progress_desc,
        ) as progress,
    ):
        batch_iter = iter(batched(image_paths, batch_size))
        try:
            current_paths = tuple(next(batch_iter))
        except StopIteration:
            return
        current_futures: list[Future[_LoadedItem]] = [
            pool.submit(load_one, path) for path in current_paths
        ]
        pending_writes: list[Future[None]] = []

        while True:
            try:
                next_paths: tuple[Path, ...] | None = tuple(next(batch_iter))
            except StopIteration:
                next_paths = None
            # Submit next batch's CPU decode / cache read before GPU runs on current batch.
            next_futures = (
                [pool.submit(load_one, path) for path in next_paths]
                if next_paths is not None
                else []
            )

            loaded = [future.result() for future in current_futures]
            digests: dict[int, str] = {}
            failures: dict[int, Prediction] = {}
            valid_indices: list[int] = []
            cached_map: dict[int, torch.Tensor] = {}
            decode_indices: list[int] = []
            decode_images: list[torch.Tensor] = []
            decode_feat_paths: list[Path | None] = []

            for index, (path, item) in enumerate(zip(current_paths, loaded, strict=True)):
                kind = item[0]
                if kind == "error":
                    failures[index] = Prediction(
                        path,
                        item[1],
                        model_version,
                        threshold_version,
                        {},
                        "error",
                        item[2],
                    )
                elif kind == "cached":
                    digests[index] = item[1]
                    valid_indices.append(index)
                    cached_map[index] = item[2]
                    cached_hits += 1
                else:
                    digests[index] = item[1]
                    valid_indices.append(index)
                    decode_indices.append(index)
                    decode_images.append(item[2])
                    decode_feat_paths.append(item[3])

            rows: dict[int, list[float]] = {}
            sim_passed: dict[int, list[bool]] = {}
            if valid_indices and need_scoring:
                if decode_images:
                    encoded = encoding.stack_features(
                        encoder, decode_images, feature_mode=feature_mode
                    )
                    encoded_new += len(decode_images)
                    for idx, vec, feat_path in zip(
                        decode_indices, encoded, decode_feat_paths, strict=True
                    ):
                        cached_map[idx] = vec
                        if feat_path is not None:
                            pending_writes.append(
                                pool.submit(encoding.write_cached_feature, feat_path, vec.clone())
                            )
                batch_features = torch.stack([cached_map[idx] for idx in valid_indices])
                with torch.inference_mode():
                    gpu_features = batch_features.to(
                        target_device, non_blocking=target_device.type == "cuda"
                    )
                    if is_v1:
                        scores = head(gpu_features).sigmoid().cpu()
                        passed = torch.ones_like(scores, dtype=torch.bool)
                    else:
                        assert prototypes is not None and sim_gates is not None
                        embeddings, logits = head(gpu_features)
                        scores = logits.sigmoid().cpu()
                        sims = embeddings.float() @ prototypes.T
                        passed = (sims >= sim_gates.unsqueeze(0)).cpu()
                if not torch.isfinite(scores).all():
                    raise ValueError("Non-finite multi-label model scores")
                rows = dict(zip(valid_indices, scores.tolist(), strict=True))
                sim_passed = dict(zip(valid_indices, passed.tolist(), strict=True))

            # Drain completed background feature writes periodically to bound memory.
            if len(pending_writes) >= 128:
                for write_future in pending_writes:
                    write_future.result()
                pending_writes.clear()

            for index, path in enumerate(current_paths):
                if index in failures:
                    yield failures[index]
                    continue
                row = rows.get(index, [])
                gate_row = sim_passed.get(index, [])
                scores_by_id = {
                    tag_ids[column]: row[column]
                    for column, cutoff in ready_columns.items()
                    if row and row[column] >= cutoff and (not gate_row or gate_row[column])
                }
                status = "ready" if scores_by_id else "review"
                if row and not scores_by_id and fallback_columns:
                    ranked = sorted(fallback_columns, key=lambda column: row[column], reverse=True)
                    scores_by_id = {
                        tag_ids[column]: row[column] for column in ranked[:fallback_candidates]
                    }
                yield Prediction(
                    path,
                    digests[index],
                    model_version,
                    threshold_version,
                    scores_by_id,
                    status,
                )
            progress.update(len(current_paths))
            progress.set_postfix(缓存=cached_hits, 新编码=encoded_new, refresh=False)

            if next_paths is None:
                break
            current_paths = next_paths
            current_futures = next_futures

        for write_future in pending_writes:
            write_future.result()

    if cache_root is not None and (cached_hits or encoded_new):
        LOG.info("[推理特征] 复用缓存 %d 张，新编码 %d 张", cached_hits, encoded_new)
