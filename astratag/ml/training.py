"""Fit a baseline or selectively update a frozen encoder's multi-label head."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from tqdm import tqdm

from ..core.common import ProjectError, atomic_torch_save
from . import encoding
from .artifacts import (
    ARTIFACT_FORMAT,
    ARTIFACT_FORMAT_V1,
    CHECKPOINT_FORMAT,
    MetricMultiLabelHead,
    load_weights,
    metric_head_config,
    read_artifact,
    stamp_artifact,
)
from .features import (
    Observations,
    _encode_rows,
    _observations,
    _source_paths,
    _supported_rows,
    _two_classes,
    prepare_cache,
)
from .incremental import IncrementalUpdate, learned_columns
from .metrics import (
    asymmetric_masked_loss,
    build_class_prototypes,
    calibrate_thresholds,
    masked_bce,
    ranking_report,
)
from .replay import (
    ReplayPriority,
    build_replay_priority,
    format_replay_priority_note,
    ready_tag_ids_from_artifact,
    resolve_ready_tag_ids,
    select_replay_indices,
)
from .snapshot import Snapshot, SnapshotRow, load_snapshot, write_snapshot
from .summary import _write_report, format_training_summary_markdown

__all__ = [
    "BaselineConfig",
    "Observations",
    "ReplayPriority",
    "build_replay_priority",
    "format_training_summary_markdown",
    "prepare_cache",
    "ready_tag_ids_from_artifact",
    "select_replay_indices",
    "train",
    "training_lock",
]

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class BaselineConfig:
    model_name: str = field(default_factory=encoding.default_encoder_name)
    revision: str | None = None
    input_size: int = 256
    batch_size: int = 16
    epochs: int = 30
    learning_rate: float = 0.001
    weight_decay: float = 0.02
    seed: int = 3407
    device: str = "auto"
    threshold_precision: float = 0.95
    min_calibration_support: int = 4
    local_files_only: bool = False
    lora_blocks: int = 0
    lora_rank: int = 16
    lora_alpha: int = 32
    grad_accum: int = 1
    reuse_existing_lora: bool = False
    ready_replay_ratio: float = 1.0
    ready_replay_min: int = 20
    ready_replay_max: int = 120
    early_stopping_patience: int = 0
    deferred_calibration: bool = True

    def validate(self) -> None:
        for name in (
            "input_size",
            "batch_size",
            "epochs",
            "min_calibration_support",
            "lora_rank",
            "lora_alpha",
            "grad_accum",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "lora_blocks",
            "ready_replay_min",
            "ready_replay_max",
            "early_stopping_patience",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.ready_replay_max > 0 and self.ready_replay_max < self.ready_replay_min:
            raise ValueError("ready_replay_max must be 0 or >= ready_replay_min")
        if (
            type(self.ready_replay_ratio) not in (int, float)
            or not math.isfinite(self.ready_replay_ratio)
            or not 0.0 <= float(self.ready_replay_ratio) <= 1.0
        ):
            raise ValueError("ready_replay_ratio must be a finite number in [0, 1]")
        if type(self.reuse_existing_lora) is not bool:
            raise ValueError("reuse_existing_lora must be a boolean")
        if type(self.deferred_calibration) is not bool:
            raise ValueError("deferred_calibration must be a boolean")
        if self.input_size % 16:
            raise ValueError("DINOv3 ViT input size must be a multiple of 16")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63 - self.epochs:
            raise ValueError("Seed must be a nonnegative integer that accommodates epoch offsets")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Weight decay must be finite and nonnegative")
        precision = self.threshold_precision
        if type(precision) not in (int, float) or not 0 < precision <= 1:
            raise ValueError("Target observed precision must be in (0, 1]")


def _resolve_replay_priority(
    snapshot: Snapshot,
    training_rows: Sequence[SnapshotRow],
    *,
    initial: Mapping[str, Any] | None,
    initialize_from: Path | None,
    prior_snapshot: Snapshot | None,
    replay_priority: ReplayPriority | None,
    checkpoint: Mapping[str, Any] | None,
) -> ReplayPriority:
    """Resolve replay priority tiers from checkpoint, caller override, or prior snapshot delta."""
    if checkpoint is not None and "replay_priority" in checkpoint:
        return ReplayPriority.from_dict(checkpoint.get("replay_priority"))
    if replay_priority is not None:
        return replay_priority
    resolved_prior = prior_snapshot
    if resolved_prior is None and initial is not None and initialize_from is not None:
        sibling = initialize_from.parent / "snapshot.json"
        if sibling.is_file():
            try:
                loaded = load_snapshot(sibling)
            except (OSError, ValueError):
                loaded = None
            if (
                loaded is not None
                and loaded.catalog_id == snapshot.catalog_id
                and loaded.sha256 == initial.get("snapshot_sha256")
            ):
                resolved_prior = loaded
    if resolved_prior is None:
        return ReplayPriority()
    return build_replay_priority(
        training_rows,
        resolved_prior,
        current_tag_ids={tag.id for tag in snapshot.tags},
    )


def _lora_state_digest(
    lora_config: Mapping[str, Any], lora_state: Mapping[str, torch.Tensor]
) -> str:
    digest = hashlib.sha256()
    digest.update(str(sorted(lora_config.items())).encode("utf-8"))
    for name, tensor in sorted(lora_state.items()):
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
        arr = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(arr))
    return digest.hexdigest()


@contextmanager
def training_lock(path: Path) -> Iterator[None]:
    """Serialize training writers; the OS releases the lock on process exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if not handle.tell():
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ProjectError(f"Another training process holds the lock: {path}") from error
        yield


def _read_resume(
    run_dir: Path, snapshot: Snapshot, config: BaselineConfig, device: torch.device, resume: bool
) -> dict[str, Any] | None:
    checkpoint_path = run_dir / "latest.pt"
    if not checkpoint_path.exists():
        if resume or (run_dir / "best.pt").exists():
            raise ValueError(f"No resumable checkpoint found: {checkpoint_path}")
        return None
    if not resume:
        raise ValueError(f"Run already exists at {run_dir}; use resume or a separate directory")
    checkpoint = load_weights(checkpoint_path)
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("Invalid multi-label resume checkpoint")
    if checkpoint["snapshot_sha256"] != snapshot.sha256:
        raise ValueError("Resume requires the same immutable snapshot")
    differing = {
        name for name, value in asdict(config).items() if value != checkpoint["config"][name]
    }
    if differing - {"epochs", "local_files_only"} or checkpoint["device"] != str(device):
        raise ValueError(
            "Resume requires the same config and resolved device except epoch limit and cache-only access"
        )
    if config.epochs < checkpoint["epoch"]:
        raise ValueError("Epoch limit cannot be less than the saved epoch")
    return checkpoint


def _initialize_prior_biases(
    head: MetricMultiLabelHead,
    observation: Observations,
    trained: torch.Tensor,
    *,
    skip_columns: set[int] | None = None,
) -> None:
    """Initialize newly trained tag biases to empirical log-odds priors."""
    if len(observation.rows) < 16:
        return
    skip = skip_columns or set()
    with torch.no_grad():
        for column in trained.nonzero(as_tuple=True)[0].tolist():
            if column in skip:
                continue
            obs = observation.known[:, column]
            truth = observation.targets[obs, column].bool()
            n_pos = int(truth.sum())
            n_neg = int((~truth).sum())
            if n_pos and n_neg:
                prior_logit = max(-6.0, min(-1.0, math.log((n_pos + 1.0) / (n_neg + 1.0))))
                head.bias[column].fill_(prior_logit)


def _step_epoch(
    head: MetricMultiLabelHead,
    optimizer: torch.optim.Optimizer,
    observation: Observations,
    features: torch.Tensor,
    known: torch.Tensor,
    config: BaselineConfig,
    epoch: int,
    *,
    ready_tag_ids: set[int] | None = None,
    replay_priority: ReplayPriority | None = None,
) -> float:
    head.train()
    rng = torch.Generator().manual_seed(config.seed + epoch)
    if ready_tag_ids and config.ready_replay_ratio < 1.0:
        replay_list = select_replay_indices(
            observation.rows,
            ready_tag_ids,
            ratio=config.ready_replay_ratio,
            min_per_tag=config.ready_replay_min,
            max_per_tag=config.ready_replay_max,
            rng=rng,
            priority=replay_priority,
        )
        candidate_indices = torch.as_tensor(replay_list, dtype=torch.long)
        indices = candidate_indices[known[candidate_indices].any(dim=1)]
    else:
        indices = known.any(dim=1).nonzero(as_tuple=True)[0]
    permutation = indices[torch.randperm(len(indices), generator=rng)]
    device = head.weight.device
    use_asl = len(observation.rows) >= 16
    head_batch = max(config.batch_size, 64) if len(observation.rows) >= 128 else config.batch_size
    active_cols = max(1, int(known.any(dim=0).sum()))
    loss_total = 0.0
    count = 0
    batches = permutation.split(head_batch)
    with tqdm(
        batches,
        total=len(batches),
        desc=f"Epoch {epoch:2d}/{config.epochs} [特征训练]",
        unit="batch",
        file=sys.stderr,
        dynamic_ncols=False,
        ncols=96,
        mininterval=0.5,
        leave=True,
        disable=len(batches) <= 1,
    ) as progress:
        for batch in progress:
            batch_known = known[batch]
            pairs = int(batch_known.sum())
            optimizer.zero_grad(set_to_none=True)
            _, logits = head(features[batch].to(device))
            batch_targets = observation.targets[batch].to(device)
            batch_mask = batch_known.to(device)
            raw_loss = masked_bce(logits, batch_targets, batch_mask)
            if not torch.isfinite(raw_loss):
                raise ProjectError("Non-finite loss while fitting the multi-label head")
            if use_asl:
                step_loss = asymmetric_masked_loss(
                    logits, batch_targets, batch_mask, gamma_neg=2.0, gamma_pos=0.0, clip=0.02
                ) * min(active_cols, 24)
                step_loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            else:
                raw_loss.backward()
            optimizer.step()
            loss_total += raw_loss.item() * pairs
            count += pairs
            progress.set_postfix(loss=f"{loss_total / count:.4f}", refresh=False)
    return loss_total / count


def _forward_features(
    head: MetricMultiLabelHead, features: torch.Tensor, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    head.eval()
    eval_batch = max(batch_size, 128)
    device = head.weight.device
    if len(features) == 0:
        return (
            torch.empty((0, head.embed_dim), dtype=torch.float32),
            torch.empty((0, head.weight.shape[0]), dtype=torch.float32),
        )
    embed_parts: list[torch.Tensor] = []
    logit_parts: list[torch.Tensor] = []
    with torch.inference_mode():
        for batch in features.split(eval_batch):
            embeddings, logits = head(batch.to(device))
            embed_parts.append(embeddings.cpu())
            logit_parts.append(logits.cpu())
    return torch.cat(embed_parts, dim=0), torch.cat(logit_parts, dim=0)


def _head_state(head: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in head.state_dict().items()}


def _new_artifact(
    snapshot: Snapshot,
    encoder: dict[str, object],
    head: MetricMultiLabelHead,
    head_config: dict[str, int | float],
    epoch: int,
    validation: dict[str, object],
    training: Observations,
    train_features: torch.Tensor,
    val_obs: Observations,
    val_features: torch.Tensor,
    calibration: Observations,
    cal_features: torch.Tensor,
    trained: torch.Tensor,
    config: BaselineConfig,
    lora_config: Mapping[str, Any] | None = None,
    lora_state: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    train_embeddings, _ = _forward_features(head, train_features, config.batch_size)
    val_embeddings, val_logits = _forward_features(head, val_features, config.batch_size)
    prototypes, similarity_thresholds = build_class_prototypes(
        train_embeddings,
        training.targets,
        training.known,
        trained,
        val_embeddings=val_embeddings,
        val_targets=val_obs.targets,
        val_known=val_obs.known,
    )
    cal_embeddings, cal_logits = _forward_features(head, cal_features, config.batch_size)
    if len(val_obs.rows) + len(calibration.rows) >= 32 and len(calibration.rows) > 0:
        eval_embeddings = torch.cat((val_embeddings, cal_embeddings), dim=0)
        eval_logits = torch.cat((val_logits, cal_logits), dim=0)
        eval_targets = torch.cat((val_obs.targets, calibration.targets), dim=0)
        eval_known = torch.cat((val_obs.known, calibration.known), dim=0)
        eval_groups = [row.group_id for row in (*val_obs.rows, *calibration.rows)]
    else:
        eval_embeddings = cal_embeddings
        eval_logits = cal_logits
        eval_targets = calibration.targets
        eval_known = calibration.known
        eval_groups = [row.group_id for row in calibration.rows]
    if len(eval_embeddings) > 0:
        eval_sims = eval_embeddings @ prototypes.T
        gated_logits = eval_logits.masked_fill(
            eval_sims < similarity_thresholds.unsqueeze(0), -20.0
        )
    else:
        gated_logits = eval_logits
    thresholds = calibrate_thresholds(
        gated_logits,
        eval_targets,
        eval_known,
        eval_groups,
        [tag.id for tag in snapshot.tags],
        trained,
        precision=config.threshold_precision,
        min_support=config.min_calibration_support,
    )
    state = _head_state(head)
    untrained = ~trained
    if bool(untrained.any()):
        state["weight"][untrained] = 0.0
        state["bias"][untrained] = -10.0
    artifact = {
        "format": ARTIFACT_FORMAT,
        "snapshot_sha256": snapshot.sha256,
        "catalog_id": snapshot.catalog_id,
        "encoder": encoder,
        "head_config": head_config,
        "tags": [asdict(tag) for tag in snapshot.tags],
        "selected_epoch": epoch,
        "validation": validation,
        "head_state": state,
        "prototypes": prototypes,
        "similarity_thresholds": similarity_thresholds,
        "thresholds": thresholds,
        "calibration_policy": {
            "target_observed_precision": config.threshold_precision,
            "min_accepted_known_groups": config.min_calibration_support,
        },
    }
    if lora_config is not None and lora_state is not None:
        artifact["lora_config"] = dict(lora_config)
        artifact["lora_state"] = {
            name: tensor.detach().cpu().clone() for name, tensor in lora_state.items()
        }
    return artifact


def train(
    snapshot: Snapshot,
    *,
    library_root: Path,
    run_dir: Path,
    config: BaselineConfig,
    resume: bool = False,
    initialize_from: Path | None = None,
    cache_root: Path | None = None,
    update_tag_ids: set[int] | None = None,
    on_best_saved: Callable[[Path], None] | None = None,
    compare_artifact: Mapping[str, Any] | None = None,
    prior_snapshot: Snapshot | None = None,
    replay_priority: ReplayPriority | None = None,
) -> dict[str, Any]:
    """Fit a snapshot, optionally changing only specified rows of a compatible prior model."""
    config.validate()
    if resume and (initialize_from is not None or update_tag_ids is not None):
        raise ValueError("Resume uses the initial model and label selection saved in the run")
    with training_lock(run_dir / ".lock"):
        return _train_locked(
            snapshot,
            library_root,
            run_dir,
            config,
            resume=resume,
            initialize_from=initialize_from,
            cache_root=cache_root,
            update_tag_ids=update_tag_ids,
            on_best_saved=on_best_saved,
            compare_artifact=compare_artifact,
            prior_snapshot=prior_snapshot,
            replay_priority=replay_priority,
        )


def _train_locked(
    snapshot: Snapshot,
    library_root: Path,
    run_dir: Path,
    config: BaselineConfig,
    *,
    resume: bool,
    initialize_from: Path | None,
    cache_root: Path | None,
    update_tag_ids: set[int] | None,
    on_best_saved: Callable[[Path], None] | None = None,
    compare_artifact: Mapping[str, Any] | None = None,
    prior_snapshot: Snapshot | None = None,
    replay_priority: ReplayPriority | None = None,
) -> dict[str, Any]:
    started_at = time.monotonic()
    device = encoding.choose_device(config.device)
    checkpoint = _read_resume(run_dir, snapshot, config, device, resume)
    initial = read_artifact(initialize_from) if initialize_from is not None else None
    if checkpoint is not None and checkpoint.get("incremental") is not None:
        update_tag_ids = set(checkpoint["incremental"]["tag_ids"])
        initial = checkpoint["incremental"]["parent"]
    if initial is not None and initial["catalog_id"] != snapshot.catalog_id:
        raise ValueError("Initial model belongs to another catalog")
    previous_for_summary = compare_artifact if compare_artifact is not None else initial
    training, validation, calibration = (
        _observations(snapshot, split) for split in ("train", "val", "calibration")
    )
    train_support, val_support = _two_classes(training), _two_classes(validation)
    is_shared = initial is None or initial.get("format") != ARTIFACT_FORMAT_V1
    update = (
        IncrementalUpdate.plan(
            snapshot,
            update_tag_ids,
            initial,
            train_support,
            val_support,
            shared_representation=is_shared,
        )
        if update_tag_ids is not None
        else None
    )
    trained = update.trained if update is not None else train_support
    evaluable = trained & val_support
    if snapshot.evidence_policy is not None:
        # Each trial head needs independent validation evidence for both polarities.
        trained = evaluable
    LOG.info(
        "[1/4 准备数据] 标签 %d/%d 可训练（%d 个含验证支持） | 样本：训练 %d / 验证 %d / 校准 %d",
        int(trained.sum()),
        len(snapshot.tags),
        int(evaluable.sum()),
        len(training.rows),
        len(validation.rows),
        len(calibration.rows),
    )
    if update is not None and not bool(trained.any()):
        if initial is None:
            raise ValueError(
                "At least one selected tag needs confirmed positives and negatives in both "
                "the training and validation splits"
            )
        write_snapshot(snapshot, run_dir / "snapshot.json")
        return _write_report(
            run_dir,
            snapshot,
            initial,
            [],
            outcomes=update.outcomes,
            previous_artifact=previous_for_summary,
        )
    if not bool(trained.any()):
        if snapshot.evidence_policy is not None:
            raise ValueError(
                "Training needs a character with labeled positives and negatives "
                "in both training and validation."
            )
        raise ValueError(
            "Training needs at least one tag with known positive and negative examples. "
            "Review some images and confirm when a selected tag is absent."
        )
    if not bool(evaluable.any()):
        raise ValueError(
            "Validation needs known positives and negatives for at least one train-supported tag"
        )
    training, validation, calibration = (
        _supported_rows(observations, trained)
        for observations in (training, validation, calibration)
    )

    write_snapshot(snapshot, run_dir / "snapshot.json")
    start = 1
    best = None
    history: list[dict[str, object]] = []
    if checkpoint is not None:
        start = checkpoint["epoch"] + 1
        history = checkpoint["history"]
        best = checkpoint["best_artifact"]
        # A crash after the latest checkpoint may leave a stale or missing best artifact.
        if best is not None:
            atomic_torch_save(run_dir / "best.pt", best)
        if start > config.epochs and best is not None:
            return _write_report(
                run_dir, snapshot, best, history, previous_artifact=previous_for_summary
            )

    resolved_priority = (
        _resolve_replay_priority(
            snapshot,
            training.rows,
            initial=initial,
            initialize_from=initialize_from,
            prior_snapshot=prior_snapshot,
            replay_priority=replay_priority,
            checkpoint=checkpoint,
        )
        if config.ready_replay_ratio < 1.0
        else ReplayPriority()
    )

    requested_revision = config.revision
    if cache_root is not None:
        # Train from verified cache only: reuse existing entries, build any that are missing.
        prepare_cache(
            (*training.rows, *validation.rows, *calibration.rows),
            library_root,
            cache_root,
            config.input_size,
        )
    if config.lora_blocks > 0:
        from .lora_trainer import run_lora_training

        all_rows = (*training.rows, *validation.rows, *calibration.rows)
        source_paths = _source_paths(all_rows, library_root)
        best, history = run_lora_training(
            snapshot,
            run_dir=run_dir,
            config=config,
            device=device,
            training_obs=training,
            validation_obs=validation,
            calibration_obs=calibration,
            source_paths=source_paths,
            cache_root=cache_root,
            trained=trained,
            update=update,
            update_tag_ids=update_tag_ids,
            initial=initial,
            checkpoint=checkpoint,
            on_best_saved=on_best_saved,
            replay_priority=resolved_priority,
        )
        return _write_report(
            run_dir,
            snapshot,
            best,
            history,
            elapsed_seconds=time.monotonic() - started_at,
            previous_artifact=previous_for_summary,
        )
    if checkpoint is not None:
        requested_revision = checkpoint["encoder"]["revision"]
    elif update is not None and initial is not None:
        requested_revision = initial["encoder"]["revision"]
    reused_lora_config: Mapping[str, Any] | None = None
    reused_lora_state: Mapping[str, torch.Tensor] | None = None
    if config.reuse_existing_lora:
        if initial is not None and "lora_config" in initial and "lora_state" in initial:
            reused_lora_config = initial["lora_config"]
            reused_lora_state = initial["lora_state"]
            LOG.info(
                "[2/4 提取特征] 编码器：%s | 复用已有 LoRA（最后 %d 层，冻结主干仅精修分类头） | 分辨率：%d px | 设备：%s",
                config.model_name,
                len(reused_lora_config.get("blocks", ())),
                config.input_size,
                device,
            )
        else:
            LOG.info(
                "[2/4 提取特征] 未检测到可复用的已有 LoRA 权重，本次按冻结主干模式训练：%s | 分辨率：%d px | 设备：%s",
                config.model_name,
                config.input_size,
                device,
            )
    else:
        LOG.info(
            "[2/4 提取特征] 编码器：%s | 分辨率：%d px | 设备：%s",
            config.model_name,
            config.input_size,
            device,
        )
    encoder_kwargs: dict[str, Any] = (
        {"lora_config": reused_lora_config, "lora_state": reused_lora_state}
        if reused_lora_config is not None and reused_lora_state is not None
        else {}
    )
    encoder = encoding.load_encoder(
        config.model_name,
        requested_revision,
        device=device,
        local_files_only=config.local_files_only,
        **encoder_kwargs,
    )
    feature_mode = encoding.FEATURE_MODE_V2
    feature_dim = encoding.feature_dim_for_encoder(encoder, feature_mode)
    encoder_info = {
        "name": str(Path(config.model_name).expanduser().resolve())
        if Path(config.model_name).expanduser().is_dir()
        else config.model_name,
        "revision": encoder.revision,
        "identity": encoder.identity,
        "hidden_size": encoder.hidden_size,
        "input_size": config.input_size,
        "preprocessing": encoding.PREPROCESSING_VERSION,
        "feature_mode": feature_mode,
    }
    if checkpoint and checkpoint["encoder"] != encoder_info:
        raise ValueError("Encoder identity or preprocessing changed since this run began")
    if initial is not None and initial["encoder"] != encoder_info:
        raise ValueError("Initial model requires its original encoder and image resolution")
    cache_encoder_id = (
        f"{encoder.identity}+lora:{_lora_state_digest(reused_lora_config, reused_lora_state)[:16]}"
        if reused_lora_config is not None and reused_lora_state is not None
        else encoder.identity
    )
    features: dict[str, torch.Tensor] = {}
    for name, observations in zip(
        ("train", "val", "calibration"), (training, validation, calibration), strict=True
    ):
        features[name] = _encode_rows(
            observations.rows,
            library_root,
            encoder,
            config,
            cache_root,
            feature_mode=feature_mode,
            split_name=name,
            cache_encoder_id=cache_encoder_id,
        )
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    head_cfg = metric_head_config(feature_dim)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        head = MetricMultiLabelHead(
            int(head_cfg["feature_dim"]),
            len(snapshot.tags),
            hidden_dim=int(head_cfg["hidden_dim"]),
            embed_dim=int(head_cfg["embed_dim"]),
            dropout=float(head_cfg["dropout"]),
            scale=float(head_cfg["scale"]),
        ).to(device)
    loaded_columns: set[int] = set()
    compatible_initial = (
        initial is not None
        and initial.get("format") == ARTIFACT_FORMAT
        and initial.get("head_config") == head_cfg
    )
    if compatible_initial:
        assert initial is not None
        columns = learned_columns(initial)
        with torch.no_grad():
            proj_state = {
                key.removeprefix("proj."): value
                for key, value in initial["head_state"].items()
                if key.startswith("proj.")
            }
            head.proj.load_state_dict(proj_state, strict=True)
            for index, tag in enumerate(snapshot.tags):
                if (column := columns.get(tag.id)) is not None:
                    head.weight[index].copy_(initial["head_state"]["weight"][column])
                    head.bias[index].copy_(initial["head_state"]["bias"][column])
                    loaded_columns.add(index)
    tag_ids = [tag.id for tag in snapshot.tags]
    parent_logits = None
    parent_validation = None
    if update is not None and compatible_initial:
        _, parent_logits = _forward_features(head, features["val"], config.batch_size)
        parent_validation = ranking_report(
            parent_logits, validation.targets, validation.known, tag_ids, trained
        )
    _initialize_prior_biases(head, training, trained, skip_columns=loaded_columns)
    decay_params = [param for param in head.parameters() if param.ndim >= 2]
    no_decay_params = [param for param in head.parameters() if param.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
    )
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
    if len(training.rows) >= 16 and config.epochs >= 3:
        warmup_epochs = max(1, config.epochs // 10)
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.2, total_iters=warmup_epochs
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, config.epochs - warmup_epochs),
            eta_min=config.learning_rate * 0.05,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, [warmup, cosine], milestones=[warmup_epochs]
        )
    if checkpoint is not None:
        head.load_state_dict(checkpoint["head_state"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if scheduler is not None and checkpoint.get("scheduler_state") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state"])

    train_known = training.known & trained.unsqueeze(0)
    val_known = validation.known & evaluable
    best_selection = max(
        (
            (entry["val_macro_average_precision"], -entry.get("val_masked_bce", 0.0))
            for entry in history
        ),
        default=None,
    )
    ready_ids = resolve_ready_tag_ids(
        initial, checkpoint, ready_replay_ratio=config.ready_replay_ratio
    )
    if config.ready_replay_ratio < 1.0:
        if ready_ids:
            preview_rng = torch.Generator().manual_seed(config.seed)
            preview_count = len(
                select_replay_indices(
                    training.rows,
                    ready_ids,
                    ratio=config.ready_replay_ratio,
                    min_per_tag=config.ready_replay_min,
                    max_per_tag=config.ready_replay_max,
                    rng=preview_rng,
                    priority=resolved_priority,
                )
            )
            priority_note = format_replay_priority_note(
                training.rows,
                ready_ids,
                resolved_priority,
                ratio=config.ready_replay_ratio,
            )
            LOG.info(
                "[效率优化] 已达标标签(≥95%%)动态回放：%d 个标签按 %.0f%%（保底 %d / 封顶 %s）每轮重抽%s | 每轮约 %d / %d 张",
                len(ready_ids),
                config.ready_replay_ratio * 100,
                config.ready_replay_min,
                str(config.ready_replay_max) if config.ready_replay_max > 0 else "不限",
                priority_note,
                preview_count,
                len(training.rows),
            )
        else:
            LOG.info("[效率优化] 未检测到已有达标标签，本次按全量样本训练")
    LOG.info(
        "[3/4 开始训练] 共 %d 轮（从第 %d 轮起） | 批量 %d | 初始学习率 %g%s",
        config.epochs,
        start,
        config.batch_size,
        config.learning_rate,
        f" | 自动早停 {config.early_stopping_patience} 轮"
        if config.early_stopping_patience > 0
        else "",
    )
    epochs_without_improve = 0
    for epoch in range(start, config.epochs + 1):
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_loss = _step_epoch(
            head,
            optimizer,
            training,
            features["train"],
            train_known,
            config,
            epoch,
            ready_tag_ids=ready_ids,
            replay_priority=resolved_priority,
        )
        if scheduler is not None:
            scheduler.step()
        _, logits = _forward_features(head, features["val"], config.batch_size)
        validation_report = ranking_report(
            logits, validation.targets, validation.known, tag_ids, trained
        )
        score = validation_report["macro_average_precision"]
        assert isinstance(score, float)
        entry = {"epoch": epoch, "train_loss": train_loss, "val_macro_average_precision": score}
        val_loss = 0.0
        if update is not None:
            val_loss = masked_bce(logits, validation.targets, val_known).item()
            entry["val_masked_bce"] = val_loss
        history.append(entry)
        selection = (score, -val_loss)
        improved = best_selection is None or selection > best_selection
        if improved:
            best_selection = selection
            epochs_without_improve = 0
            best = _new_artifact(
                snapshot,
                encoder_info,
                head,
                head_cfg,
                epoch,
                validation_report,
                training,
                features["train"],
                validation,
                features["val"],
                calibration,
                features["calibration"],
                trained,
                config,
                lora_config=reused_lora_config,
                lora_state=reused_lora_state,
            )
            if update is not None:
                update.finish(
                    best,
                    logits=logits,
                    parent_logits=parent_logits,
                    targets=validation.targets,
                    known=validation.known,
                    tag_ids=tag_ids,
                    parent_validation=parent_validation,
                )
            stamp_artifact(best)
        else:
            epochs_without_improve += 1
        atomic_torch_save(
            run_dir / "latest.pt",
            {
                "format": CHECKPOINT_FORMAT,
                "snapshot_sha256": snapshot.sha256,
                "catalog_id": snapshot.catalog_id,
                "encoder": encoder_info,
                "config": asdict(config),
                "device": str(device),
                "torch_version": str(torch.__version__),
                "epoch": epoch,
                "head_state": _head_state(head),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
                "best_artifact": best,
                "history": history,
                "ready_tag_ids": sorted(ready_ids),
                "replay_priority": resolved_priority.to_dict(),
                "incremental": {"tag_ids": sorted(update_tag_ids), "parent": initial}
                if update_tag_ids is not None
                else None,
            },
        )
        if improved:
            atomic_torch_save(run_dir / "best.pt", best)
            if on_best_saved is not None:
                on_best_saved(run_dir)
        LOG.info(
            "Epoch %2d/%-2d | Loss %.4f | Val mAP %.4f | LR %.2e%s",
            epoch,
            config.epochs,
            train_loss,
            score,
            current_lr,
            "  ★ 新最佳" if improved else "",
        )
        if (
            config.early_stopping_patience > 0
            and epochs_without_improve >= config.early_stopping_patience
        ):
            LOG.info(
                "[早停] 验证集 Val mAP 已连续 %d 轮未刷新最佳（最高 %.4f），提前结束训练",
                epochs_without_improve,
                best_selection[0] if best_selection is not None else score,
            )
            break
    assert best is not None
    return _write_report(
        run_dir,
        snapshot,
        best,
        history,
        elapsed_seconds=time.monotonic() - started_at,
        previous_artifact=previous_for_summary,
    )
