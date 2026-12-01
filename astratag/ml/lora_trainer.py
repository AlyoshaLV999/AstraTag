"""End-to-end DINOv3 LoRA + metric multi-label trainer optimized for modern GPUs."""

from __future__ import annotations

import contextlib
import logging
import math
import os
import sys
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm

from ..core.common import IMAGENET_MEAN, IMAGENET_STD, amp_dtype, atomic_torch_save
from . import encoding
from .artifacts import (
    ARTIFACT_FORMAT,
    CHECKPOINT_FORMAT,
    MetricMultiLabelHead,
    metric_head_config,
    stamp_artifact,
)
from .lora_data import (
    ParameterEMA,
    _gpu_normalize_and_augment,
    _ImageStore,
    _rarity_sample_weights,
)
from .metrics import (
    asymmetric_masked_loss,
    build_class_prototypes,
    calibrate_thresholds,
    masked_bce,
    ranking_report,
)
from .replay import (
    ReplayPriority,
    format_replay_priority_note,
    resolve_ready_tag_ids,
    select_replay_indices,
)

if TYPE_CHECKING:
    from .features import Observations
    from .incremental import IncrementalUpdate
    from .snapshot import Snapshot
    from .training import BaselineConfig

LOG = logging.getLogger(__name__)


@torch.inference_mode()
def _eval_split(
    backbone: nn.Module,
    head: MetricMultiLabelHead,
    store: _ImageStore,
    feature_mode: str,
    batch_size: int,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
    pool: ThreadPoolExecutor | None,
    progress_desc: str | None = None,
    leave_progress: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return CPU (embeddings, logits) over an unaugmented split."""
    n = len(store.rows)
    if n == 0:
        return (
            torch.empty((0, head.embed_dim), dtype=torch.float32),
            torch.empty((0, head.weight.shape[0]), dtype=torch.float32),
        )
    backbone.eval()
    head.eval()
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype(device))
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    emb_chunks: list[torch.Tensor] = []
    logit_chunks: list[torch.Tensor] = []
    eval_bs = max(batch_size, 32) if device.type == "cuda" else batch_size
    starts = range(0, n, eval_bs)
    with tqdm(
        starts,
        total=len(starts),
        desc=progress_desc or "",
        unit="batch",
        file=sys.stderr,
        dynamic_ncols=False,
        ncols=96,
        mininterval=0.5,
        leave=leave_progress,
        disable=not progress_desc or len(starts) <= 1,
    ) as progress:
        for start in progress:
            indices = list(range(start, min(start + eval_bs, n)))
            uint8_batch = store.fetch_uint8_batch(indices, pool)
            pixels = _gpu_normalize_and_augment(uint8_batch, device, mean, std, augment=False)
            with autocast_ctx:
                hidden = backbone(pixel_values=pixels).last_hidden_state
            feats = encoding.pool_hidden_state(hidden, backbone, feature_mode=feature_mode)
            emb, logits = head(feats)
            emb_chunks.append(emb.float().cpu())
            logit_chunks.append(logits.float().cpu())
    return torch.cat(emb_chunks, dim=0), torch.cat(logit_chunks, dim=0)


def _build_lora_artifact(
    snapshot: Snapshot,
    encoder_info: dict[str, Any],
    backbone: nn.Module,
    lora_meta: dict[str, Any],
    head: MetricMultiLabelHead,
    head_config: dict[str, int | float],
    epoch: int,
    validation_report: dict[str, object],
    training_obs: Observations,
    train_store: _ImageStore,
    val_obs: Observations,
    val_store: _ImageStore,
    val_embeddings: torch.Tensor,
    val_logits: torch.Tensor,
    cal_obs: Observations,
    cal_store: _ImageStore,
    trained: torch.Tensor,
    config: BaselineConfig,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
    pool: ThreadPoolExecutor | None,
) -> dict[str, Any]:
    """Construct a complete calibrated model artifact from EMA weights."""
    # Sample up to 4,096 training rows for class prototype centers (plenty for tight L2 centroids!).
    if len(train_store.rows) > 4096:
        gen = torch.Generator().manual_seed(config.seed)
        perm = torch.randperm(len(train_store.rows), generator=gen)[:4096].sort().values.tolist()
        sub_rows = tuple(training_obs.rows[i] for i in perm)
        sub_targets = training_obs.targets[perm]
        sub_known = training_obs.known[perm]
        # Reuse existing RAM tensor slice without re-decoding!
        sub_store = _ImageStore((), {}, None, config.input_size, "proto")
        sub_store.rows = sub_rows
        if train_store.ram_tensor is not None:
            sub_store.ram_tensor = train_store.ram_tensor[perm]
        else:
            sub_store.paths = train_store.paths
            sub_store.cache_root = train_store.cache_root
        train_embeddings, _ = _eval_split(
            backbone,
            head,
            sub_store,
            encoding.FEATURE_MODE_V2,
            config.batch_size,
            device,
            mean,
            std,
            pool,
            progress_desc="[校准] 提取正样本原型",
            leave_progress=True,
        )
        proto_targets, proto_known = sub_targets, sub_known
    else:
        train_embeddings, _ = _eval_split(
            backbone,
            head,
            train_store,
            encoding.FEATURE_MODE_V2,
            config.batch_size,
            device,
            mean,
            std,
            pool,
            progress_desc="[校准] 提取正样本原型",
            leave_progress=True,
        )
        proto_targets, proto_known = training_obs.targets, training_obs.known

    prototypes, similarity_thresholds = build_class_prototypes(
        train_embeddings,
        proto_targets,
        proto_known,
        trained,
        val_embeddings=val_embeddings,
        val_targets=val_obs.targets,
        val_known=val_obs.known,
    )

    cal_embeddings, cal_logits = _eval_split(
        backbone,
        head,
        cal_store,
        encoding.FEATURE_MODE_V2,
        config.batch_size,
        device,
        mean,
        std,
        pool,
        progress_desc="[校准] 评估校准集特征",
        leave_progress=True,
    )
    # Pool held-out (val + calibration) splits for calibration when running on real datasets so
    # medium-support characters (15–80 images) have enough held-out groups for reliable cutoffs.
    if len(val_obs.rows) + len(cal_obs.rows) >= 32 and len(cal_obs.rows) > 0:
        eval_embeddings = torch.cat((val_embeddings, cal_embeddings), dim=0)
        eval_logits = torch.cat((val_logits, cal_logits), dim=0)
        eval_targets = torch.cat((val_obs.targets, cal_obs.targets), dim=0)
        eval_known = torch.cat((val_obs.known, cal_obs.known), dim=0)
        eval_groups = [row.group_id for row in (*val_obs.rows, *cal_obs.rows)]
    else:
        eval_embeddings = cal_embeddings
        eval_logits = cal_logits
        eval_targets = cal_obs.targets
        eval_known = cal_obs.known
        eval_groups = [row.group_id for row in cal_obs.rows]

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
    head_state = {name: tensor.detach().cpu().clone() for name, tensor in head.state_dict().items()}
    untrained = ~trained
    if bool(untrained.any()):
        head_state["weight"][untrained] = 0.0
        head_state["bias"][untrained] = -10.0

    return {
        "format": ARTIFACT_FORMAT,
        "snapshot_sha256": snapshot.sha256,
        "catalog_id": snapshot.catalog_id,
        "encoder": encoder_info,
        "head_config": head_config,
        "lora_config": lora_meta,
        "lora_state": encoding.extract_lora_state(backbone),
        "tags": [asdict(tag) for tag in snapshot.tags],
        "selected_epoch": epoch,
        "validation": validation_report,
        "head_state": head_state,
        "prototypes": prototypes,
        "similarity_thresholds": similarity_thresholds,
        "thresholds": thresholds,
        "calibration_policy": {
            "target_observed_precision": config.threshold_precision,
            "min_accepted_known_groups": config.min_calibration_support,
        },
    }


def run_lora_training(
    snapshot: Snapshot,
    *,
    run_dir: Path,
    config: BaselineConfig,
    device: torch.device,
    training_obs: Observations,
    validation_obs: Observations,
    calibration_obs: Observations,
    source_paths: Mapping[str, Path],
    cache_root: Path | None,
    trained: torch.Tensor,
    update: IncrementalUpdate | None,
    update_tag_ids: set[int] | None,
    initial: dict[str, Any] | None,
    checkpoint: dict[str, Any] | None,
    on_best_saved: Callable[[Path], None] | None = None,
    replay_priority: ReplayPriority | None = None,
) -> tuple[dict[str, Any], list[dict[str, object]]]:
    """Execute end-to-end LoRA + metric multi-label head training and return (best_artifact, history)."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    requested_revision = config.revision
    if checkpoint is not None:
        requested_revision = checkpoint["encoder"]["revision"]
    elif update is not None and initial is not None:
        requested_revision = initial["encoder"]["revision"]

    LOG.info(
        "[2/4 加载模型] 编码器：%s | LoRA 最后 %d 层 (r=%d, alpha=%d) | 分辨率：%d px | 设备：%s",
        config.model_name,
        config.lora_blocks,
        config.lora_rank,
        config.lora_alpha,
        config.input_size,
        device,
    )
    base_encoder = encoding.load_encoder(
        config.model_name,
        requested_revision,
        device=torch.device("cpu"),
        local_files_only=config.local_files_only,
    )
    feature_mode = encoding.FEATURE_MODE_V2
    feature_dim = encoding.feature_dim_for_encoder(base_encoder, feature_mode)
    encoder_info = {
        "name": str(Path(config.model_name).expanduser().resolve())
        if Path(config.model_name).expanduser().is_dir()
        else config.model_name,
        "revision": base_encoder.revision,
        "identity": base_encoder.identity,
        "hidden_size": base_encoder.hidden_size,
        "input_size": config.input_size,
        "preprocessing": encoding.PREPROCESSING_VERSION,
        "feature_mode": feature_mode,
    }

    if device.type == "cuda":
        # Store frozen base weights in native AMP dtype (bfloat16 on Ampere+) to halve VRAM;
        # trainable LoRA adapters are promoted back to float32 master weights below.
        base_encoder.model.to(amp_dtype(device))

    backbone, lora_meta = encoding.attach_lora_backbone(
        base_encoder.model,
        last_n_blocks=config.lora_blocks,
        rank=config.lora_rank,
        alpha=config.lora_alpha,
        dropout=0.05,
        use_rslora=True,
    )
    for name, param in backbone.named_parameters():
        if "lora_" in name:
            param.data = param.data.float()
    # Seed warm-start LoRA weights if continuing from a compatible LoRA model.
    if (
        checkpoint is None
        and initial is not None
        and initial.get("lora_config") == lora_meta
        and "lora_state" in initial
    ):
        cur_sd = backbone.state_dict()
        warm_lora = {
            k: v.to(device=cur_sd[k].device, dtype=cur_sd[k].dtype)
            for k, v in initial["lora_state"].items()
            if k in cur_sd and v.shape == cur_sd[k].shape
        }
        backbone.load_state_dict(warm_lora, strict=False)
    backbone.to(device)

    torch.manual_seed(config.seed)
    tag_ids = [tag.id for tag in snapshot.tags]
    head_cfg = metric_head_config(feature_dim)
    head = MetricMultiLabelHead(
        feature_dim,
        len(tag_ids),
        hidden_dim=int(head_cfg["hidden_dim"]),
        embed_dim=int(head_cfg["embed_dim"]),
        dropout=float(head_cfg["dropout"]),
        scale=float(head_cfg["scale"]),
    )
    if (
        checkpoint is None
        and initial is not None
        and initial.get("format") == ARTIFACT_FORMAT
        and initial.get("head_config") == head_cfg
    ):
        prev_cols = {tag["id"]: col for col, tag in enumerate(initial["tags"])}
        with torch.no_grad():
            for name, param in head.proj.named_parameters():
                key = f"proj.{name}"
                if key in initial["head_state"]:
                    param.copy_(initial["head_state"][key])
            for col, tid in enumerate(tag_ids):
                if tid in prev_cols:
                    pcol = prev_cols[tid]
                    head.weight[col].copy_(initial["head_state"]["weight"][pcol])
                    head.bias[col].copy_(initial["head_state"]["bias"][pcol])
    head.to(device)

    # Decoupled AdamW parameter groups: LoRA (0.25x LR), Head 2D weights, Head biases/LayerNorm (0 WD).
    lora_params = [p for n, p in backbone.named_parameters() if "lora_" in n]
    head_decay = [p for n, p in head.named_parameters() if p.ndim >= 2]
    head_no_decay = [p for n, p in head.named_parameters() if p.ndim < 2]
    lora_lr = config.learning_rate * 0.25
    head_lr = config.learning_rate
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lora_lr, "weight_decay": config.weight_decay},
            {"params": head_decay, "lr": head_lr, "weight_decay": config.weight_decay},
            {"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0},
        ]
    )

    resolved_priority = replay_priority if replay_priority is not None else ReplayPriority()
    ready_ids = resolve_ready_tag_ids(
        initial, checkpoint, ready_replay_ratio=config.ready_replay_ratio
    )
    if config.ready_replay_ratio < 1.0 and ready_ids:
        preview_rng = torch.Generator().manual_seed(config.seed)
        expected_epoch_samples = len(
            select_replay_indices(
                training_obs.rows,
                ready_ids,
                ratio=config.ready_replay_ratio,
                min_per_tag=config.ready_replay_min,
                max_per_tag=config.ready_replay_max,
                rng=preview_rng,
                priority=resolved_priority,
            )
        )
        priority_note = format_replay_priority_note(
            training_obs.rows,
            ready_ids,
            resolved_priority,
            ratio=config.ready_replay_ratio,
        )
        LOG.info(
            "[效率优化] 已达标标签(≥95%%)动态回放：%d 个标签按 %.0f%%（保底 %d / 封顶 %s）每轮重抽%s | 每轮约 %d / %d 张（节省约 %.0f%% 算力）",
            len(ready_ids),
            config.ready_replay_ratio * 100,
            config.ready_replay_min,
            str(config.ready_replay_max) if config.ready_replay_max > 0 else "不限",
            priority_note,
            expected_epoch_samples,
            len(training_obs.rows),
            max(0.0, (1.0 - expected_epoch_samples / max(1, len(training_obs.rows))) * 100),
        )
    else:
        expected_epoch_samples = len(training_obs.rows)
        if config.ready_replay_ratio < 1.0:
            LOG.info("[效率优化] 未检测到已有达标标签，本次按全量样本训练")

    grad_accum = max(1, config.grad_accum)
    steps_per_epoch = max(1, math.ceil(expected_epoch_samples / (config.batch_size * grad_accum)))
    total_steps = max(1, config.epochs * steps_per_epoch)
    warmup_steps = min(max(1, 2 * steps_per_epoch), max(1, total_steps // 5))
    if total_steps > warmup_steps:
        scheduler: LinearLR | CosineAnnealingLR | SequentialLR = SequentialLR(
            optimizer,
            [
                LinearLR(optimizer, start_factor=0.15, total_iters=warmup_steps),
                CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-6),
            ],
            milestones=[warmup_steps],
        )
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    ema = ParameterEMA((backbone, head), decay=0.996)
    start_epoch = 1
    history: list[dict[str, object]] = []
    best: dict[str, Any] | None = None
    best_pending: dict[str, Any] | None = None
    if checkpoint is not None:
        start_epoch = int(checkpoint["epoch"]) + 1
        history = list(checkpoint["history"])
        best = checkpoint["best_artifact"]
        best_pending = checkpoint.get("best_pending")
        head.load_state_dict(checkpoint["head_state"], strict=True)
        if "lora_state" in checkpoint:
            cur_sd = backbone.state_dict()
            resumed_lora = {
                k: v.to(device=cur_sd[k].device, dtype=cur_sd[k].dtype)
                for k, v in checkpoint["lora_state"].items()
                if k in cur_sd
            }
            backbone.load_state_dict(resumed_lora, strict=False)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if checkpoint.get("scheduler_state") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        if checkpoint.get("ema_state") is not None:
            ema.load_state_dict(checkpoint["ema_state"], device)
        if best is not None:
            atomic_torch_save(run_dir / "best.pt", best)
        if start_epoch > config.epochs and best is not None:
            return best, history

    # Pre-load splits into DDR5 RAM (uint8) or stream via multi-thread pool.
    train_store = _ImageStore(training_obs.rows, source_paths, cache_root, config.input_size, "训练集")
    val_store = _ImageStore(validation_obs.rows, source_paths, cache_root, config.input_size, "验证集")
    cal_store = _ImageStore(calibration_obs.rows, source_paths, cache_root, config.input_size, "校准集")

    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    sample_weights = _rarity_sample_weights(training_obs.targets, training_obs.known, trained)
    train_known = training_obs.known & trained.unsqueeze(0)
    val_known = validation_obs.known & trained.unsqueeze(0)
    active_cols = max(1, int(train_known.any(dim=0).sum().item()))
    loss_col_scale = float(min(active_cols, 24))

    head_warmup_epochs = 2 if (config.epochs >= 6 and initial is None) else 0
    best_selection = max(
        (
            (float(entry["val_macro_average_precision"]), -float(entry.get("val_masked_bce", 0.0)))
            for entry in history
        ),
        default=None,
    )
    use_fp16_scaler = device.type == "cuda" and amp_dtype(device) == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)
    all_trainable = [*lora_params, *head_decay, *head_no_decay]
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype(device))
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    LOG.info(
        "[3/4 开始训练] 共 %d 轮 | 微批量 %d × 累积 %d = 等效批量 %d | Head LR %g / LoRA LR %g%s%s",
        config.epochs,
        config.batch_size,
        grad_accum,
        config.batch_size * grad_accum,
        head_lr,
        lora_lr,
        f" | 自动早停 {config.early_stopping_patience} 轮"
        if config.early_stopping_patience > 0
        else "",
        " | 延迟最终校准" if config.deferred_calibration else "",
    )

    epochs_without_improve = 0
    io_workers = min(8, max(2, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=io_workers) as pool:
        for epoch in range(start_epoch, config.epochs + 1):
            epoch_t0 = time.monotonic()
            lora_active = epoch > head_warmup_epochs
            for param in lora_params:
                param.requires_grad_(lora_active)
            backbone.train()
            head.train()

            rng = torch.Generator().manual_seed(config.seed + epoch)
            if ready_ids and config.ready_replay_ratio < 1.0:
                pool_indices = select_replay_indices(
                    training_obs.rows,
                    ready_ids,
                    ratio=config.ready_replay_ratio,
                    min_per_tag=config.ready_replay_min,
                    max_per_tag=config.ready_replay_max,
                    rng=rng,
                    priority=resolved_priority,
                )
                pool_weights = sample_weights[torch.as_tensor(pool_indices, dtype=torch.long)]
                picked = torch.multinomial(
                    pool_weights, num_samples=len(pool_indices), replacement=True, generator=rng
                ).tolist()
                sampled = [pool_indices[i] for i in picked]
            else:
                sampled = torch.multinomial(
                    sample_weights, num_samples=len(train_store.rows), replacement=True, generator=rng
                ).tolist()

            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            total_known = 0
            micro_batches = [
                sampled[i : i + config.batch_size]
                for i in range(0, len(sampled), config.batch_size)
            ]
            num_micro = len(micro_batches)
            phase_label = "LoRA微调" if lora_active else "分类头预热"

            with tqdm(
                enumerate(micro_batches, start=1),
                total=num_micro,
                desc=f"Epoch {epoch:2d}/{config.epochs} [{phase_label}]",
                unit="batch",
                file=sys.stderr,
                dynamic_ncols=False,
                ncols=96,
                mininterval=0.5,
                leave=True,
                disable=False,
            ) as progress:
                for step_idx, batch_indices in progress:
                    uint8_batch = train_store.fetch_uint8_batch(batch_indices, pool)
                    pixels = _gpu_normalize_and_augment(
                        uint8_batch, device, mean, std, augment=True, rng=rng
                    )
                    idx_t = torch.as_tensor(batch_indices, dtype=torch.long)
                    batch_targets = training_obs.targets.index_select(0, idx_t).to(
                        device=device, non_blocking=device.type == "cuda"
                    )
                    batch_known = train_known.index_select(0, idx_t).to(
                        device=device, non_blocking=device.type == "cuda"
                    )
                    known_count = int(batch_known.sum().item())
                    if not known_count:
                        continue

                    is_step_end = (step_idx % grad_accum == 0) or (step_idx == num_micro)
                    denom = (
                        grad_accum
                        if step_idx <= (num_micro // grad_accum) * grad_accum
                        else (num_micro % grad_accum or grad_accum)
                    )

                    with autocast_ctx:
                        hidden = backbone(pixel_values=pixels).last_hidden_state
                        feats = encoding.pool_hidden_state(
                            hidden, backbone, feature_mode=feature_mode
                        )
                        _, logits = head(feats)
                        raw_loss = asymmetric_masked_loss(
                            logits, batch_targets, batch_known, gamma_neg=2.5, clip=0.03
                        )
                        scaled_loss = (raw_loss * loss_col_scale) / denom

                    if use_fp16_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                    total_loss += float(raw_loss.detach().item()) * known_count
                    total_known += known_count
                    progress.set_postfix(
                        loss=f"{total_loss / total_known:.4f}",
                        refresh=False,
                    )

                    if is_step_end:
                        if use_fp16_scaler:
                            scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=1.0)
                            optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        scheduler.step()
                        ema.update((backbone, head))

            train_loss = total_loss / max(total_known, 1)
            with ema.average_parameters((backbone, head)):
                val_embeddings, val_logits = _eval_split(
                    backbone,
                    head,
                    val_store,
                    feature_mode,
                    config.batch_size,
                    device,
                    mean,
                    std,
                    pool,
                    progress_desc=f"Epoch {epoch:2d}/{config.epochs} [验证评估]",
                )
                validation_report = ranking_report(
                    val_logits, validation_obs.targets, validation_obs.known, tag_ids, trained
                )
                score = validation_report["macro_average_precision"]
                assert isinstance(score, float)
                val_loss = (
                    masked_bce(val_logits, validation_obs.targets, val_known).item()
                    if update is not None
                    else 0.0
                )
                entry: dict[str, object] = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_macro_average_precision": score,
                }
                if update is not None:
                    entry["val_masked_bce"] = val_loss
                history.append(entry)

                selection = (score, -val_loss)
                improved = best_selection is None or selection > best_selection
                if improved:
                    best_selection = selection
                    epochs_without_improve = 0
                    if config.deferred_calibration:
                        best_pending = {
                            "epoch": epoch,
                            "validation_report": validation_report,
                            "val_embeddings": val_embeddings,
                            "val_logits": val_logits,
                            "lora_state": encoding.extract_lora_state(backbone),
                            "head_state": {
                                k: v.detach().cpu().clone() for k, v in head.state_dict().items()
                            },
                        }
                    else:
                        best_pending = None
                        best = _build_lora_artifact(
                            snapshot,
                            encoder_info,
                            backbone,
                            lora_meta,
                            head,
                            head_cfg,
                            epoch,
                            validation_report,
                            training_obs,
                            train_store,
                            validation_obs,
                            val_store,
                            val_embeddings,
                            val_logits,
                            calibration_obs,
                            cal_store,
                            trained,
                            config,
                            device,
                            mean,
                            std,
                            pool,
                        )
                        if update is not None:
                            update.finish(
                                best,
                                logits=val_logits,
                                parent_logits=None,
                                targets=validation_obs.targets,
                                known=validation_obs.known,
                                tag_ids=tag_ids,
                                parent_validation=initial.get("validation") if initial else None,
                            )
                        stamp_artifact(best)
                        atomic_torch_save(run_dir / "best.pt", best)
                        if on_best_saved is not None:
                            on_best_saved(run_dir)
                elif lora_active:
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
                    "head_state": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                    "lora_state": encoding.extract_lora_state(backbone),
                    "ema_state": ema.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "best_artifact": best,
                    "best_pending": best_pending,
                    "history": history,
                    "ready_tag_ids": sorted(ready_ids),
                    "replay_priority": resolved_priority.to_dict(),
                    "incremental": {"tag_ids": sorted(update_tag_ids), "parent": initial}
                    if update_tag_ids is not None
                    else None,
                },
            )
            cur_head_lr = float(optimizer.param_groups[1]["lr"])
            phase = "Head预热" if not lora_active else "LoRA微调"
            LOG.info(
                "Epoch %2d/%-2d [%s %.1fs] | Loss %.4f | Val mAP %.4f | LR %.2e%s",
                epoch,
                config.epochs,
                phase,
                time.monotonic() - epoch_t0,
                train_loss,
                score,
                cur_head_lr,
                "  ★ 新最佳" if improved else "",
            )
            if (
                config.early_stopping_patience > 0
                and lora_active
                and epochs_without_improve >= config.early_stopping_patience
            ):
                LOG.info(
                    "[早停] 验证集 Val mAP 已连续 %d 轮未刷新最佳（最高 %.4f），提前结束训练",
                    epochs_without_improve,
                    best_selection[0] if best_selection is not None else score,
                )
                break

        if best_pending is not None:
            LOG.info(
                "[校准] 正在对最佳轮次 Epoch %d 构建全量正样本原型并执行高精阈值校准...",
                int(best_pending["epoch"]),
            )
            current_bb = backbone.state_dict()
            cast_best_lora = {
                k: v.to(device=current_bb[k].device, dtype=current_bb[k].dtype)
                for k, v in best_pending["lora_state"].items()
                if k in current_bb
            }
            backbone.load_state_dict(cast_best_lora, strict=False)
            head.load_state_dict(best_pending["head_state"], strict=True)
            best = _build_lora_artifact(
                snapshot,
                encoder_info,
                backbone,
                lora_meta,
                head,
                head_cfg,
                int(best_pending["epoch"]),
                best_pending["validation_report"],
                training_obs,
                train_store,
                validation_obs,
                val_store,
                best_pending["val_embeddings"],
                best_pending["val_logits"],
                calibration_obs,
                cal_store,
                trained,
                config,
                device,
                mean,
                std,
                pool,
            )
            if update is not None:
                update.finish(
                    best,
                    logits=best_pending["val_logits"],
                    parent_logits=None,
                    targets=validation_obs.targets,
                    known=validation_obs.known,
                    tag_ids=tag_ids,
                    parent_validation=initial.get("validation") if initial else None,
                )
            stamp_artifact(best)
            atomic_torch_save(run_dir / "best.pt", best)
            if on_best_saved is not None:
                on_best_saved(run_dir)

    assert best is not None
    return best, history
