"""In-RAM uint8 image store, GPU augmentation, rarity weighting, and EMA for LoRA."""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from ..core.common import ProjectError
from ..core.preprocessing import SquareLetterbox
from . import encoding

if TYPE_CHECKING:
    from .snapshot import SnapshotRow

LOG = logging.getLogger(__name__)


MAX_RAM_IMAGE_CACHE_BYTES = 12 * 1024**3  # Up to 12 GB uint8 tensor cache on 32 GB RAM hosts.


class ParameterEMA:
    """Exponential moving average over trainable LoRA + head parameters."""

    def __init__(self, modules: Sequence[nn.Module], decay: float = 0.996) -> None:
        self.decay = decay
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {}
        for prefix, mod in enumerate(modules):
            for name, param in mod.named_parameters():
                if param.requires_grad or "lora_" in name:
                    self.shadow[f"{prefix}.{name}"] = param.detach().float().clone()

    @torch.no_grad()
    def update(self, modules: Sequence[nn.Module]) -> None:
        self.updates += 1
        effective_decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for prefix, mod in enumerate(modules):
            for name, param in mod.named_parameters():
                key = f"{prefix}.{name}"
                if key in self.shadow:
                    self.shadow[key].mul_(effective_decay).add_(
                        param.detach().float(), alpha=1.0 - effective_decay
                    )

    @contextlib.contextmanager
    def average_parameters(self, modules: Sequence[nn.Module]) -> Iterator[None]:
        backups: list[tuple[nn.Parameter, torch.Tensor]] = []
        try:
            with torch.no_grad():
                for prefix, mod in enumerate(modules):
                    for name, param in mod.named_parameters():
                        key = f"{prefix}.{name}"
                        if key in self.shadow:
                            backups.append((param, param.detach().clone()))
                            param.data.copy_(self.shadow[key].to(device=param.device, dtype=param.dtype))
            yield
        finally:
            with torch.no_grad():
                for param, original in backups:
                    param.data.copy_(original)

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "updates": self.updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any], device: torch.device) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.updates = int(state.get("updates", 0))
        raw_shadow = state.get("shadow", {})
        if isinstance(raw_shadow, Mapping):
            for key, tensor in raw_shadow.items():
                if key in self.shadow and isinstance(tensor, torch.Tensor) and tensor.shape == self.shadow[key].shape:
                    self.shadow[key] = tensor.to(device=device, dtype=torch.float32).clone()


def _decode_uint8_rgb(
    row: SnapshotRow,
    source_path: Path,
    cache_root: Path | None,
    input_size: int,
    letterbox: SquareLetterbox,
) -> torch.Tensor:
    """Decode one square RGB image into a compact (3, H, W) uint8 tensor."""
    try:
        if cache_root is not None:
            cached_webp = (
                cache_root
                / encoding.PREPROCESSING_VERSION
                / str(input_size)
                / row.sha256[:2]
                / f"{row.sha256[2:]}.webp"
            )
            if cached_webp.is_file():
                with Image.open(cached_webp) as img:
                    rgb = img.convert("RGB")
                    if rgb.size == (input_size, input_size):
                        arr = np.array(rgb, dtype=np.uint8, copy=True)
                        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        _, square_img = encoding.read_image(source_path, letterbox, row.sha256)
        arr = np.array(square_img, dtype=np.uint8, copy=True)
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise ProjectError(f"Cannot decode training image {row.sha256}: {error}") from error


class _ImageStore:
    """Hold pre-decoded uint8 images in DDR5 RAM when feasible, else stream via worker threads."""

    def __init__(
        self,
        rows: Sequence[SnapshotRow],
        paths: Mapping[str, Path],
        cache_root: Path | None,
        input_size: int,
        split_label: str,
    ) -> None:
        self.rows = tuple(rows)
        self.paths = paths
        self.cache_root = cache_root
        self.input_size = input_size
        self.letterbox = SquareLetterbox(input_size)
        self.ram_tensor: torch.Tensor | None = None

        if not self.rows:
            return
        est_bytes = len(self.rows) * 3 * input_size * input_size
        if est_bytes <= MAX_RAM_IMAGE_CACHE_BYTES:
            workers = min(16, max(4, os.cpu_count() or 8))
            t0 = time.monotonic()
            storage = torch.empty((len(self.rows), 3, input_size, input_size), dtype=torch.uint8)

            def decode_idx(idx: int) -> tuple[int, torch.Tensor]:
                r = self.rows[idx]
                return idx, _decode_uint8_rgb(
                    r, self.paths[r.sha256], self.cache_root, self.input_size, self.letterbox
                )

            with (
                ThreadPoolExecutor(max_workers=workers) as pool,
                tqdm(
                    pool.map(decode_idx, range(len(self.rows)), chunksize=32),
                    total=len(self.rows),
                    desc=f"[内存预载] {split_label}",
                    unit="img",
                    file=sys.stderr,
                    dynamic_ncols=False,
                    ncols=96,
                    mininterval=0.5,
                    leave=False,
                    disable=len(self.rows) < 64,
                ) as progress,
            ):
                for idx, tensor in progress:
                    storage[idx] = tensor
            self.ram_tensor = storage
            LOG.info(
                "[内存预载] %s：%d 张图像已预载入内存（%.2f GB，耗时 %.1fs）",
                split_label,
                len(self.rows),
                est_bytes / (1024**3),
                time.monotonic() - t0,
            )

    def fetch_uint8_batch(
        self, indices: Sequence[int], pool: ThreadPoolExecutor | None = None
    ) -> torch.Tensor:
        if self.ram_tensor is not None:
            idx_tensor = torch.as_tensor(indices, dtype=torch.long)
            return self.ram_tensor.index_select(0, idx_tensor)
        if pool is not None:
            tensors = list(
                pool.map(
                    lambda i: _decode_uint8_rgb(
                        self.rows[i],
                        self.paths[self.rows[i].sha256],
                        self.cache_root,
                        self.input_size,
                        self.letterbox,
                    ),
                    indices,
                )
            )
        else:
            tensors = [
                _decode_uint8_rgb(
                    self.rows[i],
                    self.paths[self.rows[i].sha256],
                    self.cache_root,
                    self.input_size,
                    self.letterbox,
                )
                for i in indices
            ]
        return torch.stack(tensors)


def _gpu_normalize_and_augment(
    uint8_batch: torch.Tensor,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    augment: bool,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    """Transfer compact uint8 batch to device, apply anime-safe GPU augmentations, and normalize."""
    if device.type == "cuda" and not uint8_batch.is_pinned():
        uint8_batch = uint8_batch.pin_memory()
    x = uint8_batch.to(device=device, non_blocking=device.type == "cuda").to(torch.float32).div_(255.0)

    if augment and len(x) > 0:
        bsz, _c, h, w = x.shape
        # 1. Random horizontal flip (p=0.5)
        flip_mask = torch.rand((bsz, 1, 1, 1), generator=rng) < 0.5
        flip_dev = flip_mask.to(device=device)
        x = torch.where(flip_dev, x.flip(-1), x)

        # 2. Random scale-and-crop zoom (scale 0.78..1.0, preserves multi-character framing)
        if float(torch.rand((), generator=rng).item()) < 0.85:
            scale = 0.78 + 0.22 * float(torch.rand((), generator=rng).item())
            crop_h = max(16, min(h, round(h * scale)))
            crop_w = max(16, min(w, round(w * scale)))
            if crop_h < h or crop_w < w:
                top = int(torch.randint(0, h - crop_h + 1, (), generator=rng).item())
                left = int(torch.randint(0, w - crop_w + 1, (), generator=rng).item())
                x = F.interpolate(
                    x[:, :, top : top + crop_h, left : left + crop_w],
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                )

        # 3. Mild lighting/contrast/saturation jitter (no strong hue shift so hair/eye colors stay faithful!)
        jitter_mask = (torch.rand((bsz, 1, 1, 1), generator=rng) < 0.70).to(device=device)
        b_factor = (0.86 + 0.28 * torch.rand((bsz, 1, 1, 1), generator=rng)).to(device=device)
        c_factor = (0.86 + 0.28 * torch.rand((bsz, 1, 1, 1), generator=rng)).to(device=device)
        s_factor = (0.86 + 0.28 * torch.rand((bsz, 1, 1, 1), generator=rng)).to(device=device)

        x_jit = x * b_factor
        mean_spatial = x_jit.mean(dim=(-2, -1), keepdim=True)
        x_jit = (x_jit - mean_spatial) * c_factor + mean_spatial
        luma = (
            0.2989 * x_jit[:, 0:1] + 0.5870 * x_jit[:, 1:2] + 0.1140 * x_jit[:, 2:3]
        )
        x_jit = (x_jit - luma) * s_factor + luma
        x = torch.where(jitter_mask, x_jit.clamp(0.0, 1.0), x)

        # 4. Random cutout erasing (p=0.25, scale 0.02..0.09)
        for idx in range(bsz):
            if float(torch.rand((), generator=rng).item()) < 0.25:
                eh = max(4, round(h * (0.12 + 0.18 * float(torch.rand((), generator=rng).item()))))
                ew = max(4, round(w * (0.12 + 0.18 * float(torch.rand((), generator=rng).item()))))
                ey = int(torch.randint(0, max(1, h - eh + 1), (), generator=rng).item())
                ex = int(torch.randint(0, max(1, w - ew + 1), (), generator=rng).item())
                x[idx, :, ey : ey + eh, ex : ex + ew] = 0.48

    return x.sub_(mean).div_(std)


def _rarity_sample_weights(targets: torch.Tensor, known: torch.Tensor, trained: torch.Tensor) -> torch.Tensor:
    """Compute sqrt-inverse-frequency sample weights (capped 1x..4x) so rare characters learn cleanly."""
    if len(targets) == 0:
        return torch.ones(0, dtype=torch.float32)
    pos = (targets > 0.5) & known & trained.unsqueeze(0)
    class_counts = pos.sum(dim=0).float()
    active_counts = class_counts[class_counts > 0]
    if len(active_counts) == 0:
        return torch.ones(len(targets), dtype=torch.float32)
    median_count = float(active_counts.median().item())
    inv_sqrt = torch.zeros_like(class_counts)
    nonzero = class_counts > 0
    inv_sqrt[nonzero] = (median_count / class_counts[nonzero]).sqrt().clamp(1.0, 4.0)
    per_sample = (pos.float() * inv_sqrt.unsqueeze(0)).amax(dim=1)
    return per_sample.clamp(min=1.0)
