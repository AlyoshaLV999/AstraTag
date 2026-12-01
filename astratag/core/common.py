"""Shared filesystem atomicity, logging, AMP dtype, and JSON helpers."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

if TYPE_CHECKING:
    import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ProjectError(RuntimeError):
    """An actionable runtime error intended for an end user."""


def amp_dtype(device: torch.device, preference: str = "auto") -> torch.dtype:
    """Select BF16 when supported and permitted, falling back to FP16."""
    import torch

    supported = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if preference == "bf16" and not supported:
        raise ProjectError("BF16 requested but this CUDA device does not support BF16")
    return torch.bfloat16 if preference != "fp16" and supported else torch.float16


def stable_json_dumps(value: Any) -> str:
    """Serialize a JSON payload deterministically with sorted keys."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _replace_with_retry(source: Path, destination: Path) -> None:
    for delay in (0.0, 0.025, 0.1, 0.25):
        if delay:
            time.sleep(delay)
        try:
            os.replace(source, destination)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or delay == 0.25:
                raise


def atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text via a sibling temporary file with fsync and WinError-32 retry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temp_path = Path(handle.name)
        try:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        except Exception:
            handle.close()
            temp_path.unlink(missing_ok=True)
            raise
    try:
        _replace_with_retry(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Atomically persist a deterministic JSON mapping."""
    atomic_write_text(path, stable_json_dumps(value) + "\n")


def atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically serialize a PyTorch mapping via a sibling temporary file."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temp_path = Path(handle.name)
    try:
        with temp_path.open("wb") as handle:
            torch.save(dict(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def atomic_copy(source: Path, destination: Path) -> None:
    """Copy a file via a sibling temporary file with fsync and atomic replacement."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.name}.", delete=False
    ) as handle:
        temp_path = Path(handle.name)
    try:
        with source.open("rb") as source_handle, temp_path.open("wb") as destination_handle:
            shutil.copyfileobj(source_handle, destination_handle)
            destination_handle.flush()
            os.fsync(destination_handle.fileno())
        _replace_with_retry(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)


def configure_logging(log_path: Path) -> logging.Logger:
    """Configure UTF-8 file and console logging for the astratag package."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("astratag")
    for old_handler in tuple(logger.handlers):
        logger.removeHandler(old_handler)
        old_handler.close()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger
