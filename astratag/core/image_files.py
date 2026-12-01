"""File identity shared across the image library and ML pipeline."""

from __future__ import annotations

import hashlib
from pathlib import Path

ALLOWED_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".heic", ".webp"})


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of the original file bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def is_allowed_image(path: Path) -> bool:
    """Return whether the path is a file with a supported image extension."""
    return path.suffix.lower() in ALLOWED_SUFFIXES and path.is_file()
