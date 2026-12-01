"""Image validation and content-addressed file operations."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .models import SUPPORTED_IMAGE_SUFFIXES

MAX_IMAGE_PIXELS = 250_000_000
_READ_SIZE = 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}")


def validate_digest(sha256: str) -> str:
    if not _SHA256.fullmatch(sha256):
        raise ValueError(f"Invalid lowercase SHA-256 digest: {sha256}")
    return sha256


def relative_object_path(sha256: str) -> Path:
    validate_digest(sha256)
    return Path("objects") / sha256[:2] / sha256[2:]


def managed_object_path(root: Path, sha256: str) -> Path:
    path = root / relative_object_path(sha256)
    if not resolved_within(path, root):
        raise ValueError(f"Managed object path escapes the library: {sha256}")
    return path


def _without_extended_prefix(path: Path) -> Path:
    if os.name != "nt":
        return path
    # Windows can return either spelling while another process is installing a file.
    text = str(path)
    if text.startswith("\\\\?\\UNC\\"):
        return Path("\\\\" + text[8:])
    return Path(text.removeprefix("\\\\?\\"))


def is_redirect(path: Path) -> bool:
    """Return True if path is a symlink or Windows directory junction."""
    return path.is_symlink() or path.is_junction()


def has_redirect_ancestor(path: Path, *, stop_at: Path | None = None) -> bool:
    """Check whether path or its parent directories up to stop_at are redirects."""
    target = _without_extended_prefix(path.expanduser().absolute())
    if is_redirect(target):
        return True
    target_norm = os.path.normcase(os.path.normpath(str(target)))
    boundary_norm: str | None = None
    if stop_at is not None:
        boundary = _without_extended_prefix(stop_at.expanduser().absolute())
        boundary_norm = os.path.normcase(os.path.normpath(str(boundary)))
        if target_norm == boundary_norm:
            return False
        boundary_prefix = boundary_norm if boundary_norm.endswith(os.sep) else boundary_norm + os.sep
        if not target_norm.startswith(boundary_prefix):
            # If stop_at is not an ancestor of path, check only the immediate parent to avoid OS symlinks.
            boundary_norm = None
    current = target.parent
    checked = 0
    while current != current.parent:
        if is_redirect(current):
            return True
        if boundary_norm is None:
            # Without a known ancestor root, avoid tripping on OS-level symlinks above user folders.
            return False
        current_norm = os.path.normcase(os.path.normpath(str(_without_extended_prefix(current))))
        if current_norm == boundary_norm:
            return False
        current = current.parent
        checked += 1
        if checked > 256:
            return True
    return False


def resolved_within(path: Path, root: Path) -> bool:
    return _without_extended_prefix(path.resolve()).is_relative_to(
        _without_extended_prefix(root.resolve())
    )


def publish_directory(staged: Path, destination: Path) -> None:
    """Retry Windows sharing errors during publication of the verified directory."""
    for delay in (0.0, 0.025, 0.1, 0.25, 0.5):
        if delay:
            time.sleep(delay)
        if destination.exists():
            raise FileExistsError(f"Destination already exists: {destination}")
        try:
            os.rename(staged, destination)
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or delay == 0.5:
                raise
        else:
            return


@contextmanager
def stage_file(source: Path, staging_dir: Path) -> Iterator[tuple[Path, str, int]]:
    """Copy and hash the same byte stream, then yield a fully flushed file."""
    digest = hashlib.sha256()
    size_bytes = 0
    staged = None
    try:
        with (
            source.open("rb") as input_file,
            tempfile.NamedTemporaryFile(dir=staging_dir, suffix=".part", delete=False) as handle,
        ):
            staged = Path(handle.name)
            while block := input_file.read(_READ_SIZE):
                handle.write(block)
                digest.update(block)
                size_bytes += len(block)
            handle.flush()
            os.fsync(handle.fileno())
        yield staged, digest.hexdigest(), size_bytes
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def verify_image(path: Path, suffix: str) -> None:
    """Reject files that cannot be decoded as a supported still image."""
    from PIL import Image

    if suffix not in SUPPORTED_IMAGE_SUFFIXES:
        raise ValueError(f"Unsupported image extension: {suffix or '(none)'}")
    if suffix == ".heic":
        try:
            import pillow_heif
        except ImportError as exc:
            raise ValueError("Install pillow-heif to import HEIC files") from exc
        pillow_heif.register_heif_opener()

    try:
        with Image.open(path) as image:
            if image.format not in {"PNG", "JPEG", "WEBP", "HEIF"}:
                raise ValueError(f"Unsupported image encoding: {image.format}")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Animated or multi-frame images are unsupported")
            width, height = image.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise ValueError(f"Unsupported image dimensions: {width} × {height}")
            image.load()
    except (Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError(f"Could not decode the image: {exc}") from exc
