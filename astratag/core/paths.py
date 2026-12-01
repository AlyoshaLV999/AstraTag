"""Resolve the common desktop and command-line image library location."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def is_managed_library(path: Path) -> bool:
    """Identify a catalog directory in scans for legacy label folders."""
    return (path / "library.sqlite3").is_file()


def _user_data_base() -> Path:
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        if local and "sandbox." in local.replace("\\", "/").lower():
            local = None
        return Path(local) if local else Path.home() / "AppData" / "Local"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))


def user_data_directory() -> Path:
    """Return the established per-user application directory without creating it."""
    return _user_data_base() / "AstraTag"


def legacy_user_data_directory() -> Path:
    """Return the pre-rename per-user directory for seamless upgrades."""
    return _user_data_base() / "AstraVision"


def library_root(
    explicit: Path | None = None,
    *,
    project_root: Path | None = None,
    user_data_dir: Path | None = None,
) -> Path:
    """Resolve overrides before an existing project or per-user library."""
    if explicit is not None:
        return explicit.expanduser().resolve()
    if configured := (os.environ.get("ASTRATAG_LIBRARY") or os.environ.get("ASTRAVISION_LIBRARY")):
        return Path(configured).expanduser().resolve()
    if project_root is not None:
        managed = project_root.expanduser() / "datasets" / "library"
        if is_managed_library(managed):
            return managed.resolve()
    if user_data_dir is not None:
        return (user_data_dir / "library").expanduser().resolve()
    primary = user_data_directory() / "library"
    if not is_managed_library(primary):
        legacy = legacy_user_data_directory() / "library"
        if is_managed_library(legacy):
            return legacy.expanduser().resolve()
    return primary.expanduser().resolve()
