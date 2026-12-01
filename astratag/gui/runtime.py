"""Stable per-user storage and session logging for the desktop application."""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from ..core.paths import legacy_user_data_directory

APP_ID = "AstraTag"
LEGACY_APP_ID = "AstraVision"


def data_directory(root: Path | None = None) -> Path:
    """Return and create the stable user data directory, or an explicit test root."""
    if root is not None:
        directory = Path(root).expanduser().resolve()
    elif os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        # Managed execution can supply a disposable container AppData path.
        if local and "sandbox." in local.replace("\\", "/").lower():
            local = None
        directory = (Path(local) if local else Path.home() / "AppData" / "Local") / APP_ID
    elif sys.platform == "darwin":
        directory = Path.home() / "Library" / "Application Support" / APP_ID
    else:
        directory = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / APP_ID
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_preferences(root: Path | None = None) -> dict[str, Any]:
    """Read persisted settings; malformed data raises a recoverable ValueError."""
    path = data_directory(root) / "preferences.json"
    if not path.is_file():
        if root is not None:
            return {}
        legacy_path = legacy_user_data_directory() / "preferences.json"
        if not legacy_path.is_file():
            return {}
        path = legacy_path
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"设置文件格式错误，可备份后移除该文件：{path}")  # noqa: TRY004
    return payload


def save_preferences(preferences: dict[str, Any], root: Path | None = None) -> None:
    """Atomically persist application preferences without touching user images."""
    _atomic_json(data_directory(root) / "preferences.json", preferences)


def configure_app_logging(root: Path | None = None) -> Path:
    """Attach a UTF-8 session file handler and return its absolute path."""
    logs = data_directory(root) / "logs"
    logs.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = logs / f"runtime_{stamp}_{os.getpid()}.log"
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler._astratag_session = True  # type: ignore[attr-defined]
    logger = logging.getLogger("astratag.gui")
    for old_handler in tuple(logger.handlers):
        if getattr(old_handler, "_astratag_session", False):
            logger.removeHandler(old_handler)
            old_handler.close()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.info("程序会话开始；数据目录：%s", logs.parent)
    return path


def export_session_log(log_path: Path) -> Path:
    """Copy this session log into a timestamped folder under its log directory."""
    source = Path(log_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"运行日志不存在：{source}")
    for handler in logging.getLogger("astratag.gui").handlers:
        handler.flush()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    destination = source.parent / "exports" / stamp
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source, destination / source.name)
    return destination
