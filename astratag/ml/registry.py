"""Catalog-scoped model discovery for the desktop and its job runner."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import stat
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from ..library.objects import publish_directory

LOG = logging.getLogger(__name__)
_VERSION = re.compile(r"[0-9a-f]{64}")
UNIFIED_MODEL = "unified"
_UNIFIED_POINTER = "unified.json"


@dataclass(frozen=True, slots=True)
class RegisteredModel:
    id: str
    name: str
    directory: Path
    input_size: int
    trained_tags: int
    ready_tags: int
    registered_at: str

    @property
    def checkpoint(self) -> Path:
        return self.directory / "best.pt"

    @property
    def snapshot(self) -> Path | None:
        path = self.directory / "snapshot.json"
        return path if path.is_file() else None


def registry_path(
    project_root: Path, catalog_id: str, *, models_root: Path | None = None
) -> Path:
    """Give each catalog an independent registry under the project or configured model directory."""
    base = (
        models_root.expanduser()
        if models_root is not None
        else project_root / "models" / "multilabel"
    )
    return base / str(UUID(catalog_id))


def get_model(registry: Path, model_id: str) -> RegisteredModel:
    """Resolve a registered model ID without loading any model tensors."""
    if model_id == UNIFIED_MODEL:
        active = get_unified_model(registry)
        if active is None:
            raise ValueError("No unified model yet. Train one or select a registered revision.")
        return active
    if not _VERSION.fullmatch(model_id):
        raise ValueError("Invalid registered model ID")
    directory = registry / model_id
    metadata = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid model registration: {directory}")  # noqa: TRY004
    try:
        model = RegisteredModel(model_id, directory=directory, **metadata)
    except TypeError as error:
        raise ValueError(f"Invalid model registration: {directory}") from error
    if (
        not isinstance(model.name, str)
        or not isinstance(model.registered_at, str)
        or type(model.input_size) is not int
        or model.input_size <= 0
        or type(model.trained_tags) is not int
        or type(model.ready_tags) is not int
        or not 0 <= model.ready_tags <= model.trained_tags
    ):
        raise ValueError(f"Invalid model registration: {directory}")
    if not model.checkpoint.is_file():
        raise FileNotFoundError(model.checkpoint)
    return model


def get_unified_model(registry: Path) -> RegisteredModel | None:
    """Resolve the catalog's active revision, or return None before its first update."""
    path = registry / _UNIFIED_POINTER
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if (
        not isinstance(metadata, dict)
        or not isinstance(revision := metadata.get("model_id"), str)
        or not _VERSION.fullmatch(revision)
    ):
        raise ValueError(f"Invalid unified model pointer: {path}")
    return get_model(registry, revision)


def activate_unified_model(registry: Path, model: RegisteredModel) -> None:
    """Atomically promote a registered revision under the catalog's training lock."""
    from ..core.common import atomic_write_json

    get_model(registry, model.id)
    atomic_write_json(registry / _UNIFIED_POINTER, {"model_id": model.id})


def list_models(registry: Path) -> list[RegisteredModel]:
    """Return the newest available models first, skipping incomplete registrations."""
    models: list[RegisteredModel] = []
    for path in registry.glob("*/model.json"):
        try:
            models.append(get_model(registry, path.parent.name))
        except (OSError, ValueError) as error:
            LOG.warning("Skipping model registration %s: %s", path, error)
    return sorted(models, key=lambda model: (model.registered_at, model.id), reverse=True)


def register_model(
    registry: Path,
    catalog_id: str,
    run_dir: Path,
    *,
    name: str | None = None,
) -> RegisteredModel:
    """Publish a verified checkpoint and its matching split history together."""
    from .artifacts import read_artifact
    from .encoding import PREPROCESSING_VERSION
    from .snapshot import load_snapshot

    registry.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=registry, prefix=".registration-") as temporary:
        staged = Path(temporary) / "entry"
        staged.mkdir()
        checkpoint = staged / "best.pt"
        shutil.copyfile(run_dir / "best.pt", checkpoint)
        artifact = read_artifact(checkpoint)
        if artifact["catalog_id"] != catalog_id:
            raise ValueError("Model belongs to another catalog")
        if artifact["encoder"]["preprocessing"] != PREPROCESSING_VERSION:
            raise ValueError("Model uses unsupported image preprocessing")
        if (run_dir / "snapshot.json").is_file():
            shutil.copyfile(run_dir / "snapshot.json", staged / "snapshot.json")
            snapshot = load_snapshot(staged / "snapshot.json")
            if snapshot.catalog_id != catalog_id or snapshot.sha256 != artifact["snapshot_sha256"]:
                raise ValueError("Training snapshot does not match the registered model")
        else:
            raise FileNotFoundError(run_dir / "snapshot.json")
        version = f"{artifact['model_version']}:{artifact['threshold_version']}"
        model_id = hashlib.sha256(version.encode("ascii")).hexdigest()
        statuses = [threshold["status"] for threshold in artifact["thresholds"].values()]
        metadata = {
            "name": name or run_dir.name,
            "input_size": artifact["encoder"]["input_size"],
            "trained_tags": sum(status != "no_training_support" for status in statuses),
            "ready_tags": statuses.count("ready"),
            "registered_at": datetime.now(UTC).isoformat(),
        }
        (staged / "model.json").write_text(
            json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
        )
        try:
            publish_directory(staged, registry / model_id)
        except (FileExistsError, PermissionError):
            if not (registry / model_id).is_dir():
                raise
    return get_model(registry, model_id)


def _remove_readonly(func: Callable[[str], object], path: str, _exc: BaseException) -> None:
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def prune_models(
    registry: Path,
    keep_latest: int,
    *,
    protected_ids: set[str] | None = None,
) -> list[str]:
    """Keep the newest N registered models (plus active unified/protected) and delete older ones."""
    if type(keep_latest) is not int or keep_latest < 0:
        raise ValueError("keep_latest must be a nonnegative integer")
    if keep_latest == 0 or not registry.is_dir():
        return []
    models = list_models(registry)
    if len(models) <= keep_latest:
        return []
    protected = set(protected_ids or ())
    active = get_unified_model(registry)
    if active is not None:
        protected.add(active.id)
    keep_ids = {model.id for model in models[:keep_latest]} | protected
    removed: list[str] = []
    for model in models:
        if model.id in keep_ids:
            continue
        try:
            shutil.rmtree(model.directory, onexc=_remove_readonly)
            if not model.directory.exists():
                removed.append(model.id)
        except OSError as error:
            LOG.warning("Failed to prune old model %s: %s", model.id[:12], error)
    return removed
