"""The SQLite library facade used by annotation, migration, and training entry points."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from . import maintenance
from .catalog_admin import _AdminCatalogMixin
from .catalog_annotations import _AnnotationCatalogMixin
from .catalog_assets import _AssetCatalogMixin
from .catalog_tags import _TagCatalogMixin
from .objects import managed_object_path, resolved_within
from .schema import connect, initialize


class Library(
    _AssetCatalogMixin,
    _TagCatalogMixin,
    _AnnotationCatalogMixin,
    _AdminCatalogMixin,
):
    """Manage content-addressed images, tags, annotations, groups, and suggestions."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.db_path = self.root / "library.sqlite3"
        self.staging_path = self.root / ".staging"
        self.staging_path.mkdir(parents=True, exist_ok=True)
        if not resolved_within(self.staging_path, self.root):
            raise ValueError("Library staging path resolves outside the library")
        if not resolved_within(self.db_path, self.root):
            raise ValueError("Library database path resolves outside the library")
        self.catalog_id = initialize(self.db_path)

    def object_path(self, sha256: str) -> Path:
        """Resolve the managed original file without relying on an import path."""
        return managed_object_path(self.root, sha256)

    def asset_paths(self, shas: Iterable[str]) -> dict[str, Path]:
        """Prefer indexed originals and fall back to managed objects when unavailable."""
        paths = {sha: self.object_path(sha) for sha in dict.fromkeys(shas)}
        if paths:
            with connect(self.db_path) as connection:
                paths.update(maintenance.original_paths(connection, paths))
        return paths

    def asset_path(self, sha256: str) -> Path:
        """Find the file backing one catalog image."""
        return self.asset_paths((sha256,))[sha256]
