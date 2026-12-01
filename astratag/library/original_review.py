"""Browse originals that still need semantic labels, by their actual folders."""

from __future__ import annotations

import sqlite3
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from .models import MODEL_OUTPUT_SOURCE, PENDING_REVIEW_GROUP

REVIEW_FILES = """FROM original_review_folders folder JOIN original_files f USING (path)
    JOIN library_metadata root ON root.key = 'original_dataset_root' AND root.value = f.root"""
NEEDS_LABEL = f"""NOT EXISTS (
    SELECT 1 FROM asset_tags label JOIN tags t ON t.id = label.tag_id
    WHERE label.sha256 = a.sha256 AND label.value = 'present' AND t.active = 1
      AND label.source <> '{MODEL_OUTPUT_SOURCE}'
)"""


def review_folder_filter(
    selected: frozenset[int], *, match_all: bool, exact_single_tag: bool
) -> tuple[list[str], list[int]]:
    """Select an unresolved asset cohort; duplicate files count once per folder."""
    group_filter = f"a.sha256 IN (SELECT f.sha256 {REVIEW_FILES}"
    conditions = [NEEDS_LABEL]
    if not selected:
        return [*conditions, group_filter + ")"], []
    placeholders = ", ".join("?" for _ in selected)
    group_filter += f" WHERE folder.tag_id IN ({placeholders})"
    parameters = sorted(selected)
    if match_all:
        group_filter += " GROUP BY f.sha256 HAVING COUNT(DISTINCT folder.tag_id) = ?"
        parameters.append(len(selected))
    conditions.append(group_filter + ")")
    if exact_single_tag:
        conditions.append(
            f"(SELECT COUNT(DISTINCT folder.tag_id) {REVIEW_FILES} WHERE f.sha256 = a.sha256) = 1"
        )
    return conditions, parameters


def index_review_paths(connection: sqlite3.Connection, root: Path, paths: Iterable[Path]) -> None:
    """Index original locations without creating or modifying image annotations."""
    folders: dict[str, list[str]] = defaultdict(list)
    for path in paths:
        name = unicodedata.normalize("NFC", path.parent.relative_to(root).as_posix())
        folders[name].append(str(path))
    for name, files in folders.items():
        key = name.casefold()
        connection.execute(
            """INSERT INTO tags (kind, namespace, name, name_key) VALUES ('collection', ?, ?, ?)
               ON CONFLICT(kind, namespace, name_key) DO NOTHING""",
            (PENDING_REVIEW_GROUP, name, key),
        )
        tag_id = connection.execute(
            "SELECT id FROM tags WHERE kind = 'collection' AND namespace = ? AND name_key = ?",
            (PENDING_REVIEW_GROUP, key),
        ).fetchone()[0]
        connection.executemany(
            """INSERT INTO original_review_folders (path, tag_id) VALUES (?, ?)
               ON CONFLICT(path) DO UPDATE SET tag_id = excluded.tag_id""",
            ((path, tag_id) for path in files),
        )


def index_registered_review_paths(connection: sqlite3.Connection) -> None:
    """Backfill the review index for the catalog's registered original root."""
    root = connection.execute(
        "SELECT value FROM library_metadata WHERE key = 'original_dataset_root'"
    ).fetchone()
    if root is not None:
        paths = connection.execute("SELECT path FROM original_files WHERE root = ?", (root[0],))
        index_review_paths(connection, Path(root[0]), (Path(path) for (path,) in paths))
