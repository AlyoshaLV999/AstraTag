"""Register an external original dataset by exact file identity, in place."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import batched
from pathlib import Path

from ..core.image_files import ALLOWED_SUFFIXES
from . import annotations, maintenance
from .catalog import Library
from .catalog_helpers import _get_or_create_tag
from .deletion import reconcile_restored_deletions
from .legacy_import import read_confirmed_map
from .models import DEFAULT_RATING, MODEL_OUTPUT_SOURCE
from .objects import managed_object_path, relative_object_path
from .original_review import index_review_paths
from .schema import connect

LOG = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class OriginalImage:
    path: Path
    sha256: str
    size: int
    dataset: str
    folder: str


@dataclass(slots=True)
class _ScanErrors:
    count: int = 0
    failed_dirs: dict[str, str] = field(default_factory=dict)
    failed_files: set[str] = field(default_factory=set)
    unattributed: bool = False

    @staticmethod
    def _norm(path: str | Path) -> str:
        return os.path.normcase(os.path.normpath(str(path)))

    def record_walk_error(self, error: OSError) -> None:
        self.count += 1
        LOG.warning("%s", error)
        filename = getattr(error, "filename", None)
        if filename:
            dir_norm = self._norm(filename)
            prefix = dir_norm if dir_norm.endswith(os.sep) else dir_norm + os.sep
            self.failed_dirs[dir_norm] = prefix
        else:
            self.unattributed = True

    def record_file_error(self, path: Path, error: OSError) -> None:
        self.count += 1
        LOG.warning("%s", error)
        self.failed_files.add(self._norm(path))

    def is_protected(self, path_str: str) -> bool:
        if self.unattributed:
            return True
        if not self.failed_files and not self.failed_dirs:
            return False
        norm = self._norm(path_str)
        if norm in self.failed_files:
            return True
        return any(
            norm == dir_norm or norm.startswith(prefix)
            for dir_norm, prefix in self.failed_dirs.items()
        )


def scan_originals(
    root: Path, *, _scan_errors: _ScanErrors | None = None
) -> tuple[list[OriginalImage], int]:
    """Hash the original bytes in place before opening a catalog write transaction."""
    if not root.is_dir():
        raise NotADirectoryError(root)
    found: list[OriginalImage] = []
    scan_errors = _scan_errors if _scan_errors is not None else _ScanErrors()

    for directory, folders, filenames in os.walk(root, onerror=scan_errors.record_walk_error):
        folder_root = Path(directory)
        folders[:] = sorted(
            folder
            for folder in folders
            if not (folder_root / folder).is_symlink() and not (folder_root / folder).is_junction()
        )
        parents = folder_root.relative_to(root).parts
        dataset = parents[0] if parents else ""
        folder = parents[1] if len(parents) > 1 else ""
        for name in filenames:
            path = folder_root / name
            if path.suffix.lower() not in ALLOWED_SUFFIXES or path.is_symlink():
                continue
            try:
                with path.open("rb") as handle:
                    before = os.fstat(handle.fileno())
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                    after = os.fstat(handle.fileno())
                if before.st_size <= 0 or (before.st_size, before.st_mtime_ns) != (
                    after.st_size,
                    after.st_mtime_ns,
                ):
                    raise OSError(f"Original image is empty or changed while indexing: {path}")
            except OSError as error:
                scan_errors.record_file_error(path, error)
                continue
            found.append(OriginalImage(path, digest, after.st_size, dataset, folder))
            if len(found) % 1000 == 0:
                LOG.info("Hashed %d original files", len(found))
    return found, scan_errors.count


def _legacy_matches(connection: sqlite3.Connection) -> tuple[dict[str, str], set[str]]:
    origins_by_cache: dict[str, set[str]] = defaultdict(set)
    caches_by_origin: dict[str, set[str]] = defaultdict(set)
    for cache, original in connection.execute(
        """SELECT sha256, original_sha256 FROM asset_sources
           WHERE source_kind = 'legacy_cache' AND original_sha256 <> ''"""
    ):
        origins_by_cache[cache].add(original)
        caches_by_origin[original].add(cache)
    matches = {
        next(iter(origins)): cache
        for cache, origins in origins_by_cache.items()
        if len(origins) == 1 and len(caches_by_origin[next(iter(origins))]) == 1
    }
    return matches, caches_by_origin.keys() - matches.keys()


def register_original_dataset(library: Library, root: Path, mapping_path: Path) -> dict[str, int]:
    """Import file identities, vetted folder labels and matching legacy observations."""
    root = root.expanduser().absolute()
    mapping = read_confirmed_map(mapping_path)
    scan_errors = _ScanErrors()
    found, errors = scan_originals(root, _scan_errors=scan_errors)
    if not found:
        raise ValueError(f"No original images found in {root}")
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    images: dict[str, OriginalImage] = {}
    for image in found:
        images[image.sha256] = image
        groups[(image.dataset, image.folder)].add(image.sha256)
    LOG.info("Registering %d original identities from %d files", len(images), len(found))
    now = annotations.utc_now()
    linked = 0
    seeded = 0
    with connect(library.db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        folder_labels: dict[str, dict[int, str]] = defaultdict(dict)
        for group, specs in mapping.items():
            if group not in groups:
                continue
            for spec in specs:
                tag = _get_or_create_tag(
                    connection, spec.kind, spec.namespace, spec.name, respect_deleted_origins=True
                )
                if tag.active:
                    for sha in groups[group]:
                        folder_labels[sha][tag.id] = spec.kind
        matches, ambiguous = _legacy_matches(connection)
        original_shas = {sha for (sha,) in connection.execute("SELECT sha256 FROM assets")}
        connection.executemany(
            """INSERT INTO original_files(path, root, sha256, size_bytes) VALUES (?, ?, ?, ?)
               ON CONFLICT(path) DO UPDATE SET root = excluded.root,
                   sha256 = excluded.sha256, size_bytes = excluded.size_bytes""",
            [(str(item.path), str(root), item.sha256, item.size) for item in found],
        )
        connection.executemany(
            """INSERT INTO assets(sha256,size_bytes,relative_path,rating,imported_at)
               VALUES (?, ?, ?, ?, ?) ON CONFLICT(sha256) DO NOTHING""",
            [
                (sha, image.size, relative_object_path(sha).as_posix(), DEFAULT_RATING, now)
                for sha, image in images.items()
            ],
        )
        connection.executemany(
            """INSERT INTO asset_sources(sha256,source_kind,path,provenance,original_sha256,imported_at)
               VALUES (?, 'original_dataset', ?, ?, '', ?) ON CONFLICT DO NOTHING""",
            [
                (
                    item.sha256,
                    str(item.path),
                    json.dumps(
                        {"dataset": item.dataset, "folder": item.folder}, ensure_ascii=False
                    ),
                    now,
                )
                for item in found
            ],
        )
        characters = {
            row[0]
            for row in connection.execute(
                "SELECT id FROM tags WHERE kind = 'character' AND active = 1"
            )
        }
        out = connection.execute(
            "SELECT id FROM tags WHERE kind = 'character' AND namespace = '' AND name_key = 'outoftag'"
        ).fetchone()
        out_id = out[0] if out else None
        for sha in images:
            legacy_sha = matches.get(sha)
            before, _ = annotations.read_state(connection, sha)
            if legacy_sha is not None and legacy_sha != sha:
                # The cached record remains available for historical model runs and audit.
                if legacy_sha not in images:
                    connection.execute(
                        "INSERT INTO legacy_replacements VALUES (?, ?) ON CONFLICT DO NOTHING",
                        (legacy_sha, sha),
                    )
                linked += 1
                legacy, _ = annotations.read_state(connection, legacy_sha)
            else:
                legacy = before
            candidates = folder_labels.get(sha, {})
            if not candidates and legacy == before:
                continue
            known = {
                tag_id: item
                for tag_id, item in before.annotations.items()
                if item.source != MODEL_OUTPUT_SOURCE
            }
            inherited = {
                tag_id: item
                for tag_id, item in legacy.annotations.items()
                if item.source != MODEL_OUTPUT_SOURCE
            }
            unknown = (candidates.keys() | inherited.keys()) - known.keys()
            if sha in original_shas:
                unknown -= annotations.explicitly_removed_tags(connection, sha, unknown)
            if legacy_sha is not None and legacy_sha != sha:
                unknown -= annotations.explicitly_removed_tags(connection, legacy_sha, unknown)
            labels = dict(known)
            for tag_id in unknown & inherited.keys():
                labels[tag_id] = inherited[tag_id]
            if (
                out_id is not None
                and out_id not in known
                and any(
                    tag in characters and item.value == "present" for tag, item in known.items()
                )
            ):
                labels.pop(out_id, None)
            has_out = out_id is not None and out_id in labels and labels[out_id].value == "present"
            if has_out:
                for tag_id in (characters - {out_id}) - known.keys():
                    if tag_id in labels and labels[tag_id].value == "present":
                        labels.pop(tag_id)
            additions = (unknown & candidates.keys()) - labels.keys()
            for tag_id in additions:
                if candidates[tag_id] != "character" or not has_out:
                    labels[tag_id] = annotations.Annotation("present", "original_folder", False)
                    seeded += 1
            has_character = any(
                tag in characters and item.value == "present" for tag, item in labels.items()
            )
            state = before.state
            if state == "unlabeled" and has_character:
                state = "archived"
            elif state == "unlabeled" and labels:
                state = "review"
            after = annotations.AssetState(
                state,
                legacy.rating
                if sha not in original_shas or before.rating == "unknown"
                else before.rating,
                before.group_id or legacy.group_id,
                before.annotations if labels == known else labels,
            )
            if after != before:
                annotations.write_state(connection, sha, before, after)
        connection.execute(
            "INSERT INTO library_metadata VALUES ('original_dataset_root', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(root),),
        )
        index_review_paths(connection, root, (item.path for item in found))
        scanned_paths = {str(item.path) for item in found}
        stale_paths = [
            path
            for (path,) in connection.execute(
                "SELECT path FROM original_files WHERE root = ?", (str(root),)
            )
            if path not in scanned_paths and not scan_errors.is_protected(path)
        ]
        if stale_paths:
            _delete_stale_paths(connection, stale_paths)
        if errors:
            LOG.warning(
                "Encountered %d read error(s) while indexing %s; preserved unreadable paths.",
                errors,
                root,
            )
    return {
        "files": len(found),
        "originals": len(images),
        "linked": linked,
        "arranged_labels": seeded,
        "ambiguous": len(images.keys() & ambiguous),
        "errors": errors,
    }


def _delete_stale_paths(connection: sqlite3.Connection, stale_paths: list[str]) -> None:
    for group in batched(stale_paths, 500):
        placeholders = ",".join("?" for _ in group)
        connection.execute(f"DELETE FROM original_files WHERE path IN ({placeholders})", group)
        connection.execute(
            f"""DELETE FROM asset_sources
                WHERE source_kind = 'original_dataset' AND path IN ({placeholders})""",
            group,
        )


def _scan_originals_incremental(
    root: Path,
    existing: dict[str, tuple[str, int]],
    *,
    verify_hashes: bool = False,
    _scan_errors: _ScanErrors | None = None,
) -> tuple[dict[str, OriginalImage], int, int, int]:
    """Walk root, reusing cached SHA-256 for unchanged (path, size) unless verify_hashes is set."""
    if not root.is_dir():
        raise NotADirectoryError(f"原图目录不存在或未挂载：{root}")
    scanned: dict[str, OriginalImage] = {}
    reused = 0
    hashed = 0
    scan_errors = _scan_errors if _scan_errors is not None else _ScanErrors()

    for directory, folders, filenames in os.walk(root, onerror=scan_errors.record_walk_error):
        folder_root = Path(directory)
        folders[:] = sorted(
            folder
            for folder in folders
            if not (folder_root / folder).is_symlink() and not (folder_root / folder).is_junction()
        )
        parents = folder_root.relative_to(root).parts
        dataset = parents[0] if parents else ""
        folder = parents[1] if len(parents) > 1 else ""
        for name in filenames:
            path = folder_root / name
            if path.suffix.lower() not in ALLOWED_SUFFIXES or path.is_symlink():
                continue
            path_str = str(path)
            try:
                if not verify_hashes and path_str in existing:
                    stat = path.stat()
                    prev_sha, prev_size = existing[path_str]
                    if stat.st_size > 0 and stat.st_size == prev_size:
                        scanned[path_str] = OriginalImage(
                            path, prev_sha, stat.st_size, dataset, folder
                        )
                        reused += 1
                        continue
                with path.open("rb") as handle:
                    before = os.fstat(handle.fileno())
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                    after = os.fstat(handle.fileno())
                if before.st_size <= 0 or (before.st_size, before.st_mtime_ns) != (
                    after.st_size,
                    after.st_mtime_ns,
                ):
                    raise OSError(f"Original image is empty or changed while syncing: {path}")
            except OSError as error:
                scan_errors.record_file_error(path, error)
                continue
            scanned[path_str] = OriginalImage(path, digest, after.st_size, dataset, folder)
            hashed += 1
            if hashed % 1000 == 0:
                LOG.info("Hashed %d new/moved original files", hashed)
    return scanned, reused, hashed, scan_errors.count


def sync_original_dataset(
    library: Library,
    root: Path | None = None,
    *,
    verify_hashes: bool = False,
) -> dict[str, int]:
    """Reconcile moved, renamed, added, or deleted files in the original dataset directory.

    - Moved or renamed files keep their exact SHA-256 identity and all existing tags/ratings.
    - Unchanged (path, size_bytes) entries skip re-hashing for fast scans.
    - Deleted original files have their dead paths pruned; assets with no physical file left
      anywhere are marked 'excluded', while archived assets that still have a managed copy
      are demoted back to 'review' or 'unlabeled'.
    """
    target = root if root is not None else library.original_dataset_root()
    if target is None:
        raise ValueError("尚未配置原图目录，请先索引原图目录。")
    target = target.expanduser().absolute()
    if not target.is_dir():
        raise NotADirectoryError(f"原图目录不存在或未挂载：{target}")

    with connect(library.db_path) as connection:
        existing = {
            path: (sha, size)
            for path, sha, size in connection.execute(
                "SELECT path, sha256, size_bytes FROM original_files WHERE root = ?",
                (str(target),),
            )
        }

    scan_errors = _ScanErrors()
    scanned, reused, hashed, errors = _scan_originals_incremental(
        target, existing, verify_hashes=verify_hashes, _scan_errors=scan_errors
    )

    protected_paths = (
        {path for path in existing if scan_errors.is_protected(path)} if errors else set()
    )
    protected_shas = {existing[path][0] for path in protected_paths}
    stale_paths = sorted(existing.keys() - scanned.keys() - protected_paths)
    changed_paths = [
        path
        for path, image in scanned.items()
        if existing.get(path) != (image.sha256, image.size)
    ]
    existing_shas = {sha for sha, _ in existing.values()}
    stale_shas = {existing[path][0] for path in stale_paths}
    scanned_shas = {image.sha256 for image in scanned.values()}
    newly_changed_shas = {scanned[path].sha256 for path in changed_paths}
    if errors:
        LOG.warning(
            "Encountered %d read error(s) while syncing %s; preserving %d unreadable path(s) from pruning.",
            errors,
            target,
            len(protected_paths),
        )

    now = annotations.utc_now()
    added = 0
    moved = 0
    reconciled = reconcile_restored_deletions(library)
    restored = len(reconciled.restored)
    missing_excluded = 0
    demoted_archived = 0

    with connect(library.db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        if changed_paths:
            known_assets = {
                sha for (sha,) in connection.execute("SELECT sha256 FROM assets")
            }
            changed_images = [scanned[path] for path in changed_paths]
            new_images_by_sha = {
                image.sha256: image
                for image in changed_images
                if image.sha256 not in known_assets
            }
            added = len(new_images_by_sha)
            connection.executemany(
                """INSERT INTO original_files(path, root, sha256, size_bytes) VALUES (?, ?, ?, ?)
                   ON CONFLICT(path) DO UPDATE SET root = excluded.root,
                       sha256 = excluded.sha256, size_bytes = excluded.size_bytes""",
                [
                    (str(item.path), str(target), item.sha256, item.size)
                    for item in changed_images
                ],
            )
            if new_images_by_sha:
                connection.executemany(
                    """INSERT INTO assets(sha256,size_bytes,relative_path,rating,imported_at)
                       VALUES (?, ?, ?, ?, ?) ON CONFLICT(sha256) DO NOTHING""",
                    [
                        (sha, image.size, relative_object_path(sha).as_posix(), DEFAULT_RATING, now)
                        for sha, image in new_images_by_sha.items()
                    ],
                )
            connection.executemany(
                """INSERT INTO asset_sources
                   (sha256,source_kind,path,provenance,original_sha256,imported_at)
                   VALUES (?, 'original_dataset', ?, ?, '', ?) ON CONFLICT DO NOTHING""",
                [
                    (
                        item.sha256,
                        str(item.path),
                        json.dumps(
                            {"dataset": item.dataset, "folder": item.folder}, ensure_ascii=False
                        ),
                        now,
                    )
                    for item in changed_images
                ],
            )
            index_review_paths(connection, target, (item.path for item in changed_images))

        if stale_paths:
            _delete_stale_paths(connection, stale_paths)

        active_tags = {
            row[0]: row[1]
            for row in connection.execute("SELECT id, kind FROM tags WHERE active = 1")
        }

        # Count moved/renamed files and restore previously-missing assets that reappeared on disk.
        moved = len(stale_shas & scanned_shas)
        reappeared_shas = newly_changed_shas - existing_shas
        for sha in sorted(reappeared_shas):
            before, _ = annotations.read_state(connection, sha)
            tombstone = connection.execute(
                "SELECT previous_state FROM asset_deletions WHERE sha256 = ?", (sha,)
            ).fetchone()
            if before.state != "excluded":
                if tombstone is not None:
                    connection.execute("DELETE FROM asset_deletions WHERE sha256 = ?", (sha,))
                continue
            prior_state = tombstone["previous_state"] if tombstone is not None else None
            has_character = any(
                active_tags.get(tag_id) == "character"
                and item.value == "present"
                and item.source != MODEL_OUTPUT_SOURCE
                for tag_id, item in before.annotations.items()
            )
            has_manual_tag = any(
                tag_id in active_tags
                and item.value == "present"
                and item.source != MODEL_OUTPUT_SOURCE
                for tag_id, item in before.annotations.items()
            )
            if prior_state in {"archived", "review", "unlabeled"}:
                next_state = prior_state
            else:
                next_state = (
                    "archived"
                    if has_character
                    else ("review" if has_manual_tag else "unlabeled")
                )
            after = annotations.AssetState(
                next_state, before.rating, before.group_id, before.annotations
            )
            annotations.write_state(connection, sha, before, after)
            if tombstone is not None:
                connection.execute("DELETE FROM asset_deletions WHERE sha256 = ?", (sha,))
            restored += 1

        # Verify every active (non-excluded, non-replaced) asset outside scanned_shas still has a real file.
        candidate_rows = connection.execute(
            """SELECT a.sha256, a.state FROM assets a
               WHERE a.state <> 'excluded'
                 AND NOT EXISTS (
                     SELECT 1 FROM legacy_replacements r WHERE r.legacy_sha256 = a.sha256
                 )"""
        ).fetchall()
        outside_root = (
            []
            if scan_errors.unattributed
            else [
                row["sha256"]
                for row in candidate_rows
                if row["sha256"] not in scanned_shas and row["sha256"] not in protected_shas
            ]
        )
        other_live_originals = (
            maintenance.original_paths(connection, outside_root) if outside_root else {}
        )
        for sha in outside_root:
            if sha in other_live_originals:
                continue
            has_managed = managed_object_path(library.root, sha).is_file()
            before, _ = annotations.read_state(connection, sha)
            if not has_managed:
                if before.state != "excluded":
                    after = annotations.AssetState(
                        "excluded", before.rating, before.group_id, before.annotations
                    )
                    annotations.write_state(connection, sha, before, after)
                    missing_excluded += 1
            elif before.state == "archived":
                has_manual_tag = any(
                    tag_id in active_tags
                    and item.value == "present"
                    and item.source != MODEL_OUTPUT_SOURCE
                    for tag_id, item in before.annotations.items()
                )
                next_state = "review" if has_manual_tag else "unlabeled"
                after = annotations.AssetState(
                    next_state, before.rating, before.group_id, before.annotations
                )
                annotations.write_state(connection, sha, before, after)
                demoted_archived += 1

    return {
        "scanned": len(scanned),
        "reused": reused,
        "hashed": hashed,
        "moved": moved,
        "added": added,
        "restored": restored,
        "removed_paths": len(stale_paths),
        "missing_excluded": missing_excluded,
        "demoted_archived": demoted_archived,
        "errors": errors,
    }
