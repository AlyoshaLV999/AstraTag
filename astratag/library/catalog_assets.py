"""Asset ingestion, path lookup, gallery queries, and count mixins for Library."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

from ..core.image_files import sha256_file
from . import annotations, maintenance
from .annotations import BatchChange, read_state, record_batch, utc_now
from .catalog_helpers import (
    _ACTIVE_OUTPUT,
    _NOT_REPLACED,
    _OUTPUT_TAGS,
    _SOURCE_DATASET_SQL,
    _TRAINING_MEMBERSHIP,
    _asset,
    _asset_filter,
    _choice,
    _key,
    _output_tag_scope,
    _placeholders,
    _source,
    _text,
)
from .models import (
    ASSET_STATES,
    DEFAULT_RATING,
    MODEL_OUTPUT_SOURCE,
    PENDING_REVIEW_GROUP,
    SUPPORTED_IMAGE_SUFFIXES,
    Asset,
    AssetSource,
    ImportResult,
)
from .objects import stage_file, validate_digest, verify_image
from .original_review import NEEDS_LABEL, REVIEW_FILES
from .out_of_tag import find_compacted_live_targets
from .schema import connect


class _AssetCatalogMixin:
    """Asset lifecycle, file ingestion, gallery filtering, and count queries."""

    def original_dataset_root(self) -> Path | None:
        """Return the configured external original dataset directory, if any."""
        with connect(self.db_path) as connection:
            row = connection.execute(
                "SELECT value FROM library_metadata WHERE key = 'original_dataset_root'"
            ).fetchone()
        return Path(row[0]) if row is not None and row[0] else None

    def has_live_original(self, sha256: str) -> bool:
        """Return True if an archived asset still has a physically reachable backing file."""
        return sha256 in self.live_original_shas((sha256,))

    def live_original_shas(self, shas: Iterable[str]) -> set[str]:
        """Return the subset of SHA-256 digests that still have a physically reachable original."""
        digests = tuple(dict.fromkeys(map(validate_digest, shas)))
        if not digests:
            return set()
        with connect(self.db_path) as connection:
            found = set(maintenance.original_paths(connection, digests))
            if len(found) == len(digests):
                return found
            row = connection.execute(
                "SELECT value FROM library_metadata WHERE key = 'original_dataset_root'"
            ).fetchone()
        if row is None or not row[0]:
            return found | {sha for sha in digests if sha not in found and self.object_path(sha).is_file()}
        # Do not treat files as missing when an external dataset drive is disconnected.
        if not Path(row[0]).is_dir():
            return set(digests)
        return found

    def demote_missing_original(self, sha256: str) -> Asset:
        """Clean dead original paths for an archived asset and return it to active workflow."""
        validate_digest(sha256)
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            dead_paths = [
                filename
                for (filename,) in connection.execute(
                    "SELECT path FROM original_files WHERE sha256 = ?", (sha256,)
                )
                if not Path(filename).is_file()
            ]
            if dead_paths:
                placeholders = _placeholders(dead_paths)
                connection.execute(
                    f"DELETE FROM original_files WHERE path IN ({placeholders})",
                    dead_paths,
                )
                connection.execute(
                    f"""DELETE FROM asset_sources
                        WHERE sha256 = ? AND source_kind = 'original_dataset'
                          AND path IN ({placeholders})""",
                    (sha256, *dead_paths),
                )
            before, _ = read_state(connection, sha256)
            if before.state == "archived":
                active_tags = {
                    row[0]
                    for row in connection.execute("SELECT id FROM tags WHERE active = 1")
                }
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
                annotations.write_state(connection, sha256, before, after)
            row = connection.execute("SELECT * FROM assets WHERE sha256 = ?", (sha256,)).fetchone()
            return _asset(row)

    def reopen_untagged_archived(self, sha256: str) -> Asset:
        """Return an archived asset with no active tags to unlabeled so inference can queue it."""
        validate_digest(sha256)
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            before, _ = read_state(connection, sha256)
            if before.state == "archived":
                active_tags = {
                    row[0]
                    for row in connection.execute("SELECT id FROM tags WHERE active = 1")
                }
                has_manual_tag = any(
                    tag_id in active_tags
                    and item.value == "present"
                    and item.source != MODEL_OUTPUT_SOURCE
                    for tag_id, item in before.annotations.items()
                )
                if not has_manual_tag:
                    after = annotations.AssetState(
                        "unlabeled", before.rating, before.group_id, before.annotations
                    )
                    annotations.write_state(connection, sha256, before, after)
            row = connection.execute("SELECT * FROM assets WHERE sha256 = ?", (sha256,)).fetchone()
            return _asset(row)

    def import_file(
        self,
        path: Path,
        *,
        source_kind: str = "file",
        provenance: str = "",
        original_sha256: str | None = None,
        expected_sha256: str | None = None,
        initial_state: str = "unlabeled",
    ) -> ImportResult:
        """Copy an image and record its source, retaining existing metadata on a hash match."""
        source = Path(path).expanduser().absolute()
        source_kind = _text(source_kind, "source kind")
        initial_state = _choice(initial_state, ASSET_STATES, "asset state")
        original_digest = validate_digest(original_sha256) if original_sha256 is not None else ""
        if expected_sha256 is not None:
            validate_digest(expected_sha256)
        suffix = source.suffix.lower()
        if suffix not in SUPPORTED_IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image extension: {suffix or '(none)'}")
        with stage_file(source, self.staging_path) as (staged, digest, size_bytes):
            if expected_sha256 is not None and digest != expected_sha256:
                raise ValueError(f"Image bytes changed since the import plan: {source}")
            destination = self.object_path(digest)
            installed = destination.is_file() and sha256_file(destination) == digest
            if not installed and not destination.is_file():
                backing = self.asset_path(digest)
                installed = backing != destination and sha256_file(backing) == digest
            if not installed:
                verify_image(staged, suffix)
                destination.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.replace(staged, destination)
                except PermissionError:
                    # A concurrent import may already have installed the same hash on Windows.
                    if not destination.is_file() or sha256_file(destination) != digest:
                        raise
            relative_path = destination.relative_to(self.root).as_posix()
            with connect(self.db_path) as connection:
                connection.execute("BEGIN IMMEDIATE")
                created = (
                    connection.execute(
                        """INSERT INTO assets (sha256, size_bytes, relative_path, state, rating, imported_at)
                       VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (sha256) DO NOTHING""",
                        (
                            digest,
                            size_bytes,
                            relative_path,
                            initial_state,
                            DEFAULT_RATING,
                            utc_now(),
                        ),
                    ).rowcount
                    == 1
                )
                connection.execute(
                    """INSERT INTO asset_sources
                       (sha256,source_kind,path,provenance,original_sha256,imported_at)
                       VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT (sha256,source_kind,path,provenance,original_sha256) DO NOTHING""",
                    (digest, source_kind, str(source), provenance, original_digest, utc_now()),
                )
                row = connection.execute(
                    "SELECT * FROM assets WHERE sha256 = ?", (digest,)
                ).fetchone()
                if not created and row["state"] == "excluded":
                    has_tombstone = (
                        connection.execute(
                            "SELECT 1 FROM asset_deletions WHERE sha256 = ?", (digest,)
                        ).fetchone()
                        is not None
                    )
                    if has_tombstone:
                        before, _ = read_state(connection, digest)
                        active_tags = {
                            r[0] for r in connection.execute("SELECT id FROM tags WHERE active = 1")
                        }
                        has_manual = any(
                            tag_id in active_tags
                            and item.value == "present"
                            and item.source != MODEL_OUTPUT_SOURCE
                            for tag_id, item in before.annotations.items()
                        )
                        next_state = "review" if has_manual else "unlabeled"
                        after = annotations.AssetState(
                            next_state, before.rating, before.group_id, before.annotations
                        )
                        annotations.write_state(connection, digest, before, after)
                        connection.execute(
                            "DELETE FROM asset_deletions WHERE sha256 = ?", (digest,)
                        )
                        row = connection.execute(
                            "SELECT * FROM assets WHERE sha256 = ?", (digest,)
                        ).fetchone()
                return ImportResult(_asset(row), created)

    def import_workflow_inputs(
        self, paths: Sequence[Path]
    ) -> tuple[list[tuple[Path, Asset]], list[tuple[Path, Exception]]]:
        """Batch-hash and register workflow_input files with minimal I/O and one DB transaction."""
        if not paths:
            return [], []
        failures: list[tuple[Path, Exception]] = []
        candidates: list[tuple[Path, str]] = []
        for raw in paths:
            source = Path(raw).expanduser().absolute()
            suffix = source.suffix.lower()
            if suffix not in SUPPORTED_IMAGE_SUFFIXES:
                failures.append((raw, ValueError(f"Unsupported image extension: {suffix or '(none)'}")))
            else:
                candidates.append((raw, str(source)))
        if not candidates:
            return [], failures

        def hash_one(item: tuple[Path, str]) -> tuple[Path, Path, str, int] | tuple[Path, Exception]:
            orig_path, abs_str = item
            source = Path(abs_str)
            try:
                with source.open("rb") as handle:
                    before = os.fstat(handle.fileno())
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                    after = os.fstat(handle.fileno())
                if before.st_size <= 0 or (before.st_size, before.st_mtime_ns) != (
                    after.st_size,
                    after.st_mtime_ns,
                ):
                    raise ValueError(f"Image is empty or changed while reading: {source}")
                return (orig_path, source, digest, after.st_size)
            except (OSError, ValueError) as error:
                return (orig_path, error)

        workers = min(8, max(2, os.cpu_count() or 4))
        hashed: list[tuple[Path, Path, str, int]] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for outcome in pool.map(hash_one, candidates):
                if len(outcome) == 2:
                    failures.append(outcome)  # type: ignore[arg-type]
                else:
                    hashed.append(outcome)  # type: ignore[arg-type]
        if not hashed:
            return [], failures

        unique_by_sha: dict[str, tuple[Path, int]] = {}
        for _orig, source, digest, size_bytes in hashed:
            unique_by_sha.setdefault(digest, (source, size_bytes))

        with connect(self.db_path) as connection:
            live_originals = maintenance.original_paths(connection, unique_by_sha)
            compacted_targets = find_compacted_live_targets(
                connection,
                [sha for sha in unique_by_sha if sha not in live_originals],
            )

        bad_digests: dict[str, Exception] = {}
        for digest, (source, size_bytes) in unique_by_sha.items():
            if digest in live_originals or digest in compacted_targets:
                continue
            destination = self.object_path(digest)
            try:
                if destination.is_file() and destination.stat().st_size == size_bytes:
                    continue
                with stage_file(source, self.staging_path) as (staged, staged_digest, _):
                    if staged_digest != digest:
                        raise ValueError(f"Image bytes changed while importing: {source}")
                    verify_image(staged, source.suffix.lower())
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.replace(staged, destination)
                    except PermissionError:
                        if not destination.is_file() or sha256_file(destination) != digest:
                            raise
            except (OSError, ValueError) as error:
                bad_digests[digest] = error

        valid_hashed: list[tuple[Path, Path, str, int]] = []
        for orig_path, source, digest, size_bytes in hashed:
            if digest in bad_digests:
                failures.append((orig_path, bad_digests[digest]))
            else:
                valid_hashed.append((orig_path, source, digest, size_bytes))
        if not valid_hashed:
            return [], failures

        now = utc_now()
        to_register = {
            digest: size
            for _o, _s, digest, size in valid_hashed
            if digest not in compacted_targets
        }
        all_lookup_shas = set(to_register) | set(compacted_targets.values())
        assets_by_sha: dict[str, Asset] = {}
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            if to_register:
                connection.executemany(
                    """INSERT INTO assets (sha256, size_bytes, relative_path, state, rating, imported_at)
                       VALUES (?, ?, ?, 'unlabeled', ?, ?) ON CONFLICT (sha256) DO NOTHING""",
                    [
                        (
                            digest,
                            size_bytes,
                            self.object_path(digest).relative_to(self.root).as_posix(),
                            DEFAULT_RATING,
                            now,
                        )
                        for digest, size_bytes in to_register.items()
                    ],
                )
                connection.executemany(
                    """INSERT INTO asset_sources
                       (sha256,source_kind,path,provenance,original_sha256,imported_at)
                       VALUES (?, 'workflow_input', ?, '', '', ?)
                       ON CONFLICT (sha256,source_kind,path,provenance,original_sha256) DO NOTHING""",
                    [
                        (digest, str(source), now)
                        for _orig, source, digest, _size in valid_hashed
                        if digest in to_register
                    ],
                )
            for chunk in batched(all_lookup_shas, 500):
                for row in connection.execute(
                    f"SELECT * FROM assets WHERE sha256 IN ({_placeholders(chunk)})",
                    chunk,
                ):
                    assets_by_sha[row["sha256"]] = _asset(row)

        imported = [
            (orig_path, assets_by_sha[compacted_targets.get(digest, digest)])
            for orig_path, _source, digest, _size in valid_hashed
        ]
        return imported, failures

    def get_asset(self, sha256: str) -> Asset | None:
        """Return the current row for a file hash, if registered."""
        validate_digest(sha256)
        with connect(self.db_path) as connection:
            row = connection.execute("SELECT * FROM assets WHERE sha256 = ?", (sha256,)).fetchone()
            return _asset(row) if row is not None else None

    def get_sources(self, sha256: str) -> list[AssetSource]:
        """Return deduplicated source observations in import order."""
        validate_digest(sha256)
        with connect(self.db_path) as connection:
            rows = connection.execute(
                "SELECT * FROM asset_sources WHERE sha256 = ? ORDER BY id", (sha256,)
            )
            return [_source(row) for row in rows]

    def get_primary_sources(self, shas: Iterable[str]) -> dict[str, AssetSource]:
        """Read the first recorded source for each given asset in one query."""
        digests = tuple(dict.fromkeys(map(validate_digest, shas)))
        if not digests:
            return {}
        sources = {}
        with connect(self.db_path) as connection:
            for group in batched(digests, 500):
                rows = connection.execute(
                    f"""SELECT * FROM asset_sources WHERE id IN (
                        SELECT MIN(id) FROM asset_sources
                        WHERE sha256 IN ({_placeholders(group)}) GROUP BY sha256
                    )""",
                    group,
                )
                sources.update((row["sha256"], _source(row)) for row in rows)
        return sources

    def list_source_kinds(self) -> list[str]:
        """Return source types used by at least one import."""
        with connect(self.db_path) as connection:
            rows = connection.execute(
                "SELECT DISTINCT source_kind FROM asset_sources ORDER BY source_kind"
            )
            return [row["source_kind"] for row in rows]

    def find_original_matches(self, original_sha256: str) -> list[Asset]:
        """Find derivative assets that declare the specified legacy source identity."""
        validate_digest(original_sha256)
        with connect(self.db_path) as connection:
            rows = connection.execute(
                """SELECT a.* FROM assets a WHERE EXISTS (
                       SELECT 1 FROM asset_sources s WHERE s.sha256 = a.sha256 AND s.original_sha256 = ?
                   ) ORDER BY a.sha256""",
                (original_sha256,),
            )
            return [_asset(row) for row in rows]

    def list_assets(
        self,
        *,
        dataset: str | None = None,
        tag_group: str | None = None,
        included_tag_groups: Iterable[str] = (),
        excluded_tag_groups: Iterable[str] = (),
        legacy_folder: str | None = None,
        state: str | None = None,
        rating: str | None = None,
        tag_ids: Iterable[int] = (),
        match_all: bool = True,
        exact_single_tag: bool = False,
        source_kind: str | None = None,
        source_query: str | None = None,
        group_id: str | None = None,
        output_view: str | int | None = None,
        include_excluded: bool = True,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[Asset]:
        """Filter by source and tags. Legacy folders match one exact provenance row."""
        predicate, parameters = _asset_filter(
            dataset=dataset,
            tag_group=tag_group,
            included_tag_groups=included_tag_groups,
            excluded_tag_groups=excluded_tag_groups,
            legacy_folder=legacy_folder,
            state=state,
            rating=rating,
            tag_ids=tag_ids,
            match_all=match_all,
            exact_single_tag=exact_single_tag,
            source_kind=source_kind,
            source_query=source_query,
            group_id=group_id,
            output_view=output_view,
        )
        if (limit is not None and limit < 0) or offset < 0:
            raise ValueError("Pagination limit and offset cannot be negative")
        if not include_excluded and state != "excluded":
            predicate += " AND a.state != 'excluded'"
        source_guard = "" if output_view is not None else f"AND l.source <> '{MODEL_OUTPUT_SOURCE}'"
        group_key = _key(tag_group) if tag_group is not None and _key(tag_group) != PENDING_REVIEW_GROUP else None
        primary_tag_sql = (
            f"SELECT MIN(CASE WHEN ? IS NOT NULL AND t.namespace = ? "
            f"THEN char(1) ELSE char(2) END || t.namespace || char(31) || t.name) "
            f"FROM asset_tags l JOIN tags t ON t.id = l.tag_id "
            f"WHERE l.sha256 = a.sha256 AND l.value = 'present' AND t.active = 1 {source_guard}"
        )
        query_params = [group_key, group_key, *parameters, -1 if limit is None else limit, offset]
        with connect(self.db_path) as connection:
            rows = connection.execute(
                f"""SELECT a.*, ({primary_tag_sql}) AS _primary_tag
                    FROM assets a
                    WHERE {predicate}
                    ORDER BY _primary_tag IS NULL, _primary_tag COLLATE NOCASE, a.imported_at DESC, a.sha256
                    LIMIT ? OFFSET ?""",
                query_params,
            )
            return [_asset(row) for row in rows]

    def tag_counts(
        self,
        *,
        dataset: str | None = None,
        tag_group: str | None = None,
        included_tag_groups: Iterable[str] = (),
        excluded_tag_groups: Iterable[str] = (),
        legacy_folder: str | None = None,
        state: str | None = None,
        rating: str | None = None,
        tag_ids: Iterable[int] = (),
        match_all: bool = True,
        exact_single_tag: bool = False,
        source_kind: str | None = None,
        source_query: str | None = None,
        group_id: str | None = None,
        output_view: str | int | None = None,
        include_excluded: bool = False,
    ) -> dict[int, int]:
        """Count confirmed positive tags over the current unpaginated gallery result.

        Selected tags restrict the cohort using the same intersection, union or exact
        single-tag semantics as list_assets. Missing IDs have a count of zero.
        """
        predicate, parameters = _asset_filter(
            dataset=dataset,
            tag_group=tag_group,
            included_tag_groups=included_tag_groups,
            excluded_tag_groups=excluded_tag_groups,
            legacy_folder=legacy_folder,
            state=state,
            rating=rating,
            tag_ids=tag_ids,
            match_all=match_all,
            exact_single_tag=exact_single_tag,
            source_kind=source_kind,
            source_query=source_query,
            group_id=group_id,
            output_view=output_view,
        )
        if not include_excluded and state != "excluded":
            predicate += " AND a.state != 'excluded'"
        with connect(self.db_path) as connection:
            if tag_group is not None and _key(tag_group) == PENDING_REVIEW_GROUP:
                return self._pending_folder_counts(connection, predicate, parameters)
            if output_view is None:
                predicate += f" AND label.source <> '{MODEL_OUTPUT_SOURCE}'"
            rows = connection.execute(
                f"""SELECT label.tag_id, COUNT(*) AS asset_count
                    FROM assets a
                    JOIN asset_tags label ON label.sha256 = a.sha256 AND label.value = 'present'
                    WHERE {predicate}
                    GROUP BY label.tag_id""",
                parameters,
            )
            return {row["tag_id"]: row["asset_count"] for row in rows}

    def pending_folder_counts(self) -> dict[int, int]:
        """Return nonempty pending folders regardless of the current gallery filters."""
        with connect(self.db_path) as connection:
            return self._pending_folder_counts(
                connection, f"{_NOT_REPLACED} AND a.state <> 'excluded' AND {NEEDS_LABEL}", []
            )

    @staticmethod
    def _pending_folder_counts(
        connection: sqlite3.Connection, predicate: str, parameters: list[str | int]
    ) -> dict[int, int]:
        return dict(
            connection.execute(
                f"""SELECT folder.tag_id, COUNT(DISTINCT f.sha256)
                    {REVIEW_FILES} JOIN assets a ON a.sha256 = f.sha256
                    WHERE {predicate} GROUP BY folder.tag_id""",
                parameters,
            )
        )

    def output_counts(
        self,
        *,
        dataset: str | None = None,
        tag_group: str | None = None,
        included_tag_groups: Iterable[str] = (),
    ) -> tuple[int, int, dict[int, int]]:
        """Count active Output results, its untagged subset and each assigned tag."""
        predicate, parameters = _asset_filter(
            dataset=dataset,
            tag_group=tag_group,
            included_tag_groups=included_tag_groups,
            output_view="all",
        )
        untagged_filter, untagged_parameters = _asset_filter(
            dataset=dataset,
            tag_group=tag_group,
            included_tag_groups=included_tag_groups,
            output_view="untagged",
        )
        scope, scope_parameters = _output_tag_scope(dataset, tag_group, included_tag_groups)
        with connect(self.db_path) as connection:
            connection.execute("BEGIN")
            total = connection.execute(
                f"SELECT COUNT(*) FROM assets a WHERE {predicate}", parameters
            ).fetchone()[0]
            untagged = connection.execute(
                f"SELECT COUNT(*) FROM assets a WHERE {untagged_filter}", untagged_parameters
            ).fetchone()[0]
            counts = connection.execute(
                f"""SELECT assigned.tag_id, COUNT(*) FROM workflow_output o JOIN assets a USING (sha256)
                    JOIN asset_tags assigned ON assigned.sha256 = o.sha256
                    JOIN tags t ON t.id = assigned.tag_id
                    WHERE {predicate} AND t.active = 1 AND assigned.value = 'present' {scope}
                    GROUP BY assigned.tag_id""",
                [*parameters, *scope_parameters],
            )
            return total, untagged, dict(counts)

    def dismiss_output(self, shas: Iterable[str]) -> int:
        """Remove images from Output while allowing a future inference run to re-tag them."""
        digests = tuple(dict.fromkeys(map(validate_digest, shas)))
        with connect(self.db_path) as connection:
            return connection.executemany(
                """UPDATE workflow_output SET dismissed = 1, tags_edited = 0
                   WHERE sha256 = ? AND dismissed = 0""",
                [(sha,) for sha in digests],
            ).rowcount

    def archive_output(self) -> tuple[int, int]:
        """Confirm and archive tagged Output entries in the catalog."""
        change = BatchChange(state="archived", source="manual", confirm_model_output=True)
        with connect(self.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                f"""SELECT a.sha256, EXISTS (SELECT 1 {_OUTPUT_TAGS}) AS eligible
                    FROM workflow_output o JOIN assets a USING (sha256) WHERE {_ACTIVE_OUTPUT}"""
            ).fetchall()
            updates = {}
            for sha, eligible in rows:
                if eligible:
                    before, _ = read_state(connection, sha)
                    updates[sha] = (before, change.apply(before))
            record_batch(connection, updates, change=change)
            return len(updates), len(rows) - len(updates)

    def training_assets(self, dataset: str | None = None) -> list[Asset]:
        """List images already in the training dataset, including legacy imports."""
        predicate, parameters = _asset_filter(dataset=dataset)
        with connect(self.db_path) as connection:
            rows = connection.execute(
                f"SELECT a.* FROM assets a WHERE ({_TRAINING_MEMBERSHIP}) AND {predicate} ORDER BY a.sha256",
                parameters,
            )
            return [_asset(row) for row in rows]

    def training_datasets(self) -> list[str]:
        """List groups with archived originals or other training dataset members."""
        with connect(self.db_path) as connection:
            rows = connection.execute(
                f"""WITH members AS (SELECT a.sha256 FROM assets a
                       WHERE ({_TRAINING_MEMBERSHIP}) AND {_NOT_REPLACED})
                    SELECT {_SOURCE_DATASET_SQL} AS name FROM asset_sources s JOIN members USING (sha256)
                    WHERE name IS NOT NULL AND name <> ''
                      AND NOT EXISTS (SELECT 1 FROM library_metadata WHERE key = 'original_dataset_root')
                    UNION
                    SELECT CASE WHEN t.namespace = '' THEN t.name ELSE t.namespace END
                    FROM asset_tags label JOIN members USING (sha256) JOIN tags t ON t.id = label.tag_id
                    WHERE label.value = 'present' AND t.active = 1 AND t.kind = 'character'
                      AND label.source <> '{MODEL_OUTPUT_SOURCE}'
                    ORDER BY name COLLATE NOCASE"""
            )
            return [row[0] for row in rows]
