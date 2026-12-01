"""Reversible asset soft-deletion via system Recycle Bin and exact-identity restore."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING

from ..core.image_files import sha256_file
from . import annotations
from .annotations import AssetState, BatchChange, utc_now
from .models import MODEL_OUTPUT_SOURCE
from .objects import (
    has_redirect_ancestor,
    is_redirect,
    managed_object_path,
    resolved_within,
    stage_file,
    validate_digest,
)
from .original_review import index_review_paths
from .schema import connect

if TYPE_CHECKING:
    from .catalog import Library

try:
    from send2trash import send2trash
except ImportError:
    send2trash = None

LOG = logging.getLogger(__name__)
_USER_SOURCE_KINDS = ("original_dataset", "workflow_input")


def recycle_bin_available() -> bool:
    """Return whether OS Recycle Bin deletion is available in the current environment."""
    return send2trash is not None


@dataclass(frozen=True, slots=True)
class TrashedFileRecord:
    """One deleted physical file recorded in a soft-delete tombstone."""

    kind: str
    path: str
    root: str = ""
    provenance: str = ""

    def to_payload(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "path": self.path,
            "root": self.root,
            "provenance": self.provenance,
        }

    @classmethod
    def from_payload(cls, raw: object) -> TrashedFileRecord | None:
        if not isinstance(raw, dict):
            return None
        kind = raw.get("kind")
        path = raw.get("path")
        if not isinstance(kind, str) or not isinstance(path, str) or not path:
            return None
        root = raw.get("root")
        provenance = raw.get("provenance")
        return cls(
            kind=kind,
            path=path,
            root=root if isinstance(root, str) else "",
            provenance=provenance if isinstance(provenance, str) else "",
        )


@dataclass(frozen=True, slots=True)
class TrashAssetsResult:
    """Summary of a physical + database soft-deletion run."""

    deleted: tuple[str, ...]
    already_missing: tuple[str, ...]
    trashed_files: int
    removed_objects: int
    failed: dict[str, str]

    @property
    def succeeded(self) -> tuple[str, ...]:
        """Return all digests moved to the excluded tombstone state."""
        return self.deleted + self.already_missing


@dataclass(frozen=True, slots=True)
class RestoreDeletionsResult:
    """Summary of tombstoned assets reconciled back from restored physical files."""

    restored: tuple[str, ...]
    restored_paths: int
    errors: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _AssetDeletePlan:
    sha256: str
    size_bytes: int
    state: str
    output_dismissed: int | None
    user_records: tuple[TrashedFileRecord, ...]
    managed_path: Path


@dataclass(frozen=True, slots=True)
class _PhysicalDeleteOutcome:
    sha256: str
    already_missing: bool
    trashed_files: int
    removed_objects: int
    records: tuple[TrashedFileRecord, ...]


@dataclass(frozen=True, slots=True)
class _PendingRestore:
    sha256: str
    previous_state: str
    previous_output_dismissed: int | None
    restored_records: tuple[TrashedFileRecord, ...]
    has_managed_object: bool


def _is_redirect(path: Path) -> bool:
    return is_redirect(path)


def _unlink_with_retry(path: Path) -> None:
    """Retry brief Windows sharing locks when cleaning redundant cache objects."""
    for delay in (0.0, 0.025, 0.1, 0.25):
        if delay:
            time.sleep(delay)
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or delay == 0.25:
                raise


def _verify_matching_file(
    path: Path, expected_sha: str, expected_size: int, *, stop_at: Path | None = None
) -> None:
    if has_redirect_ancestor(path, stop_at=stop_at):
        raise ValueError(f"拒绝删除链接或重定向路径：{path}")
    stat_result = path.stat()
    if stat_result.st_size != expected_size:
        raise ValueError(
            f"文件大小与库记录不一致，已跳过删除：{path}"
        )
    actual = sha256_file(path)
    if actual != expected_sha:
        raise ValueError(
            f"文件 SHA-256 与库记录不一致，已跳过删除：{path}"
        )


def _trash_single_path(
    path: Path,
    *,
    use_trash: bool,
    deleter: Callable[[str], None] | None,
) -> None:
    normalized = os.path.normpath(str(path))
    if use_trash:
        if deleter is None:
            raise RuntimeError("系统回收站不可用（缺少 send2trash），已阻止删除操作。")
        deleter(normalized)
    else:
        Path(normalized).unlink()


def _load_delete_plans(
    connection: sqlite3.Connection, root: Path, digests: tuple[str, ...]
) -> tuple[list[_AssetDeletePlan], dict[str, str]]:
    plans: list[_AssetDeletePlan] = []
    failed: dict[str, str] = {}
    asset_rows: dict[str, sqlite3.Row] = {}
    original_rows: dict[str, list[sqlite3.Row]] = {sha: [] for sha in digests}
    source_rows: dict[str, list[sqlite3.Row]] = {sha: [] for sha in digests}
    output_rows: dict[str, int] = {}

    for chunk in batched(digests, 500):
        placeholders = ",".join("?" for _ in chunk)
        for row in connection.execute(
            f"SELECT sha256, size_bytes, state FROM assets WHERE sha256 IN ({placeholders})",
            chunk,
        ):
            asset_rows[row["sha256"]] = row
        for row in connection.execute(
            f"SELECT sha256, path, root FROM original_files WHERE sha256 IN ({placeholders}) ORDER BY path",
            chunk,
        ):
            original_rows[row["sha256"]].append(row)
        for row in connection.execute(
            f"""SELECT sha256, source_kind, path, provenance FROM asset_sources
                WHERE sha256 IN ({placeholders}) AND source_kind IN ('original_dataset', 'workflow_input')
                ORDER BY id""",
            chunk,
        ):
            source_rows[row["sha256"]].append(row)
        for row in connection.execute(
            f"SELECT sha256, dismissed FROM workflow_output WHERE sha256 IN ({placeholders})",
            chunk,
        ):
            output_rows[row["sha256"]] = row["dismissed"]

    for sha in digests:
        row = asset_rows.get(sha)
        if row is None:
            failed[sha] = "图库中不存在该图片记录"
            continue
        provenance_by_path: dict[str, str] = {}
        workflow_paths: list[str] = []
        for src in source_rows[sha]:
            norm = os.path.normcase(os.path.normpath(src["path"]))
            if src["source_kind"] == "original_dataset":
                provenance_by_path.setdefault(norm, src["provenance"])
            elif src["source_kind"] == "workflow_input":
                workflow_paths.append(src["path"])

        seen: set[str] = set()
        records: list[TrashedFileRecord] = []
        for orig in original_rows[sha]:
            norm = os.path.normcase(os.path.normpath(orig["path"]))
            if norm in seen:
                continue
            seen.add(norm)
            records.append(
                TrashedFileRecord(
                    kind="original_dataset",
                    path=orig["path"],
                    root=orig["root"],
                    provenance=provenance_by_path.get(norm, ""),
                )
            )
        for wf_path in workflow_paths:
            norm = os.path.normcase(os.path.normpath(wf_path))
            if norm in seen:
                continue
            seen.add(norm)
            records.append(TrashedFileRecord(kind="workflow_input", path=wf_path))

        plans.append(
            _AssetDeletePlan(
                sha256=sha,
                size_bytes=row["size_bytes"],
                state=row["state"],
                output_dismissed=output_rows.get(sha),
                user_records=tuple(records),
                managed_path=managed_object_path(root, sha),
            )
        )
    return plans, failed


def _execute_physical_delete(
    plan: _AssetDeletePlan,
    *,
    use_trash: bool,
    deleter: Callable[[str], None] | None,
) -> _PhysicalDeleteOutcome:
    existing_user: list[tuple[TrashedFileRecord, Path]] = []
    for record in plan.user_records:
        candidate = Path(record.path)
        if candidate.is_file():
            stop_at = Path(record.root) if record.root else None
            _verify_matching_file(candidate, plan.sha256, plan.size_bytes, stop_at=stop_at)
            existing_user.append((record, candidate))

    managed_exists = plan.managed_path.is_file()
    if existing_user:
        trashed_count = 0
        for _record, candidate in existing_user:
            _trash_single_path(candidate, use_trash=use_trash, deleter=deleter)
            trashed_count += 1
        removed_objects = 0
        managed_root = plan.managed_path.parents[2]
        if managed_exists and not has_redirect_ancestor(plan.managed_path, stop_at=managed_root):
            try:
                _unlink_with_retry(plan.managed_path)
                removed_objects = 1
            except OSError as error:
                # User files are already trashed; keep tombstone commit intact rather than losing state.
                LOG.warning(
                    "已移入回收站但清理冗余托管副本失败 %s：%s", plan.managed_path, error
                )
        return _PhysicalDeleteOutcome(
            sha256=plan.sha256,
            already_missing=False,
            trashed_files=trashed_count,
            removed_objects=removed_objects,
            records=plan.user_records,
        )

    if managed_exists:
        managed_root = plan.managed_path.parents[2]
        _verify_matching_file(
            plan.managed_path, plan.sha256, plan.size_bytes, stop_at=managed_root
        )
        _trash_single_path(plan.managed_path, use_trash=use_trash, deleter=deleter)
        records = (
            *plan.user_records,
            TrashedFileRecord(kind="managed_object", path=str(plan.managed_path)),
        )
        return _PhysicalDeleteOutcome(
            sha256=plan.sha256,
            already_missing=False,
            trashed_files=1,
            removed_objects=1,
            records=records,
        )

    return _PhysicalDeleteOutcome(
        sha256=plan.sha256,
        already_missing=True,
        trashed_files=0,
        removed_objects=0,
        records=plan.user_records,
    )


def _merge_tombstone_records(
    existing_raw: str | None, current_records: tuple[TrashedFileRecord, ...]
) -> list[dict[str, str]]:
    merged: list[TrashedFileRecord] = []
    seen: set[tuple[str, str]] = set()
    for record in current_records:
        key = (record.kind, os.path.normcase(os.path.normpath(record.path)))
        if key not in seen:
            seen.add(key)
            merged.append(record)
    if existing_raw:
        try:
            decoded = json.loads(existing_raw)
        except json.JSONDecodeError:
            decoded = ()
        if isinstance(decoded, list):
            for entry in decoded:
                parsed = TrashedFileRecord.from_payload(entry)
                if parsed is None:
                    continue
                key = (parsed.kind, os.path.normcase(os.path.normpath(parsed.path)))
                if key not in seen:
                    seen.add(key)
                    merged.append(parsed)
    return [item.to_payload() for item in merged]


def trash_assets(
    library: Library,
    shas: Iterable[str],
    *,
    use_trash: bool = True,
    trash_fn: Callable[[str], None] | None = None,
) -> TrashAssetsResult:
    """Move selected gallery images to the OS Recycle Bin and write soft-delete tombstones."""
    digests = tuple(dict.fromkeys(map(validate_digest, shas)))
    if not digests:
        return TrashAssetsResult((), (), 0, 0, {})
    deleter = trash_fn if trash_fn is not None else send2trash
    if use_trash and deleter is None:
        raise RuntimeError("系统回收站不可用（未安装 send2trash），已阻止删除操作。")

    with connect(library.db_path) as connection:
        plans, failed = _load_delete_plans(connection, library.root, digests)

    outcomes: list[_PhysicalDeleteOutcome] = []
    plan_by_sha = {plan.sha256: plan for plan in plans}
    for plan in plans:
        try:
            outcomes.append(
                _execute_physical_delete(plan, use_trash=use_trash, deleter=deleter)
            )
        except (OSError, ValueError, RuntimeError) as error:
            failed[plan.sha256] = str(error)

    if not outcomes:
        return TrashAssetsResult((), (), 0, 0, failed)

    now = utc_now()
    deleted: list[str] = []
    already_missing: list[str] = []
    trashed_files = 0
    removed_objects = 0
    change = BatchChange(state="excluded", source="asset_delete")

    with connect(library.db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing_tombstones: dict[str, sqlite3.Row] = {}
        for chunk in batched([outcome.sha256 for outcome in outcomes], 500):
            placeholders = ",".join("?" for _ in chunk)
            for row in connection.execute(
                f"SELECT * FROM asset_deletions WHERE sha256 IN ({placeholders})",
                chunk,
            ):
                existing_tombstones[row["sha256"]] = row

        updates: dict[str, tuple[AssetState, AssetState]] = {}
        for outcome in outcomes:
            before, _ = annotations.read_state(connection, outcome.sha256)
            after = change.apply(before)
            updates[outcome.sha256] = (before, after)

        batch_id = annotations.record_batch(connection, updates, change=change)
        for outcome in outcomes:
            sha = outcome.sha256
            before = updates[sha][0]
            prior_tombstone = existing_tombstones.get(sha)
            previous_state = (
                prior_tombstone["previous_state"]
                if prior_tombstone is not None and before.state == "excluded"
                else before.state
            )
            previous_dismissed = (
                prior_tombstone["previous_output_dismissed"]
                if prior_tombstone is not None and before.state == "excluded"
                else plan_by_sha[sha].output_dismissed
            )
            merged_paths = _merge_tombstone_records(
                prior_tombstone["trashed_paths"] if prior_tombstone is not None else None,
                outcome.records,
            )
            connection.execute(
                """UPDATE workflow_output SET dismissed = 1, tags_edited = 0
                   WHERE sha256 = ?""",
                (sha,),
            )
            original_paths_to_remove = [
                record.path
                for record in outcome.records
                if record.kind == "original_dataset"
            ]
            if original_paths_to_remove:
                placeholders = ",".join("?" for _ in original_paths_to_remove)
                connection.execute(
                    f"DELETE FROM original_files WHERE sha256 = ? AND path IN ({placeholders})",
                    (sha, *original_paths_to_remove),
                )
            user_paths = [
                record.path
                for record in outcome.records
                if record.kind in _USER_SOURCE_KINDS
            ]
            if user_paths:
                placeholders = ",".join("?" for _ in user_paths)
                connection.execute(
                    f"""DELETE FROM asset_sources
                        WHERE sha256 = ? AND source_kind IN ('original_dataset', 'workflow_input')
                          AND path IN ({placeholders})""",
                    (sha, *user_paths),
                )
            connection.execute(
                """INSERT INTO asset_deletions
                   (sha256, previous_state, previous_output_dismissed, trashed_paths, deleted_at, batch_id)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(sha256) DO UPDATE SET
                       previous_state = excluded.previous_state,
                       previous_output_dismissed = excluded.previous_output_dismissed,
                       trashed_paths = excluded.trashed_paths,
                       deleted_at = excluded.deleted_at,
                       batch_id = excluded.batch_id""",
                (
                    sha,
                    previous_state,
                    previous_dismissed,
                    json.dumps(merged_paths, ensure_ascii=False),
                    now,
                    batch_id,
                ),
            )
            trashed_files += outcome.trashed_files
            removed_objects += outcome.removed_objects
            if outcome.already_missing:
                already_missing.append(sha)
            else:
                deleted.append(sha)

    return TrashAssetsResult(
        deleted=tuple(deleted),
        already_missing=tuple(already_missing),
        trashed_files=trashed_files,
        removed_objects=removed_objects,
        failed=failed,
    )


def _infer_restored_state(
    connection: sqlite3.Connection,
    sha: str,
    before: AssetState,
    *,
    previous_state: str,
    has_live_original: bool,
    has_original_root: bool,
) -> str:
    active_tags = {
        row[0]: row[1]
        for row in connection.execute("SELECT id, kind FROM tags WHERE active = 1")
    }
    has_manual = any(
        tag_id in active_tags
        and item.value == "present"
        and item.source != MODEL_OUTPUT_SOURCE
        for tag_id, item in before.annotations.items()
    )
    has_character = any(
        active_tags.get(tag_id) == "character"
        and item.value == "present"
        and item.source != MODEL_OUTPUT_SOURCE
        for tag_id, item in before.annotations.items()
    )
    if previous_state == "archived":
        if has_live_original or not has_original_root:
            return "archived"
        return "review" if has_manual else "unlabeled"
    if previous_state in {"review", "unlabeled"}:
        return previous_state
    if (has_live_original or not has_original_root) and has_character:
        return "archived"
    return "review" if has_manual else "unlabeled"


def reconcile_restored_deletions(library: Library) -> RestoreDeletionsResult:
    """Detect files restored from Recycle Bin against tombstones and recover their catalog state."""
    with connect(library.db_path) as connection:
        rows = connection.execute(
            """SELECT d.sha256, d.previous_state, d.previous_output_dismissed, d.trashed_paths,
                      a.size_bytes, a.state AS current_state
               FROM asset_deletions d JOIN assets a USING (sha256)
               ORDER BY d.sha256"""
        ).fetchall()

    if not rows:
        return RestoreDeletionsResult((), 0, ())

    stale_shas: list[str] = []
    pending: list[_PendingRestore] = []
    errors: list[str] = []

    for row in rows:
        sha = row["sha256"]
        if row["current_state"] != "excluded":
            stale_shas.append(sha)
            continue
        try:
            decoded = json.loads(row["trashed_paths"])
        except json.JSONDecodeError:
            decoded = ()
        records = (
            tuple(
                parsed
                for entry in decoded
                if (parsed := TrashedFileRecord.from_payload(entry)) is not None
            )
            if isinstance(decoded, list)
            else ()
        )

        restored_records: list[TrashedFileRecord] = []
        workflow_source_for_object: Path | None = None
        for record in records:
            candidate = Path(record.path)
            stop_at = Path(record.root) if record.root else None
            if not candidate.is_file() or has_redirect_ancestor(candidate, stop_at=stop_at):
                continue
            try:
                if candidate.stat().st_size != row["size_bytes"]:
                    continue
                if sha256_file(candidate) != sha:
                    continue
            except OSError as error:
                errors.append(f"校验还原文件失败 {candidate}：{error}")
                continue
            restored_records.append(record)
            if record.kind == "workflow_input" and workflow_source_for_object is None:
                workflow_source_for_object = candidate

        managed = library.object_path(sha)
        has_managed = False
        if managed.is_file() and not has_redirect_ancestor(managed, stop_at=library.root):
            try:
                has_managed = (
                    managed.stat().st_size == row["size_bytes"] and sha256_file(managed) == sha
                )
            except OSError:
                has_managed = False

        if workflow_source_for_object is not None and not has_managed:
            try:
                with stage_file(workflow_source_for_object, library.staging_path) as (
                    staged,
                    staged_digest,
                    _,
                ):
                    if staged_digest == sha:
                        managed.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(staged, managed)
                        has_managed = True
            except OSError as error:
                errors.append(f"重建托管副本失败 {workflow_source_for_object}：{error}")

        expects_managed_restore = not records or any(
            record.kind == "managed_object" for record in records
        )
        if restored_records or (has_managed and expects_managed_restore):
            pending.append(
                _PendingRestore(
                    sha256=sha,
                    previous_state=row["previous_state"],
                    previous_output_dismissed=row["previous_output_dismissed"],
                    restored_records=tuple(restored_records),
                    has_managed_object=has_managed,
                )
            )

    if not stale_shas and not pending:
        return RestoreDeletionsResult((), 0, tuple(errors))

    now = utc_now()
    restored_shas: list[str] = []
    restored_path_count = 0

    with connect(library.db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        if stale_shas:
            connection.executemany(
                "DELETE FROM asset_deletions WHERE sha256 = ?",
                [(sha,) for sha in stale_shas],
            )
        if not pending:
            return RestoreDeletionsResult((), 0, tuple(errors))

        root_row = connection.execute(
            "SELECT value FROM library_metadata WHERE key = 'original_dataset_root'"
        ).fetchone()
        configured_root = Path(root_row[0]) if root_row is not None and root_row[0] else None

        size_by_sha = {
            row["sha256"]: row["size_bytes"]
            for row in rows
            if row["current_state"] == "excluded"
        }
        updates: dict[str, tuple[AssetState, AssetState]] = {}
        next_states: dict[str, str] = {}

        for item in pending:
            sha = item.sha256
            has_live_original = bool(
                connection.execute(
                    "SELECT 1 FROM original_files WHERE sha256 = ? LIMIT 1", (sha,)
                ).fetchone()
            )
            for record in item.restored_records:
                restored_path_count += 1
                if record.kind == "original_dataset":
                    target_path = Path(record.path)
                    root_path = Path(record.root) if record.root else configured_root
                    if root_path is not None:
                        connection.execute(
                            """INSERT INTO original_files(path, root, sha256, size_bytes)
                               VALUES (?, ?, ?, ?)
                               ON CONFLICT(path) DO UPDATE SET root = excluded.root,
                                   sha256 = excluded.sha256, size_bytes = excluded.size_bytes""",
                            (str(target_path), str(root_path), sha, size_by_sha[sha]),
                        )
                        has_live_original = True
                        if (
                            configured_root is not None
                            and os.path.normcase(os.path.normpath(str(root_path)))
                            == os.path.normcase(os.path.normpath(str(configured_root)))
                            and resolved_within(target_path, configured_root)
                        ):
                            index_review_paths(connection, configured_root, (target_path,))
                    connection.execute(
                        """INSERT INTO asset_sources
                           (sha256, source_kind, path, provenance, original_sha256, imported_at)
                           VALUES (?, 'original_dataset', ?, ?, '', ?)
                           ON CONFLICT DO NOTHING""",
                        (sha, str(target_path), record.provenance, now),
                    )
                elif record.kind == "workflow_input":
                    connection.execute(
                        """INSERT INTO asset_sources
                           (sha256, source_kind, path, provenance, original_sha256, imported_at)
                           VALUES (?, 'workflow_input', ?, ?, '', ?)
                           ON CONFLICT DO NOTHING""",
                        (sha, record.path, record.provenance, now),
                    )

            before, _ = annotations.read_state(connection, sha)
            if before.state != "excluded":
                connection.execute("DELETE FROM asset_deletions WHERE sha256 = ?", (sha,))
                continue
            next_state = _infer_restored_state(
                connection,
                sha,
                before,
                previous_state=item.previous_state,
                has_live_original=has_live_original,
                has_original_root=configured_root is not None,
            )
            after = AssetState(next_state, before.rating, before.group_id, before.annotations)
            updates[sha] = (before, after)
            next_states[sha] = next_state

        if updates:
            annotations.record_batch(
                connection,
                updates,
                change=BatchChange(source="asset_restore"),
            )
            for item in pending:
                sha = item.sha256
                if sha not in updates:
                    continue
                if item.previous_output_dismissed == 0 and next_states[sha] not in {
                    "archived",
                    "excluded",
                }:
                    connection.execute(
                        "UPDATE workflow_output SET dismissed = 0 WHERE sha256 = ?",
                        (sha,),
                    )
                connection.execute("DELETE FROM asset_deletions WHERE sha256 = ?", (sha,))
                restored_shas.append(sha)

    return RestoreDeletionsResult(
        restored=tuple(restored_shas),
        restored_paths=restored_path_count,
        errors=tuple(errors),
    )
