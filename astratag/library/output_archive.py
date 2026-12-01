"""File-backed Output archiving and resumable cleanup of exact Input copies."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import batched
from pathlib import Path, PureWindowsPath

from ..core.image_files import ALLOWED_SUFFIXES, sha256_file
from .annotations import BatchChange, read_state, record_batch, utc_now
from .catalog import Library
from .catalog_helpers import _ACTIVE_OUTPUT
from .models import OUT_OF_TAG, Asset, AssetSource
from .objects import has_redirect_ancestor, resolved_within, stage_file, validate_digest
from .original_review import index_review_paths
from .out_of_tag import (
    CompactImage,
    commit_compact_out_of_tag,
    publish_compact_webp,
    stage_compact_webp,
)
from .schema import connect

_CLEANUP_SOURCE = "archive_cleanup_pending"
_ARCHIVE_CHANGE = BatchChange(state="archived", source="dataset_archive", confirm_model_output=True)
_FORMAT_EXTENSIONS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "HEIF": ".heic",
}


@dataclass(frozen=True, slots=True)
class OutputArchiveResult:
    archived: int
    remaining: int
    removed_inputs: int
    errors: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _InputCleanup:
    id: int
    archived_sha256: str
    input_sha256: str
    size_bytes: int
    destinations: tuple[Path, ...]
    source_paths: tuple[Path, ...] = ()


def active_output_shas(library: Library, shas: Iterable[str]) -> set[str]:
    """Return supplied digests registered in Output and still eligible for edits."""
    requested = set(map(validate_digest, shas))
    active: set[str] = set()
    with connect(library.db_path) as connection:
        for chunk in batched(requested, 500):
            placeholders = ",".join("?" for _ in chunk)
            active.update(
                row[0]
                for row in connection.execute(
                    f"""SELECT a.sha256 FROM workflow_output o JOIN assets a USING (sha256)
                       WHERE {_ACTIVE_OUTPUT} AND a.sha256 IN ({placeholders})""",
                    chunk,
                )
            )
    return active


def _archive_group(connection: sqlite3.Connection, sha256: str) -> str | None:
    groups = [
        tag["namespace"]
        or (OUT_OF_TAG if tag["kind"] == "character" and tag["name_key"] == "outoftag" else "")
        for tag in connection.execute(
            """SELECT t.namespace, t.kind, t.name_key
               FROM asset_tags label JOIN tags t ON t.id = label.tag_id
               WHERE label.sha256 = ? AND label.value = 'present' AND t.active = 1""",
            (sha256,),
        )
    ]
    if not groups:
        return None
    if OUT_OF_TAG in groups:
        return OUT_OF_TAG
    counts = Counter(filter(None, groups))
    if not counts:
        return "ungrouped"
    most = max(counts.values())
    tied = sorted(group for group, votes in counts.items() if votes == most)
    # The digest gives each image a stable random choice across retries.
    return tied[int(sha256, 16) % len(tied)]


def _is_redirect(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _group_directory(dataset_root: Path, group: str) -> Path:
    if (
        group in {"", ".", ".."}
        or group.endswith((" ", "."))
        or any(char in '<>:"/\\|?*' or ord(char) < 32 for char in group)
        or PureWindowsPath(group).is_reserved()
    ):
        raise ValueError(f"标签分组不能用作目录名：{group!r}")
    directory = dataset_root / group
    if _is_redirect(directory):
        raise ValueError(f"归档分组目录不能是链接：{directory}")
    directory.mkdir(exist_ok=True)
    return directory


def _verified(path: Path, sha256: str) -> None:
    if _is_redirect(path) or not path.is_file() or sha256_file(path) != sha256:
        raise ValueError(f"归档文件无法通过 SHA-256 校验：{path}")


def _publish_staged(staged: Path, destination: Path) -> bool:
    """Publish a complete file without replacing an existing destination."""
    try:
        os.link(staged, destination)
    except FileExistsError:
        return False
    except OSError:
        if os.name != "nt":
            raise
        # Windows rename is atomic within the staging volume and refuses to overwrite.
        try:
            staged.rename(destination)
        except FileExistsError:
            return False
    return True


def _archive_file(staged: Path, source: Path, directory: Path, sha256: str) -> Path:
    for suffix in range(10_000):
        stem = f"{source.stem[:100]}_{sha256[:8]}"
        if suffix > 1:
            stem = f"{stem}_{suffix}"
        name = source.name if not suffix else f"{stem}{source.suffix}"
        destination = directory / name
        if _is_redirect(destination):
            continue
        if not destination.exists() and _publish_staged(staged, destination):
            _verified(destination, sha256)
            return destination
        if (
            not _is_redirect(destination)
            and destination.is_file()
            and sha256_file(destination) == sha256
        ):
            return destination
    raise FileExistsError(f"找不到可用的归档文件名：{source.name}")


def _record_archive_location(
    connection: sqlite3.Connection,
    asset: Asset,
    destination: Path,
    dataset_root: Path,
    group: str,
) -> None:
    connection.execute(
        """INSERT INTO original_files (path, root, sha256, size_bytes) VALUES (?, ?, ?, ?)
           ON CONFLICT(path) DO UPDATE SET root = excluded.root,
               sha256 = excluded.sha256, size_bytes = excluded.size_bytes""",
        (str(destination), str(dataset_root), asset.sha256, asset.size_bytes),
    )
    root = connection.execute(
        "SELECT value FROM library_metadata WHERE key = 'original_dataset_root'"
    ).fetchone()
    if root is not None and Path(root[0]) == dataset_root:
        index_review_paths(connection, dataset_root, (destination,))
    connection.execute(
        """INSERT INTO asset_sources
           (sha256, source_kind, path, provenance, original_sha256, imported_at)
           VALUES (?, 'original_dataset', ?, ?, '', ?) ON CONFLICT DO NOTHING""",
        (asset.sha256, str(destination), json.dumps({"dataset": group, "folder": ""}), utc_now()),
    )


def _norm_path_key(path: Path) -> str:
    return os.path.normcase(os.path.normpath(str(path.expanduser().absolute())))


def _is_protected_path(path: Path, protected_roots: tuple[Path, ...]) -> bool:
    return any(resolved_within(path, root) for root in protected_roots)


def _safe_archive_filename(candidate: str) -> Path | None:
    name = Path(candidate).name
    if not name or name in {".", ".."}:
        return None
    if any(char in '<>:"/\\|?*' or ord(char) < 32 for char in name):
        return None
    if name.endswith((" ", ".")):
        return None
    parsed = Path(name)
    if parsed.suffix.lower() not in ALLOWED_SUFFIXES:
        return None
    if not parsed.stem or parsed.stem.endswith((" ", ".")) or PureWindowsPath(parsed.stem).is_reserved():
        return None
    return parsed


def _managed_fallback_filename(
    managed: Path, asset: Asset, recorded_sources: Sequence[AssetSource]
) -> Path:
    for item in reversed(recorded_sources):
        if (
            item.source_kind == "workflow_input"
            and item.path
            and (safe := _safe_archive_filename(item.path)) is not None
        ):
            return safe
    for item in reversed(recorded_sources):
        if (
            item.source_kind != _CLEANUP_SOURCE
            and item.path
            and (safe := _safe_archive_filename(item.path)) is not None
        ):
            return safe

    from PIL import Image

    try:
        with Image.open(managed) as image:
            image_format = image.format
    except OSError as error:
        raise ValueError(f"无法读取受管对象图片格式 {managed}：{error}") from error
    extension = _FORMAT_EXTENSIONS.get(image_format or "")
    if extension is None:
        raise ValueError(f"不支持的受管对象图片格式 {image_format!r}：{managed}")
    return Path(f"{asset.sha256[:16]}{extension}")


def _verified_workflow_sources(
    asset: Asset, recorded_sources: Sequence[AssetSource]
) -> list[Path]:
    verified: list[Path] = []
    seen: set[str] = set()
    for item in reversed(recorded_sources):
        if item.source_kind != "workflow_input" or not item.path:
            continue
        path = Path(item.path).expanduser().absolute()
        key = _norm_path_key(path)
        if key in seen:
            continue
        seen.add(key)
        if path.suffix.lower() not in ALLOWED_SUFFIXES:
            continue
        if _is_redirect(path) or has_redirect_ancestor(path):
            continue
        try:
            before = path.lstat()
            if not stat.S_ISREG(before.st_mode) or before.st_size != asset.size_bytes:
                continue
            if _input_digest(path, before) != asset.sha256:
                continue
        except (OSError, ValueError):
            continue
        verified.append(path)
    return verified


def _resolve_archive_source(
    library: Library,
    asset: Asset,
    recorded_sources: Sequence[AssetSource],
    live_workflow: Sequence[Path],
    input_sources: Mapping[str, list[Path]],
    *,
    input_root: Path,
    protected_roots: tuple[Path, ...],
) -> tuple[Path, Path, bool, tuple[Path, ...]]:
    cleanup_source_paths = tuple(
        path
        for path in live_workflow
        if not _is_protected_path(path, protected_roots) and not resolved_within(path, input_root)
    )
    if live_workflow:
        chosen = live_workflow[0]
        return chosen, Path(chosen.name), False, cleanup_source_paths
    if paths := input_sources.get(asset.sha256):
        chosen = paths[0]
        return chosen, Path(chosen.name), False, cleanup_source_paths
    managed = library.object_path(asset.sha256)
    if not _is_redirect(managed) and managed.is_file():
        try:
            before = managed.lstat()
            if (
                stat.S_ISREG(before.st_mode)
                and before.st_size == asset.size_bytes
                and _input_digest(managed, before) == asset.sha256
            ):
                fallback_name = _managed_fallback_filename(managed, asset, recorded_sources)
                return managed, fallback_name, True, ()
        except OSError as error:
            raise ValueError(f"无法读取受管对象 {managed}：{error}") from error
    raise ValueError("在记录的源路径、Input 目录及受管对象库中均找不到同哈希的原图")


def _commit_archive(
    library: Library,
    asset: Asset,
    group: str,
    source_name: Path,
    staged: Path,
    *,
    input_root: Path,
    dataset_root: Path,
    cleanup_source_paths: tuple[Path, ...] = (),
) -> None:
    with connect(library.db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            f"""SELECT a.revision FROM workflow_output o JOIN assets a USING (sha256)
                WHERE {_ACTIVE_OUTPUT} AND a.sha256 = ?""",
            (asset.sha256,),
        ).fetchone()
        if (
            row is None
            or row[0] != asset.revision
            or _archive_group(connection, asset.sha256) != group
        ):
            raise ValueError("归档过程中图片或标签发生更改，Input 文件已保留")
        if _is_redirect(staged.parent) or not resolved_within(staged.parent, dataset_root):
            raise ValueError(f"归档路径已偏离目标目录：{staged.parent}")

        destination = _archive_file(staged, source_name, staged.parent, asset.sha256)
        _record_archive_location(connection, asset, destination, dataset_root, group)
        connection.execute(
            """DELETE FROM asset_sources WHERE sha256 = ? AND source_kind = ? AND path = ?
                 AND json_extract(provenance, '$.root') = ?""",
            (asset.sha256, _CLEANUP_SOURCE, str(input_root), str(dataset_root)),
        )
        provenance_payload: dict[str, object] = {
            "root": str(dataset_root),
            "destinations": [str(destination)],
        }
        if cleanup_source_paths:
            provenance_payload["source_paths"] = [str(path) for path in cleanup_source_paths]
        connection.execute(
            """INSERT INTO asset_sources
               (sha256, source_kind, path, provenance, original_sha256, imported_at)
               VALUES (?, ?, ?, ?, '', ?)""",
            (
                asset.sha256,
                _CLEANUP_SOURCE,
                str(input_root),
                json.dumps(provenance_payload),
                utc_now(),
            ),
        )
        before, _ = read_state(connection, asset.sha256)
        record_batch(
            connection,
            {asset.sha256: (before, _ARCHIVE_CHANGE.apply(before))},
            change=_ARCHIVE_CHANGE,
        )


def _commit_compact_out_of_tag_archive(
    library: Library,
    asset: Asset,
    source_name: Path,
    compact: CompactImage,
    directory: Path,
    *,
    input_root: Path,
    dataset_root: Path,
    cleanup_source_paths: tuple[Path, ...] = (),
) -> Asset:
    with connect(library.db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            f"""SELECT a.revision FROM workflow_output o JOIN assets a USING (sha256)
                WHERE {_ACTIVE_OUTPUT} AND a.sha256 = ?""",
            (asset.sha256,),
        ).fetchone()
        if (
            row is None
            or row[0] != asset.revision
            or _archive_group(connection, asset.sha256) != OUT_OF_TAG
        ):
            raise ValueError("归档过程中图片或标签发生更改，Input 文件已保留")
        if _is_redirect(directory) or not resolved_within(directory, dataset_root):
            raise ValueError(f"归档路径已偏离目标目录：{directory}")

        destination = publish_compact_webp(
            compact.staged_path, source_name.stem, directory, compact.compact_sha256
        )
        archived_asset, _ = commit_compact_out_of_tag(
            connection,
            library.root,
            compact=compact,
            destination=destination,
            out_of_tag_root=dataset_root,
            supersede_sha=asset.sha256,
            batch_source="dataset_archive",
        )
        connection.execute(
            """DELETE FROM asset_sources WHERE sha256 = ? AND source_kind = ? AND path = ?
                 AND json_extract(provenance, '$.root') = ?""",
            (archived_asset.sha256, _CLEANUP_SOURCE, str(input_root), str(dataset_root)),
        )
        provenance_payload: dict[str, object] = {
            "root": str(dataset_root),
            "destinations": [str(destination)],
            "input_sha256": asset.sha256,
            "input_size_bytes": asset.size_bytes,
        }
        if cleanup_source_paths:
            provenance_payload["source_paths"] = [str(path) for path in cleanup_source_paths]
        connection.execute(
            """INSERT INTO asset_sources
               (sha256, source_kind, path, provenance, original_sha256, imported_at)
               VALUES (?, ?, ?, ?, '', ?)""",
            (
                archived_asset.sha256,
                _CLEANUP_SOURCE,
                str(input_root),
                json.dumps(provenance_payload),
                utc_now(),
            ),
        )
        return archived_asset


def _pending_cleanup(
    library: Library,
    input_root: Path,
    dataset_root: Path,
    requested: set[str] | None,
) -> list[_InputCleanup]:
    with connect(library.db_path) as connection:
        pending: list[_InputCleanup] = []
        for row in connection.execute(
            """SELECT s.id, s.sha256, a.size_bytes, s.provenance
               FROM asset_sources s JOIN assets a USING (sha256)
               WHERE s.source_kind = ? AND s.path = ? AND a.state = 'archived'
                 AND json_extract(s.provenance, '$.root') = ?""",
            (_CLEANUP_SOURCE, str(input_root), str(dataset_root)),
        ):
            payload = json.loads(row["provenance"])
            input_sha = payload.get("input_sha256") or row["sha256"]
            input_size = int(payload.get("input_size_bytes") or row["size_bytes"])
            destinations = tuple(map(Path, payload.get("destinations") or ()))
            source_paths = tuple(map(Path, payload.get("source_paths") or ()))
            if requested is None or row["sha256"] in requested or input_sha in requested:
                pending.append(
                    _InputCleanup(
                        row["id"],
                        row["sha256"],
                        input_sha,
                        input_size,
                        destinations,
                        source_paths,
                    )
                )
        return pending


def _same_file_version(left: os.stat_result, right: os.stat_result) -> bool:
    # Access time can change during hashing.
    return (left.st_dev, left.st_ino, left.st_size, left.st_mtime_ns) == (
        right.st_dev,
        right.st_ino,
        right.st_size,
        right.st_mtime_ns,
    )


def _input_digest(path: Path, before: os.stat_result) -> str:
    with path.open("rb") as handle:
        opened = os.fstat(handle.fileno())
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if not _same_file_version(before, opened) or not _same_file_version(before, path.lstat()):
        raise ValueError(f"Input 文件在校验期间发生变化：{path}")
    return digest


def _matching_input_files(
    input_root: Path,
    expected: Mapping[str, int],
    on_error: Callable[[Exception], None],
) -> Iterator[tuple[str, Path, os.stat_result]]:
    sizes = set(expected.values())
    if not sizes or not input_root.exists():
        return
    for base, folders, filenames in os.walk(input_root, onerror=on_error):
        parent = Path(base)
        folders[:] = [name for name in folders if not _is_redirect(parent / name)]
        folders.sort()
        for name in sorted(filenames):
            path = parent / name
            try:
                before = path.lstat()
                if (
                    not stat.S_ISREG(before.st_mode)
                    or before.st_size not in sizes
                    or _is_redirect(path)
                ):
                    continue
                digest = _input_digest(path, before)
                if digest in expected:
                    if not resolved_within(path, input_root):
                        raise ValueError("路径已偏离 Input 目录")
                    yield digest, path, before
            except FileNotFoundError:
                continue
            except (OSError, ValueError) as error:
                on_error(ValueError(f"无法校验 Input 文件 {path}：{error}"))


def _remove_input_copies(
    input_root: Path, expected: Mapping[str, int], errors: list[str]
) -> tuple[int, set[str]]:
    completed = set(expected)
    removed = 0

    def on_error(error: Exception) -> None:
        completed.clear()
        errors.append(str(error))

    for digest, path, verified in _matching_input_files(input_root, expected, on_error):
        try:
            if not _same_file_version(verified, path.lstat()) or not resolved_within(
                path, input_root
            ):
                raise ValueError("文件在清理前发生变化")
            path.unlink()
            removed += 1
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as error:
            completed.discard(digest)
            errors.append(f"无法清理 Input 文件 {path}：{error}")
    return removed, completed


def _remove_recorded_source_copies(
    eligible: Sequence[_InputCleanup],
    protected_roots: tuple[Path, ...],
    errors: list[str],
) -> tuple[int, set[int]]:
    completed_ids = {item.id for item in eligible}
    removed = 0
    unlinked_keys: set[str] = set()
    for item in eligible:
        seen_item_keys: set[str] = set()
        for raw_path in item.source_paths:
            path = raw_path.expanduser().absolute()
            key = _norm_path_key(path)
            if key in seen_item_keys or key in unlinked_keys:
                continue
            seen_item_keys.add(key)
            try:
                if not path.exists() and not _is_redirect(path):
                    continue
                if _is_redirect(path) or has_redirect_ancestor(path):
                    raise ValueError("拒绝清理链接或重定向路径")
                if _is_protected_path(path, protected_roots):
                    raise ValueError("源路径位于受保护目录内，拒绝清理")
                before = path.lstat()
                if not stat.S_ISREG(before.st_mode) or before.st_size != item.size_bytes:
                    continue
                digest = _input_digest(path, before)
                if digest != item.input_sha256:
                    continue
                if not _same_file_version(before, path.lstat()) or _is_protected_path(
                    path, protected_roots
                ):
                    raise ValueError("文件在清理前发生变化")
                path.unlink()
                removed += 1
                unlinked_keys.add(key)
            except FileNotFoundError:
                continue
            except (OSError, ValueError) as error:
                completed_ids.discard(item.id)
                errors.append(f"无法清理源目录文件 {path}：{error}")
    return removed, completed_ids


def _finish_cleanup(
    library: Library,
    input_root: Path,
    dataset_root: Path,
    requested: set[str] | None,
    errors: list[str],
    *,
    protected_roots: tuple[Path, ...],
) -> int:
    pending = _pending_cleanup(library, input_root, dataset_root, requested)
    eligible: list[_InputCleanup] = []
    for item in pending:
        try:
            if not item.destinations:
                raise ValueError("找不到已确认的归档路径")
            for destination in item.destinations:
                if not resolved_within(destination, dataset_root) or has_redirect_ancestor(
                    destination, stop_at=dataset_root
                ):
                    raise ValueError(f"归档路径已偏离目标目录：{destination}")
                _verified(destination, item.archived_sha256)
        except (OSError, ValueError) as error:
            errors.append(f"保留 Input 副本 {item.archived_sha256[:12]}：{error}")
        else:
            eligible.append(item)
    if not eligible:
        return 0
    if input_root.exists():
        expected_inputs = {item.input_sha256: item.size_bytes for item in eligible}
        removed, completed_inputs = _remove_input_copies(input_root, expected_inputs, errors)
    else:
        removed = 0
        completed_inputs = {item.input_sha256 for item in eligible}
    source_removed, completed_source_ids = _remove_recorded_source_copies(
        eligible, protected_roots, errors
    )
    removed += source_removed
    completed_ids = [
        (item.id,)
        for item in eligible
        if item.input_sha256 in completed_inputs and item.id in completed_source_ids
    ]
    if completed_ids:
        with connect(library.db_path) as connection:
            connection.executemany("DELETE FROM asset_sources WHERE id = ?", completed_ids)
    return removed


def archive_output_to_dataset(
    library: Library,
    *,
    input_root: Path,
    dataset_root: Path,
    out_of_tag_root: Path | None = None,
    shas: Iterable[str] | None = None,
) -> OutputArchiveResult:
    """Move tagged Output from its recorded source, Input, or managed store into the dataset.

    Use a separate root for OUTOFTAG when supplied.
    A missing group, copy failure or changed review leaves source files intact.
    Failed cleanup remains pending so another archive action can retry it.
    """
    out_of_tag_root = out_of_tag_root or dataset_root
    if any(_is_redirect(root) for root in (dataset_root, out_of_tag_root, input_root)):
        raise ValueError("归档目录和 Input 目录不能是链接")
    dataset_root = dataset_root.resolve()
    out_of_tag_root = out_of_tag_root.resolve()
    input_root = input_root.resolve()
    roots = tuple(dict.fromkeys((dataset_root, out_of_tag_root)))
    protected_roots = tuple(dict.fromkeys((dataset_root, out_of_tag_root, library.root.resolve())))
    if input_root.exists() and not input_root.is_dir():
        raise NotADirectoryError(f"Input 不是目录：{input_root}")
    if any(resolved_within(input_root, root) or resolved_within(root, input_root) for root in roots):
        raise ValueError("归档目录和 Input 目录不能重叠")

    requested = None if shas is None else set(map(validate_digest, shas))
    output = [
        asset
        for asset in library.list_assets(output_view="tagged")
        if requested is None or asset.sha256 in requested
    ]
    errors: list[str] = []
    recorded_by_sha: dict[str, list[AssetSource]] = {}
    live_workflow_by_sha: dict[str, list[Path]] = {}
    for asset in output:
        recorded = library.get_sources(asset.sha256)
        recorded_by_sha[asset.sha256] = recorded
        live_workflow_by_sha[asset.sha256] = _verified_workflow_sources(asset, recorded)

    need_input_scan = {
        asset.sha256: asset.size_bytes
        for asset in output
        if not live_workflow_by_sha[asset.sha256]
    }
    sources: dict[str, list[Path]] = defaultdict(list)
    if need_input_scan:
        for digest, path, _ in _matching_input_files(
            input_root,
            need_input_scan,
            lambda error: errors.append(str(error)),
        ):
            if path.suffix.lower() in ALLOWED_SUFFIXES:
                sources[digest].append(path)

    archived = 0
    for asset in output:
        with connect(library.db_path) as connection:
            group = _archive_group(connection, asset.sha256)
        if group is None:
            continue
        try:
            source, source_name, from_managed, cleanup_source_paths = _resolve_archive_source(
                library,
                asset,
                recorded_by_sha[asset.sha256],
                live_workflow_by_sha[asset.sha256],
                sources,
                input_root=input_root,
                protected_roots=protected_roots,
            )
            target_root = out_of_tag_root if group == OUT_OF_TAG else dataset_root
            if target_root != dataset_root:
                target_root.mkdir(exist_ok=True)
            if not target_root.is_dir():
                raise NotADirectoryError(f"找不到归档目录：{target_root}")
            directory = _group_directory(target_root, group)
            if group == OUT_OF_TAG:
                with stage_compact_webp(
                    source,
                    directory,
                    expected_sha256=asset.sha256,
                    allow_no_suffix=from_managed,
                ) as compact:
                    _commit_compact_out_of_tag_archive(
                        library,
                        asset,
                        source_name,
                        compact,
                        directory,
                        input_root=input_root,
                        dataset_root=target_root,
                        cleanup_source_paths=cleanup_source_paths,
                    )
                managed_copy = library.object_path(asset.sha256)
                if managed_copy.is_file():
                    managed_copy.unlink(missing_ok=True)
            else:
                with stage_file(source, directory) as (staged, digest, _):
                    if digest != asset.sha256:
                        raise ValueError(f"待归档原图的 SHA-256 已变化：{source}")
                    _commit_archive(
                        library,
                        asset,
                        group,
                        source_name,
                        staged,
                        input_root=input_root,
                        dataset_root=target_root,
                        cleanup_source_paths=cleanup_source_paths,
                    )
        except (OSError, ValueError, sqlite3.Error) as error:
            errors.append(f"归档失败 {asset.sha256[:12]}：{error}")
        else:
            archived += 1
    removed = sum(
        _finish_cleanup(
            library, input_root, root, requested, errors, protected_roots=protected_roots
        )
        for root in roots
    )
    return OutputArchiveResult(archived, library.output_counts()[0], removed, tuple(errors))
