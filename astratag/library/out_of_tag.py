"""Compact WebP storage, external move-import, and deduplication for OUTOFTAG."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from PIL import Image, ImageOps

from ..core import preprocessing  # noqa: F401  # Registers HEIC opener with Pillow.
from ..core.image_files import ALLOWED_SUFFIXES, sha256_file
from ..core.preprocessing import MAX_PIXELS
from . import annotations, maintenance
from .annotations import BatchChange, read_state, record_batch, utc_now
from .catalog_helpers import (
    _NOT_REPLACED,
    _apply_character_change,
    _asset,
    _character_labels,
    _get_or_create_tag,
    _placeholders,
)
from .models import DEFAULT_RATING, MODEL_OUTPUT_SOURCE, OUT_OF_TAG, Asset
from .objects import (
    has_redirect_ancestor,
    is_redirect,
    managed_object_path,
    resolved_within,
    validate_digest,
)
from .original_review import index_review_paths
from .schema import connect

if TYPE_CHECKING:
    from .catalog import Library

OUT_OF_TAG_MAX_SIDE = 512
OUT_OF_TAG_WEBP_QUALITY = 85
OUT_OF_TAG_WEBP_METHOD = 4
_ALLOWED_FORMATS = frozenset({"PNG", "JPEG", "WEBP", "HEIF"})
_SUPPORTED_EXIF_OK = frozenset({None, 1})


@dataclass(frozen=True, slots=True)
class CompactImage:
    """Staged compact WebP bytes linked back to their original source hash."""

    staged_path: Path
    compact_sha256: str
    compact_size: int
    original_sha256: str
    original_size: int
    reused_original_bytes: bool


@dataclass(frozen=True, slots=True)
class OutOfTagImportResult:
    """Outcome of moving and compacting one external image directly into OUTOFTAG."""

    asset: Asset
    created: bool
    moved_source: bool
    saved_bytes: int
    destination: Path
    original_sha256: str


@dataclass(frozen=True, slots=True)
class OutOfTagCompactResult:
    """Summary of compacting existing archived OUTOFTAG images in place."""

    converted: int
    already_compact: int
    cleaned_objects: int
    skipped: int
    saved_bytes: int
    errors: tuple[str, ...]


def same_file_version(left: os.stat_result, right: os.stat_result) -> bool:
    """Check whether two stat snapshots still refer to the exact same file bytes."""
    return (left.st_dev, left.st_ino, left.st_size, left.st_mtime_ns) == (
        right.st_dev,
        right.st_ino,
        right.st_size,
        right.st_mtime_ns,
    )


def _read_verified_source_bytes(
    source: Path, *, expected_sha256: str | None = None, allow_no_suffix: bool = False
) -> tuple[bytes, str, int, os.stat_result]:
    if is_redirect(source):
        raise ValueError(f"不能读取链接文件：{source}")
    suffix = source.suffix.lower()
    if suffix not in ALLOWED_SUFFIXES and not (allow_no_suffix and suffix == ""):
        raise ValueError(f"不支持的图片扩展名：{suffix or '(无)'}")
    before = source.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_size <= 0:
        raise ValueError(f"图片文件为空或不是普通文件：{source}")
    with source.open("rb") as handle:
        opened = os.fstat(handle.fileno())
        raw = handle.read()
    after = source.lstat()
    if (
        len(raw) != before.st_size
        or not same_file_version(before, opened)
        or not same_file_version(before, after)
    ):
        raise ValueError(f"图片在读取校验期间发生变化：{source}")
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"图片 SHA-256 校验不一致：{source}")
    return raw, digest, len(raw), before


def _encode_compact_webp_bytes(
    raw: bytes,
    suffix: str,
    *,
    max_side: int,
    quality: int,
) -> tuple[bytes, bool]:
    try:
        with Image.open(BytesIO(raw)) as image:
            if image.format not in _ALLOWED_FORMATS:
                raise ValueError(f"不支持的图片编码：{image.format}")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("不支持动图或多帧图片")
            width, height = image.size
            if width <= 0 or height <= 0 or width * height > MAX_PIXELS:
                raise ValueError(f"不支持的图片尺寸：{width} × {height}")
            orig_format = image.format
            orig_max_side = max(width, height)
            exif_orientation = image.getexif().get(274)
            image.load()
            rgb = ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError(f"无法解码图片：{error}") from error

    if max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    rgb.save(buffer, "WEBP", quality=quality, method=OUT_OF_TAG_WEBP_METHOD)
    webp_bytes = buffer.getvalue()

    if (
        suffix in {".webp", ""}
        and orig_format == "WEBP"
        and orig_max_side <= max_side
        and exif_orientation in _SUPPORTED_EXIF_OK
        and len(webp_bytes) * 10 >= len(raw) * 8
    ):
        return raw, True
    return webp_bytes, False


def _stage_encoded_bytes(
    *,
    output_bytes: bytes,
    original_sha256: str,
    original_size: int,
    reused_original_bytes: bool,
    staging_dir: Path,
) -> tuple[Path, CompactImage]:
    staging_dir.mkdir(parents=True, exist_ok=True)
    staged: Path | None = None
    try:
        with NamedTemporaryFile(dir=staging_dir, suffix=".part", delete=False) as handle:
            staged = Path(handle.name)
            handle.write(output_bytes)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        if staged is not None:
            staged.unlink(missing_ok=True)
        raise
    compact_sha256 = hashlib.sha256(output_bytes).hexdigest()
    return staged, CompactImage(
        staged_path=staged,
        compact_sha256=compact_sha256,
        compact_size=len(output_bytes),
        original_sha256=original_sha256,
        original_size=original_size,
        reused_original_bytes=reused_original_bytes,
    )


@contextmanager
def stage_compact_webp(
    source: Path,
    staging_dir: Path,
    *,
    expected_sha256: str | None = None,
    max_side: int = OUT_OF_TAG_MAX_SIDE,
    quality: int = OUT_OF_TAG_WEBP_QUALITY,
    allow_no_suffix: bool = False,
) -> Iterator[CompactImage]:
    """Read, verify, resize, and stage a compact <=512px WebP image into staging_dir."""
    if max_side < 16:
        raise ValueError("OUTOFTAG 压缩尺寸上限至少为 16px")
    if not 1 <= quality <= 100:
        raise ValueError("OUTOFTAG WebP 压缩质量必须在 1..100 之间")
    raw, original_sha256, original_size, _ = _read_verified_source_bytes(
        source, expected_sha256=expected_sha256, allow_no_suffix=allow_no_suffix
    )
    output_bytes, reused_original_bytes = _encode_compact_webp_bytes(
        raw, source.suffix.lower(), max_side=max_side, quality=quality
    )
    staged, compact = _stage_encoded_bytes(
        output_bytes=output_bytes,
        original_sha256=original_sha256,
        original_size=original_size,
        reused_original_bytes=reused_original_bytes,
        staging_dir=staging_dir,
    )
    try:
        yield compact
    finally:
        staged.unlink(missing_ok=True)


def _publish_staged(staged: Path, destination: Path) -> bool:
    try:
        os.link(staged, destination)
    except FileExistsError:
        return False
    except OSError:
        if os.name != "nt":
            raise
        try:
            staged.rename(destination)
        except FileExistsError:
            return False
    return True


def _verified_file(path: Path, sha256: str) -> None:
    if is_redirect(path) or not path.is_file() or sha256_file(path) != sha256:
        raise ValueError(f"OUTOFTAG 文件无法通过 SHA-256 校验：{path}")


def publish_compact_webp(
    staged: Path, source_stem: str, directory: Path, compact_sha256: str
) -> Path:
    """Publish staged WebP bytes cleanly into directory without overwriting differing files."""
    clean_stem = source_stem.strip() or compact_sha256[:12]
    for suffix in range(10_000):
        stem = clean_stem if suffix == 0 else f"{clean_stem[:100]}_{compact_sha256[:8]}"
        if suffix > 1:
            stem = f"{stem}_{suffix}"
        destination = directory / f"{stem}.webp"
        if is_redirect(destination):
            continue
        if not destination.exists() and _publish_staged(staged, destination):
            _verified_file(destination, compact_sha256)
            return destination
        if (
            not is_redirect(destination)
            and destination.is_file()
            and sha256_file(destination) == compact_sha256
        ):
            return destination
    raise FileExistsError(f"找不到可用的 OUTOFTAG 压缩文件名：{source_stem}")


def compact_provenance() -> str:
    """Build standard provenance metadata for compact OUTOFTAG files."""
    return json.dumps({"dataset": OUT_OF_TAG, "folder": "", "compact": True})


def _record_location(
    connection: sqlite3.Connection,
    *,
    sha256: str,
    size_bytes: int,
    destination: Path,
    out_of_tag_root: Path,
    original_sha256: str,
) -> None:
    now = utc_now()
    connection.execute(
        """INSERT INTO original_files (path, root, sha256, size_bytes) VALUES (?, ?, ?, ?)
           ON CONFLICT(path) DO UPDATE SET root = excluded.root,
               sha256 = excluded.sha256, size_bytes = excluded.size_bytes""",
        (str(destination), str(out_of_tag_root), sha256, size_bytes),
    )
    root = connection.execute(
        "SELECT value FROM library_metadata WHERE key = 'original_dataset_root'"
    ).fetchone()
    if root is not None and Path(root[0]) == out_of_tag_root:
        index_review_paths(connection, out_of_tag_root, (destination,))
    orig_link = original_sha256 if original_sha256 != sha256 else ""
    connection.execute(
        """INSERT INTO asset_sources
           (sha256, source_kind, path, provenance, original_sha256, imported_at)
           VALUES (?, 'original_dataset', ?, ?, ?, ?) ON CONFLICT DO NOTHING""",
        (sha256, str(destination), compact_provenance(), orig_link, now),
    )


def find_compacted_live_targets(
    connection: sqlite3.Connection, original_shas: Iterable[str]
) -> dict[str, str]:
    """Map raw original digests onto their active archived compact SHA-256s if physically live."""
    digests = tuple(dict.fromkeys(map(validate_digest, original_shas)))
    if not digests:
        return {}
    candidates: dict[str, set[str]] = {}
    for chunk in batched(digests, 500):
        placeholders = _placeholders(chunk)
        for row in connection.execute(
            f"""SELECT r.legacy_sha256 AS orig_sha, r.original_sha256 AS target_sha
                FROM legacy_replacements r
                JOIN assets a ON a.sha256 = r.original_sha256
                WHERE r.legacy_sha256 IN ({placeholders})
                  AND a.state = 'archived'
                  AND {_NOT_REPLACED}""",
            chunk,
        ):
            candidates.setdefault(row["orig_sha"], set()).add(row["target_sha"])
        for row in connection.execute(
            f"""SELECT s.original_sha256 AS orig_sha, s.sha256 AS target_sha
                FROM asset_sources s
                JOIN assets a ON a.sha256 = s.sha256
                WHERE s.original_sha256 IN ({placeholders})
                  AND s.original_sha256 <> ''
                  AND a.state = 'archived'
                  AND {_NOT_REPLACED}""",
            chunk,
        ):
            candidates.setdefault(row["orig_sha"], set()).add(row["target_sha"])
    if not candidates:
        return {}
    all_targets = {target for targets in candidates.values() for target in targets}
    live_targets = set(maintenance.original_paths(connection, all_targets))
    resolved: dict[str, str] = {}
    for orig_sha, targets in candidates.items():
        live = sorted(targets & live_targets)
        if live:
            resolved[orig_sha] = live[0]
    return resolved


def commit_compact_out_of_tag(
    connection: sqlite3.Connection,
    library_root: Path,
    *,
    compact: CompactImage,
    destination: Path,
    out_of_tag_root: Path,
    supersede_sha: str | None,
    batch_source: str = "dataset_archive",
    extra_tag_ids: Iterable[int] = (),
) -> tuple[Asset, bool]:
    """Register or update compact OUTOFTAG asset and supersede an uncompressed copy if distinct."""
    now = utc_now()
    out_tag = _get_or_create_tag(connection, "character", "", OUT_OF_TAG)
    rel_path = managed_object_path(library_root, compact.compact_sha256).relative_to(library_root).as_posix()

    distinct_supersede = supersede_sha if (supersede_sha and supersede_sha != compact.compact_sha256) else None
    preserved_rating: str | None = None
    preserved_group: str | None = None
    preserved_non_char_tags: list[int] = list(extra_tag_ids)
    inherited_origins: list[str] = []

    if distinct_supersede is not None:
        old_row = connection.execute(
            "SELECT 1 FROM assets WHERE sha256 = ?", (distinct_supersede,)
        ).fetchone()
        if old_row is None:
            distinct_supersede = None
        else:
            old_before, _ = read_state(connection, distinct_supersede)
            preserved_rating = old_before.rating
            preserved_group = old_before.group_id
            active_non_char = {
                row[0]
                for row in connection.execute(
                    "SELECT id FROM tags WHERE active = 1 AND kind <> 'character'"
                )
            }
            preserved_non_char_tags.extend(
                tag_id
                for tag_id, item in old_before.annotations.items()
                if tag_id in active_non_char
                and item.value == "present"
                and item.source != MODEL_OUTPUT_SOURCE
            )
            inherited_origins = [
                row[0]
                for row in connection.execute(
                    """SELECT DISTINCT original_sha256 FROM asset_sources
                       WHERE sha256 = ? AND original_sha256 <> ''""",
                    (distinct_supersede,),
                )
            ]
            # Inherit split identity through asset_sources.original_sha256.
            if distinct_supersede not in inherited_origins:
                inherited_origins.append(distinct_supersede)

    created = (
        connection.execute(
            """INSERT INTO assets (sha256, size_bytes, relative_path, state, rating, imported_at)
               VALUES (?, ?, ?, 'unlabeled', ?, ?) ON CONFLICT (sha256) DO NOTHING""",
            (
                compact.compact_sha256,
                compact.compact_size,
                rel_path,
                preserved_rating or DEFAULT_RATING,
                now,
            ),
        ).rowcount
        == 1
    )
    connection.execute("DELETE FROM asset_deletions WHERE sha256 = ?", (compact.compact_sha256,))
    _record_location(
        connection,
        sha256=compact.compact_sha256,
        size_bytes=compact.compact_size,
        destination=destination,
        out_of_tag_root=out_of_tag_root,
        original_sha256=compact.original_sha256,
    )
    for extra_origin in inherited_origins:
        if extra_origin != compact.compact_sha256:
            connection.execute(
                """INSERT INTO asset_sources
                   (sha256, source_kind, path, provenance, original_sha256, imported_at)
                   VALUES (?, 'original_dataset', ?, ?, ?, ?) ON CONFLICT DO NOTHING""",
                (
                    compact.compact_sha256,
                    str(destination),
                    compact_provenance(),
                    extra_origin,
                    now,
                ),
            )

    out_id, character_ids = _character_labels(connection)
    desired_labels = {out_tag.id: "present"}
    for tag_id in preserved_non_char_tags:
        desired_labels[tag_id] = "present"
    change = BatchChange(
        labels=desired_labels,
        rating=preserved_rating,
        state="archived",
        group_id=preserved_group,
        source=batch_source,
        confirm_model_output=True,
    )
    before, _ = read_state(connection, compact.compact_sha256)
    after = _apply_character_change(change, before, out_id, character_ids)
    # Clear any non-OUTOFTAG character present labels just in case compact_sha256 existed earlier.
    for tag_id in list(after.annotations):
        if tag_id in character_ids and after.annotations[tag_id].value == "present":
            after.annotations.pop(tag_id, None)
    if before != after:
        record_batch(connection, {compact.compact_sha256: (before, after)}, change=change)
    connection.execute(
        "UPDATE workflow_output SET dismissed = 1, tags_edited = 0 WHERE sha256 = ?",
        (compact.compact_sha256,),
    )

    if distinct_supersede is not None:
        connection.execute(
            "INSERT INTO legacy_replacements (legacy_sha256, original_sha256) VALUES (?, ?) ON CONFLICT DO NOTHING",
            (distinct_supersede, compact.compact_sha256),
        )
        old_state_before, _ = read_state(connection, distinct_supersede)
        if old_state_before.state != "excluded":
            old_state_after = annotations.AssetState(
                "excluded",
                old_state_before.rating,
                old_state_before.group_id,
                old_state_before.annotations,
            )
            annotations.write_state(connection, distinct_supersede, old_state_before, old_state_after)
        connection.execute(
            "UPDATE workflow_output SET dismissed = 1, tags_edited = 0 WHERE sha256 = ?",
            (distinct_supersede,),
        )
        connection.execute("DELETE FROM original_files WHERE sha256 = ?", (distinct_supersede,))
        connection.execute("DELETE FROM asset_deletions WHERE sha256 = ?", (distinct_supersede,))

    row = connection.execute(
        "SELECT * FROM assets WHERE sha256 = ?", (compact.compact_sha256,)
    ).fetchone()
    return _asset(row), created


def _validate_out_of_tag_root(out_of_tag_root: Path) -> tuple[Path, Path]:
    if is_redirect(out_of_tag_root) or has_redirect_ancestor(out_of_tag_root):
        raise ValueError(f"OUTOFTAG 目标根目录不能包含链接：{out_of_tag_root}")
    resolved_root = out_of_tag_root.expanduser().resolve()
    out_dir = resolved_root / OUT_OF_TAG
    if is_redirect(out_dir) or has_redirect_ancestor(out_dir, stop_at=resolved_root):
        raise ValueError(f"OUTOFTAG 归档目录不能是链接：{out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    return resolved_root, out_dir


def _unlink_if_unchanged(source: Path, before_stat: os.stat_result) -> bool:
    if not source.exists():
        return False
    current = source.lstat()
    if is_redirect(source) or not same_file_version(before_stat, current):
        raise ValueError(f"源图片在清理前发生变化，已保留源文件：{source}")
    source.unlink()
    return True


def import_file_to_out_of_tag(
    library: Library,
    path: Path,
    *,
    out_of_tag_root: Path,
    max_side: int = OUT_OF_TAG_MAX_SIDE,
    quality: int = OUT_OF_TAG_WEBP_QUALITY,
) -> OutOfTagImportResult:
    """Move an external image into OUTOFTAG and store it as a compact <=512px WebP."""
    source = Path(path).expanduser().absolute()
    if is_redirect(source) or has_redirect_ancestor(source):
        raise ValueError(f"不能从链接路径移入 OUTOFTAG：{source}")
    resolved_root, out_dir = _validate_out_of_tag_root(out_of_tag_root)
    if resolved_within(source, library.root):
        raise ValueError(f"源图片位于图库内部目录，不能执行外部移入：{source}")
    orig_root = library.original_dataset_root()
    if (
        orig_root is not None
        and orig_root.is_dir()
        and resolved_within(source, orig_root)
        and not resolved_within(source, out_dir)
    ):
        raise ValueError(f"源图片位于原图库目录中，请直接在图库中调整标签：{source}")

    raw, original_sha256, original_size, before_stat = _read_verified_source_bytes(source)

    with connect(library.db_path) as connection:
        existing_row = connection.execute(
            f"""SELECT a.* FROM assets a
                WHERE a.sha256 = ? AND a.state <> 'excluded' AND {_NOT_REPLACED}""",
            (original_sha256,),
        ).fetchone()
        existing_compacted = find_compacted_live_targets(connection, (original_sha256,))
        live_comp_target = existing_compacted.get(original_sha256)
        if live_comp_target is not None:
            comp_row = connection.execute(
                "SELECT * FROM assets WHERE sha256 = ?", (live_comp_target,)
            ).fetchone()
            comp_paths = maintenance.original_paths(connection, (live_comp_target,))
            comp_out_tags = connection.execute(
                """SELECT 1 FROM asset_tags at JOIN tags t ON t.id = at.tag_id
                   WHERE at.sha256 = ? AND at.value = 'present' AND t.active = 1
                     AND t.kind = 'character' AND t.namespace = '' AND t.name_key = 'outoftag'
                     AND at.source <> ?""",
                (live_comp_target, MODEL_OUTPUT_SOURCE),
            ).fetchone()
            if (
                comp_row is not None
                and comp_out_tags is not None
                and live_comp_target in comp_paths
            ):
                existing_dest = comp_paths[live_comp_target]
                _verified_file(existing_dest, live_comp_target)
                moved = False
                if source.resolve() != existing_dest.resolve():
                    moved = _unlink_if_unchanged(source, before_stat)
                return OutOfTagImportResult(
                    asset=_asset(comp_row),
                    created=False,
                    moved_source=moved,
                    saved_bytes=original_size if moved else 0,
                    destination=existing_dest,
                    original_sha256=original_sha256,
                )

        if existing_row is not None:
            has_character = connection.execute(
                """SELECT 1 FROM asset_tags at JOIN tags t ON t.id = at.tag_id
                   WHERE at.sha256 = ? AND at.value = 'present' AND t.active = 1
                     AND t.kind = 'character' AND NOT (t.namespace = '' AND t.name_key = 'outoftag')
                     AND at.source <> ?""",
                (original_sha256, MODEL_OUTPUT_SOURCE),
            ).fetchone()
            if has_character is not None:
                raise ValueError("该图片已在图库中标记为具体角色，不能直接覆盖归档为 OUTOFTAG")
            has_out = connection.execute(
                """SELECT 1 FROM asset_tags at JOIN tags t ON t.id = at.tag_id
                   WHERE at.sha256 = ? AND at.value = 'present' AND t.active = 1
                     AND t.kind = 'character' AND t.namespace = '' AND t.name_key = 'outoftag'
                     AND at.source <> ?""",
                (original_sha256, MODEL_OUTPUT_SOURCE),
            ).fetchone()
            if has_out is not None and existing_row["state"] == "archived":
                orig_paths = maintenance.original_paths(connection, (original_sha256,))
                if original_sha256 in orig_paths and resolved_within(
                    orig_paths[original_sha256], out_dir
                ):
                    existing_dest = orig_paths[original_sha256]
                    _verified_file(existing_dest, original_sha256)
                    moved = False
                    if source.resolve() != existing_dest.resolve():
                        moved = _unlink_if_unchanged(source, before_stat)
                    return OutOfTagImportResult(
                        asset=_asset(existing_row),
                        created=False,
                        moved_source=moved,
                        saved_bytes=original_size if moved else 0,
                        destination=existing_dest,
                        original_sha256=original_sha256,
                    )

    output_bytes, reused_original_bytes = _encode_compact_webp_bytes(
        raw, source.suffix.lower(), max_side=max_side, quality=quality
    )
    staged, compact = _stage_encoded_bytes(
        output_bytes=output_bytes,
        original_sha256=original_sha256,
        original_size=original_size,
        reused_original_bytes=reused_original_bytes,
        staging_dir=out_dir,
    )
    supersede_sha: str | None = None
    try:
        with connect(library.db_path) as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                f"""SELECT a.state FROM assets a WHERE a.sha256 = ? AND a.state <> 'excluded'
                    AND {_NOT_REPLACED}""",
                (original_sha256,),
            ).fetchone()
            if existing is not None:
                has_character = connection.execute(
                    """SELECT 1 FROM asset_tags at JOIN tags t ON t.id = at.tag_id
                       WHERE at.sha256 = ? AND at.value = 'present' AND t.active = 1
                         AND t.kind = 'character' AND NOT (t.namespace = '' AND t.name_key = 'outoftag')
                         AND at.source <> ?""",
                    (original_sha256, MODEL_OUTPUT_SOURCE),
                ).fetchone()
                if has_character is not None:
                    raise ValueError("该图片已在图库中标记为具体角色，不能直接覆盖归档为 OUTOFTAG")
                supersede_sha = original_sha256
            destination = publish_compact_webp(
                compact.staged_path, source.stem, out_dir, compact.compact_sha256
            )
            asset, created = commit_compact_out_of_tag(
                connection,
                library.root,
                compact=compact,
                destination=destination,
                out_of_tag_root=resolved_root,
                supersede_sha=supersede_sha,
                batch_source="dataset_archive",
            )
    finally:
        staged.unlink(missing_ok=True)

    _verified_file(destination, asset.sha256)
    saved_bytes = max(0, compact.original_size - compact.compact_size)
    if supersede_sha is not None and supersede_sha != asset.sha256:
        managed_copy = library.object_path(supersede_sha)
        if managed_copy.is_file() and managed_copy.resolve() != destination.resolve():
            saved_bytes += managed_copy.stat().st_size
            managed_copy.unlink(missing_ok=True)
    moved_source = False
    if source.resolve() != destination.resolve():
        moved_source = _unlink_if_unchanged(source, before_stat)
    return OutOfTagImportResult(
        asset=asset,
        created=created,
        moved_source=moved_source,
        saved_bytes=saved_bytes,
        destination=destination,
        original_sha256=original_sha256,
    )


def compact_out_of_tag_library(
    library: Library,
    *,
    out_of_tag_root: Path,
    max_side: int = OUT_OF_TAG_MAX_SIDE,
    quality: int = OUT_OF_TAG_WEBP_QUALITY,
) -> OutOfTagCompactResult:
    """Convert existing archived OUTOFTAG originals into compact WebP files and prune managed blobs."""
    resolved_root, out_dir = _validate_out_of_tag_root(out_of_tag_root)
    with connect(library.db_path) as connection:
        rows = connection.execute(
            f"""SELECT a.sha256, a.size_bytes
                FROM assets a
                JOIN asset_tags at ON at.sha256 = a.sha256 AND at.value = 'present'
                JOIN tags t ON t.id = at.tag_id
                WHERE a.state = 'archived'
                  AND {_NOT_REPLACED}
                  AND t.active = 1 AND t.kind = 'character'
                  AND t.namespace = '' AND t.name_key = 'outoftag'
                  AND at.source <> '{MODEL_OUTPUT_SOURCE}'
                  AND NOT EXISTS (
                      SELECT 1 FROM asset_tags c_at
                      JOIN tags c_t ON c_t.id = c_at.tag_id
                      WHERE c_at.sha256 = a.sha256
                        AND c_at.value = 'present'
                        AND c_t.active = 1
                        AND c_t.kind = 'character'
                        AND NOT (c_t.namespace = '' AND c_t.name_key = 'outoftag')
                        AND c_at.source <> '{MODEL_OUTPUT_SOURCE}'
                  )
                ORDER BY a.sha256"""
        ).fetchall()
        orig_paths = maintenance.original_paths(connection, (row["sha256"] for row in rows))

    converted = already_compact = cleaned_objects = skipped = saved_bytes = 0
    errors: list[str] = []

    for row in rows:
        old_sha = row["sha256"]
        old_managed = library.object_path(old_sha)
        old_backing = orig_paths.get(old_sha)
        source_path = old_backing if old_backing is not None else old_managed
        if not source_path.is_file():
            skipped += 1
            errors.append(f"{old_sha[:12]} · 找不到物理文件，已跳过")
            continue
        try:
            with stage_compact_webp(
                source_path,
                out_dir,
                expected_sha256=old_sha,
                max_side=max_side,
                quality=quality,
                allow_no_suffix=old_backing is None,
            ) as compact:
                in_out_dir = old_backing is not None and resolved_within(old_backing, out_dir)
                if compact.reused_original_bytes and compact.compact_sha256 == old_sha and in_out_dir:
                    if old_managed.is_file() and old_managed.resolve() != old_backing.resolve():
                        saved_bytes += old_managed.stat().st_size
                        old_managed.unlink(missing_ok=True)
                        cleaned_objects += 1
                    already_compact += 1
                    continue

                stem = old_backing.stem if old_backing is not None else old_sha[:12]
                reused_same_path = False
                with connect(library.db_path) as connection:
                    connection.execute("BEGIN IMMEDIATE")
                    destination = publish_compact_webp(
                        compact.staged_path, stem, out_dir, compact.compact_sha256
                    )
                    reused_same_path = (
                        old_backing is not None and old_backing.resolve() == destination.resolve()
                    )
                    commit_compact_out_of_tag(
                        connection,
                        library.root,
                        compact=compact,
                        destination=destination,
                        out_of_tag_root=resolved_root,
                        supersede_sha=old_sha,
                        batch_source="outoftag_compact",
                    )
                _verified_file(destination, compact.compact_sha256)
                old_disk_total = 0
                if old_backing is not None and old_backing.is_file() and not reused_same_path:
                    old_disk_total += old_backing.stat().st_size
                    old_backing.unlink(missing_ok=True)
                if old_managed.is_file() and old_managed.resolve() != destination.resolve():
                    old_disk_total += old_managed.stat().st_size
                    old_managed.unlink(missing_ok=True)
                    cleaned_objects += 1
                new_disk_cost = 0 if reused_same_path else compact.compact_size
                net_saved = old_disk_total - new_disk_cost
                if net_saved > 0:
                    saved_bytes += net_saved
                converted += 1
        except (OSError, ValueError, sqlite3.Error) as error:
            skipped += 1
            errors.append(f"{old_sha[:12]} · {error}")

    return OutOfTagCompactResult(
        converted=converted,
        already_compact=already_compact,
        cleaned_objects=cleaned_objects,
        skipped=skipped,
        saved_bytes=saved_bytes,
        errors=tuple(errors),
    )
