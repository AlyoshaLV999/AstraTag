"""Input/pool image shuffling, cross-device safe moves, and safe directory traversal."""

from __future__ import annotations

import errno
import hashlib
import logging
import os
import random
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from ..core.image_files import is_allowed_image
from ..library.objects import is_redirect, resolved_within

DEFAULT_SHUFFLE_COUNT = 1500
_SHUFFLE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})
LOG = logging.getLogger(__name__)


def _file_sha256(path: Path) -> tuple[Path, str]:
    with path.open("rb") as handle:
        return path, hashlib.file_digest(handle, "sha256").hexdigest()


def _norm_path_key(path: Path) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _rename_with_retry(src: Path, dst: Path) -> None:
    for delay in (0.0, 0.025, 0.1, 0.25):
        if delay:
            time.sleep(delay)
        try:
            os.rename(src, dst)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or delay == 0.25:
                raise


def _unlink_with_retry(path: Path) -> None:
    for delay in (0.0, 0.025, 0.1, 0.25):
        if delay:
            time.sleep(delay)
        try:
            path.unlink()
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or delay == 0.25:
                raise


def _safe_move_no_overwrite(src: Path, dst: Path) -> None:
    """Move src to dst without ever overwriting an existing destination or leaving partial files."""
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"目标位置已存在文件，拒绝覆盖：{dst}")
    try:
        if os.name == "nt":
            _rename_with_retry(src, dst)
            return
        os.link(src, dst)
        src.unlink()
        return
    except FileExistsError:
        raise
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP) and getattr(
            error, "winerror", None
        ) != 17:
            raise

    expected_size = src.stat().st_size
    staged: Path | None = None
    try:
        with (
            src.open("rb") as reader,
            tempfile.NamedTemporaryFile(
                dir=dst.parent, prefix=".shuffle_copy_", suffix=".part", delete=False
            ) as handle,
        ):
            staged = Path(handle.name)
            shutil.copyfileobj(reader, handle, length=1024 * 1024)
            handle.flush()
            os.fsync(handle.fileno())
        shutil.copystat(src, staged)
        if staged.stat().st_size != expected_size:
            raise OSError(f"跨盘复制后文件大小不一致：{src} -> {dst}")
        if os.name == "nt":
            _rename_with_retry(staged, dst)
        else:
            try:
                os.link(staged, dst)
                staged.unlink()
            except OSError as link_error:
                if link_error.errno not in (errno.EPERM, errno.EOPNOTSUPP):
                    raise
                if dst.exists() or dst.is_symlink():
                    raise FileExistsError(f"目标位置已存在文件，拒绝覆盖：{dst}") from link_error
                os.rename(staged, dst)
        staged = None
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    _unlink_with_retry(src)


def _restore_shuffle_temps(renamed_pass1: list[tuple[Path, Path]]) -> None:
    """Restore any still-present Pass-1 temp files without leaving hidden .shuffle_tmp_* files."""
    for tmp, orig in reversed(renamed_pass1):
        if not tmp.exists():
            continue
        target = orig
        if target.exists() or target.is_symlink():
            idx = 1
            while True:
                candidate = tmp.parent / f"{orig.stem}_recovered_{idx}{orig.suffix}"
                if not candidate.exists() and not candidate.is_symlink():
                    target = candidate
                    break
                idx += 1
        try:
            _rename_with_retry(tmp, target)
        except OSError:
            LOG.warning("回滚洗牌临时文件失败：%s -> %s", tmp, target)


def shuffle_input_pool(
    project: Path,
    pool_dirs: Path | str | Sequence[Path | str],
    *,
    count: int = DEFAULT_SHUFFLE_COUNT,
    seed: int | None = None,
    input_dir: Path | None = None,
) -> dict[str, int]:
    """Shuffle top-level jpg/png images across input/ and one or more pool directories."""
    from tqdm import tqdm

    if type(count) is not int or count < 1:
        raise ValueError("洗牌放入 Input 的数量必须是正整数")
    raw_pools = (
        [Path(pool_dirs)]
        if isinstance(pool_dirs, (Path, str))
        else [Path(pool) for pool in pool_dirs]
    )
    if not raw_pools:
        raise ValueError("至少需要配置一个待洗牌目录")

    input_dir = (project / "input") if input_dir is None else Path(input_dir).expanduser()
    if is_redirect(input_dir):
        raise ValueError("Input 目录与待洗牌目录不能是符号链接或目录联接")

    unique_pools: list[Path] = []
    seen_pools: set[str] = set()
    for pool_dir in raw_pools:
        if is_redirect(pool_dir):
            raise ValueError("Input 目录与待洗牌目录不能是符号链接或目录联接")
        if not pool_dir.is_dir():
            raise ValueError(f"待洗牌目录不存在或不可访问：{pool_dir}")
        if resolved_within(input_dir, pool_dir) or resolved_within(pool_dir, input_dir):
            raise ValueError(f"Input 目录与待洗牌目录不能相同或互相包含：{pool_dir}")
        canonical_pool = pool_dir.resolve()
        pool_key = _norm_path_key(canonical_pool)
        if pool_key not in seen_pools:
            seen_pools.add(pool_key)
            unique_pools.append(canonical_pool)

    input_dir.mkdir(parents=True, exist_ok=True)
    input_dir = input_dir.resolve()

    input_files = sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and not p.is_symlink() and p.suffix.casefold() in _SHUFFLE_EXTENSIONS
    )
    pool_files_by_dir = {
        pool_dir: sorted(
            p
            for p in pool_dir.iterdir()
            if p.is_file() and not p.is_symlink() and p.suffix.casefold() in _SHUFFLE_EXTENSIONS
        )
        for pool_dir in unique_pools
    }
    pool_file_count = sum(len(files) for files in pool_files_by_dir.values())
    all_files = [*input_files, *(path for files in pool_files_by_dir.values() for path in files)]
    report = {
        "total": 0,
        "input": 0,
        "pool": 0,
        "pool_dirs": len(unique_pools),
        "deduped": 0,
        "renamed": 0,
        "moved": 0,
    }
    if not all_files:
        pool_summary = "、".join(str(pool_dir) for pool_dir in unique_pools)
        LOG.info("[洗牌] Input 与 %s 中均未找到 jpg/png 图像", pool_summary)
        return report

    if len(unique_pools) == 1:
        LOG.info(
            "[洗牌] 扫描完成：Input %d 张 + %s %d 张（共 %d 张，不含子目录）",
            len(input_files),
            unique_pools[0],
            pool_file_count,
            len(all_files),
        )
    else:
        pool_breakdown = "，".join(
            f"{pool_dir} {len(files)} 张" for pool_dir, files in pool_files_by_dir.items()
        )
        LOG.info(
            "[洗牌] 扫描完成：Input %d 张 + %d 个洗牌池目录共 %d 张（%s，不含子目录）",
            len(input_files),
            len(unique_pools),
            pool_file_count,
            pool_breakdown,
        )

    # Group by lowercase filename; only hash candidates that share both filename and byte size.
    by_name: dict[str, list[Path]] = {}
    for path in all_files:
        by_name.setdefault(path.name.casefold(), []).append(path)

    need_hash: list[Path] = []
    for group in by_name.values():
        if len(group) < 2:
            continue
        by_size: dict[int, list[Path]] = {}
        for path in group:
            by_size.setdefault(path.stat().st_size, []).append(path)
        for size_group in by_size.values():
            if len(size_group) > 1:
                need_hash.extend(size_group)

    hashes: dict[Path, str] = {}
    if need_hash:
        workers = min(8, max(2, os.cpu_count() or 4))
        with (
            ThreadPoolExecutor(max_workers=workers) as pool,
            tqdm(
                pool.map(_file_sha256, need_hash),
                total=len(need_hash),
                desc="[洗牌] 同名文件指纹校验",
                unit="img",
                file=sys.stderr,
                dynamic_ncols=False,
                ncols=96,
                mininterval=0.5,
                leave=True,
                disable=len(need_hash) < 4,
            ) as progress,
        ):
            for path, sha in progress:
                hashes[path] = sha

    # Deduplicate files that share BOTH filename (case-insensitive) and SHA-256.
    seen_name_sha: set[tuple[str, str]] = set()
    unique_items: list[Path] = []
    for path in all_files:
        sha = hashes.get(path)
        if sha is not None:
            key = (path.name.casefold(), sha)
            if key in seen_name_sha:
                path.unlink()
                report["deduped"] += 1
                continue
            seen_name_sha.add(key)
        unique_items.append(path)

    rng = random.Random(seed)
    rng.shuffle(unique_items)

    target_input = min(count, len(unique_items))
    selected_for_input = unique_items[:target_input]
    leftover = unique_items[target_input:]

    pool_keys = {_norm_path_key(pool_dir): pool_dir for pool_dir in unique_pools}
    deficits: dict[Path, int] = {pool_dir: 0 for pool_dir in unique_pools}
    for path in selected_for_input:
        parent_pool = pool_keys.get(_norm_path_key(path.parent))
        if parent_pool is not None:
            deficits[parent_pool] += 1
    return_slots: list[Path] = []
    for pool_dir in unique_pools:
        return_slots.extend([pool_dir] * deficits[pool_dir])
    rng.shuffle(return_slots)

    staying_assignments: list[tuple[Path, Path]] = []
    relocating_assignments: list[tuple[Path, Path]] = []
    slot_index = 0
    overflow_index = 0

    for path in selected_for_input:
        pair = (path, input_dir)
        if _norm_path_key(path.parent) == _norm_path_key(input_dir):
            staying_assignments.append(pair)
        else:
            relocating_assignments.append(pair)

    for path in leftover:
        parent_pool = pool_keys.get(_norm_path_key(path.parent))
        if parent_pool is not None:
            staying_assignments.append((path, parent_pool))
            continue
        if slot_index < len(return_slots):
            dest_pool = return_slots[slot_index]
            slot_index += 1
        else:
            dest_pool = unique_pools[overflow_index % len(unique_pools)]
            overflow_index += 1
        relocating_assignments.append((path, dest_pool))

    assignments = [*staying_assignments, *relocating_assignments]

    # Reserve non-shuffled entries already in each target folder to avoid collisions.
    shuffled_set = set(unique_items)
    used_names: dict[Path, set[str]] = {
        folder: {
            entry.name.casefold()
            for entry in folder.iterdir()
            if entry not in shuffled_set
        }
        for folder in (input_dir, *unique_pools)
    }

    moves: list[tuple[Path, Path]] = []
    for src, dest_dir in assignments:
        names = used_names[dest_dir]
        candidate = src.name
        if candidate.casefold() in names:
            idx = 1
            while True:
                alt = f"{src.stem}_{idx}{src.suffix}"
                if alt.casefold() not in names:
                    candidate = alt
                    report["renamed"] += 1
                    break
                idx += 1
        names.add(candidate.casefold())
        dst = dest_dir / candidate
        if _norm_path_key(src) != _norm_path_key(dst):
            moves.append((src, dst))

    if moves:
        # Pass 1: Vacate any source path that is also a destination path (case-normalized on Windows).
        dst_keys = {_norm_path_key(dst) for _, dst in moves}
        staged_moves: list[tuple[Path, Path]] = []
        renamed_pass1: list[tuple[Path, Path]] = []
        try:
            for idx, (src, dst) in enumerate(moves):
                if _norm_path_key(src) in dst_keys:
                    tmp = src.parent / f".shuffle_tmp_{uuid4().hex[:8]}_{idx}{src.suffix}"
                    os.rename(src, tmp)
                    renamed_pass1.append((tmp, src))
                    staged_moves.append((tmp, dst))
                else:
                    staged_moves.append((src, dst))
        except BaseException:
            _restore_shuffle_temps(renamed_pass1)
            raise

        # Pass 2: Move all files to their final destinations without overwriting or leaving partial files.
        try:
            with tqdm(
                staged_moves,
                total=len(staged_moves),
                desc="[洗牌] 分配图片",
                unit="img",
                file=sys.stderr,
                dynamic_ncols=False,
                ncols=96,
                mininterval=0.5,
                leave=True,
            ) as progress:
                for src, dst in progress:
                    _safe_move_no_overwrite(src, dst)
                    report["moved"] += 1
        except BaseException:
            _restore_shuffle_temps(renamed_pass1)
            raise

    report["total"] = len(unique_items)
    report["input"] = target_input
    report["pool"] = len(unique_items) - target_input
    pool_label = (
        str(unique_pools[0]) if len(unique_pools) == 1 else f"{len(unique_pools)} 个洗牌池目录"
    )
    LOG.info(
        "[洗牌完成] 总有效 %d 张 | Input %d 张 · %s %d 张 | 去重删除 %d 张 · 重命名 %d 张 · 移动 %d 张",
        report["total"],
        report["input"],
        pool_label,
        report["pool"],
        report["deduped"],
        report["renamed"],
        report["moved"],
    )
    return report


def _iter_input_images(input_root: Path) -> list[Path]:
    """Return regular image files under input_root without following symlink or junction redirects."""
    if not input_root.is_dir() or is_redirect(input_root):
        return []
    found: list[Path] = []
    for base, folders, filenames in os.walk(input_root):
        parent = Path(base)
        folders[:] = sorted(
            name for name in folders if not is_redirect(parent / name)
        )
        for name in sorted(filenames):
            candidate = parent / name
            if not candidate.is_symlink() and is_allowed_image(candidate):
                found.append(candidate)
    return found
