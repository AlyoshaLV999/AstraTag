"""File selection and non-destructive import jobs for the manual library."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from threading import Event

from ...library import SUPPORTED_IMAGE_SUFFIXES, Library, import_file_to_out_of_tag


@dataclass(frozen=True, slots=True)
class ImportSummary:
    """Count distinct results and keep actionable messages from failed paths."""

    new_assets: int
    existing_assets: int
    errors: tuple[str, ...]
    cancelled: bool
    tagged_assets: int = 0
    moved_sources: int = 0
    saved_bytes: int = 0
    out_of_tag_mode: bool = False


def image_filter() -> str:
    """Build the file chooser filter from the same suffixes as the library."""
    patterns = " ".join(f"*{suffix}" for suffix in sorted(SUPPORTED_IMAGE_SUFFIXES))
    return f"图片 ({patterns})"


def _image_paths(directory: Path, errors: list[str], cancelled: Event) -> Iterator[Path]:
    def record_error(error: OSError) -> None:
        errors.append(str(error))

    for root, folders, files in os.walk(directory, onerror=record_error):
        if cancelled.is_set():
            return
        folder_root = Path(root)
        folders[:] = [
            folder
            for folder in folders
            if not (folder_root / folder).is_symlink() and not (folder_root / folder).is_junction()
        ]
        for name in files:
            candidate = folder_root / name
            if (
                not candidate.is_symlink()
                and candidate.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
            ):
                yield candidate


def import_images(
    library: Library,
    files: tuple[Path, ...],
    directory: Path | None,
    cancelled: Event,
    progress: Callable[[int], None],
    *,
    tag_ids: tuple[int, ...] = (),
    out_of_tag_root: Path | None = None,
) -> ImportSummary:
    """Copy selected sources via the library, or move/compact external sources into OUTOFTAG."""
    errors: list[str] = []

    sources = files if directory is None else (*files, directory)

    def selected_paths() -> Iterator[Path]:
        seen: set[Path] = set()
        for source in sources:
            if cancelled.is_set():
                return
            paths = _image_paths(source, errors, cancelled) if source.is_dir() else (source,)
            if len(sources) == 1:
                yield from paths
                return
            for path in paths:
                if path not in seen:
                    seen.add(path)
                    yield path

    new_assets = existing_assets = tagged_assets = moved_sources = saved_bytes = 0
    out_of_tag_mode = out_of_tag_root is not None
    for index, path in enumerate(selected_paths(), start=1):
        if cancelled.is_set():
            break
        try:
            if out_of_tag_root is not None:
                outcome = import_file_to_out_of_tag(
                    library, path, out_of_tag_root=out_of_tag_root
                )
                new_assets += int(outcome.created)
                existing_assets += int(not outcome.created)
                tagged_assets += 1
                moved_sources += int(outcome.moved_source)
                saved_bytes += outcome.saved_bytes
            else:
                result = library.import_file(path)
                new_assets += int(result.created)
                existing_assets += int(not result.created)
                if tag_ids:
                    batch = library.apply_batch(
                        (result.asset.sha256,), present=tag_ids, replace_present=not result.created
                    )
                    tagged_assets += int(batch is not None)
        except (OSError, ValueError, sqlite3.Error) as error:
            errors.append(f"{path} · {error}")
        if index % 10 == 0:
            progress(index)
    return ImportSummary(
        new_assets,
        existing_assets,
        tuple(errors),
        cancelled.is_set(),
        tagged_assets,
        moved_sources=moved_sources,
        saved_bytes=saved_bytes,
        out_of_tag_mode=out_of_tag_mode,
    )
