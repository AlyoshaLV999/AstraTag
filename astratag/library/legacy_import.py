"""Preview and replay migration from folder and durable cache datasets."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from ..core.image_files import is_allowed_image, sha256_file
from ..core.paths import is_managed_library

if TYPE_CHECKING:
    from .catalog import Library

ORIGINAL_LABEL_MAP = Path("configs/legacy_label_maps/originals.json")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SPLITS = frozenset({"train", "val", "calibration", "test"})
_FOLDER_SOURCES = frozenset({"legacy_dataset", "legacy_cache"})


@dataclass(frozen=True)
class LegacyFile:
    """A byte-verified source and the original meaning of its directory."""

    path: str
    kind: str
    sha256: str
    size_bytes: int
    dataset: str = ""
    folder: str = ""
    original_sha256: str | None = None


@dataclass(frozen=True)
class MigrationPreview:
    """A read-only inventory to be reviewed before copying any files."""

    files: tuple[LegacyFile, ...]
    problems: tuple[str, ...]
    cache_files_with_original: int

    def payload(self) -> dict[str, object]:
        """Return the versioned migration inventory with dynamic statistics."""
        unique = {file.sha256: file.size_bytes for file in self.files}
        folders: dict[str, Counter[str]] = defaultdict(Counter)
        memberships: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for file in self.files:
            if file.kind in _FOLDER_SOURCES:
                folders[file.dataset][file.folder] += 1
                memberships[file.sha256].add((file.dataset, file.folder))
        return {
            "format_version": 1,
            "summary": {
                "source_files": len(self.files),
                "unique_files": len(unique),
                "duplicate_sources": len(self.files) - len(unique),
                "cross_folder_files": sum(len(items) > 1 for items in memberships.values()),
                "maximum_new_object_bytes": sum(unique.values()),
                "cache_files_with_original": self.cache_files_with_original,
                "by_source": dict(Counter(file.kind for file in self.files)),
                "folder_sources": {dataset: dict(counts) for dataset, counts in folders.items()},
                "problems": len(self.problems),
            },
            "files": [asdict(file) for file in self.files],
            "problems": list(self.problems),
        }


@dataclass(frozen=True)
class LegacyTag:
    """A target tag chosen by a human for a legacy folder."""

    kind: str
    namespace: str
    name: str


def _single_component(value: str) -> bool:
    return bool(value) and value not in {".", ".."} and not any(c in value for c in "/\\:\0")


def _safe_path(root: Path, value: str) -> Path:
    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or not relative.parts
        or not all(map(_single_component, relative.parts))
    ):
        raise ValueError("expected a safe project-relative path")
    path = root.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError("path resolves outside the legacy project")
    return path


def _json_lines(path: Path) -> Iterator[tuple[int, object]]:
    with path.open(encoding="utf-8-sig") as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield number, json.loads(line)
                except json.JSONDecodeError:
                    yield number, None


def _source_file(
    root: Path,
    relative: str,
    kind: str,
    *,
    dataset: str = "",
    folder: str = "",
    original_sha256: str | None = None,
) -> LegacyFile:
    path = _safe_path(root, relative)
    if not is_allowed_image(path):
        raise ValueError("missing file or unsupported image extension")
    size = path.stat().st_size
    return LegacyFile(relative, kind, sha256_file(path), size, dataset, folder, original_sha256)


def _cache_rows(project_root: Path, dataset: str) -> Iterator[tuple[str, int, object]]:
    """Read a durable cache index or fall back to older task manifests."""
    index = project_root / "cache" / dataset / "cache_index.jsonl"
    if index.is_file():
        trusted = _safe_path(project_root, index.relative_to(project_root).as_posix())
        for line, row in _json_lines(trusted):
            yield index.relative_to(project_root).as_posix(), line, row
        return
    for manifest in sorted(project_root.glob("logs/*/split_manifest.jsonl")):
        trusted = _safe_path(project_root, manifest.relative_to(project_root).as_posix())
        for line, row in _json_lines(trusted):
            if (
                isinstance(row, dict)
                and isinstance(row.get("cache_rel_path"), str)
                and row["cache_rel_path"].startswith(f"cache/{dataset}/")
            ):
                yield manifest.relative_to(project_root).as_posix(), line, row


def preview_migration(
    project_root: Path,
    *,
    datasets: Iterable[str] = (),
    include_cache: bool = True,
    include_input: bool = False,
    include_output: bool = False,
) -> MigrationPreview:
    """Read the selected legacy files and build a SHA-256 verified inventory."""
    root = project_root.resolve(strict=True)
    source_datasets = {
        folder.name
        for folder in (root / "datasets").glob("*")
        if folder.is_dir() and not is_managed_library(folder)
    }
    cache_datasets = (
        {folder.name for folder in (root / "cache").glob("*") if folder.is_dir()}
        if include_cache
        else set()
    )
    selection = set(datasets) or source_datasets | cache_datasets
    if any(not _single_component(dataset) for dataset in selection):
        raise ValueError("dataset names must be single directory names")
    files: list[LegacyFile] = []
    problems: list[str] = []
    for dataset in sorted(selection):
        if dataset not in source_datasets | cache_datasets:
            problems.append(f"unknown dataset: {dataset}")
            continue
        for folder in sorted((root / "datasets" / dataset).glob("*")):
            if not folder.is_dir():
                continue
            for image in sorted(path for path in folder.iterdir() if is_allowed_image(path)):
                relative = image.relative_to(root).as_posix()
                try:
                    files.append(
                        _source_file(
                            root, relative, "legacy_dataset", dataset=dataset, folder=folder.name
                        )
                    )
                except (OSError, ValueError) as error:
                    problems.append(f"{relative}: {error}")

    originals = {(file.dataset, file.folder, file.sha256) for file in files}
    retained_originals = 0
    if include_cache:
        for dataset in sorted(selection & cache_datasets):
            seen: set[tuple[str, str, str]] = set()
            try:
                rows = _cache_rows(root, dataset)
                for index, line, row in rows:
                    try:
                        if not isinstance(row, dict):
                            raise TypeError("invalid cache record")
                        path, sha, folder = row["cache_rel_path"], row["sha256"], row["tag"]
                        prefix = ("cache", dataset, "images", folder)
                        if (
                            not all(isinstance(value, str) for value in (path, sha, folder))
                            or not _SHA256.fullmatch(sha)
                            or PurePosixPath(path).parts != (*prefix, f"{sha}.webp")
                        ):
                            raise ValueError(
                                "cache record does not match its dataset, tag and source hash"
                            )
                        key = (path, sha, folder)
                        if key in seen:
                            continue
                        seen.add(key)
                        if (dataset, folder, sha) in originals:
                            retained_originals += 1
                            continue
                        files.append(
                            _source_file(
                                root,
                                path,
                                "legacy_cache",
                                dataset=dataset,
                                folder=folder,
                                original_sha256=sha,
                            )
                        )
                    except (KeyError, OSError, TypeError, ValueError) as error:
                        problems.append(f"{index}:{line}: {error}")
            except (OSError, ValueError) as error:
                problems.append(f"cache/{dataset}: {error}")

    for name, include in (("input", include_input), ("output", include_output)):
        if not include:
            continue
        for image in sorted(path for path in (root / name).rglob("*") if is_allowed_image(path)):
            relative = image.relative_to(root)
            dataset, folder = ("", "")
            if name == "output" and len(relative.parts) >= 4:
                dataset, folder = relative.parts[1:3]
            try:
                files.append(
                    _source_file(
                        root, relative.as_posix(), f"legacy_{name}", dataset=dataset, folder=folder
                    )
                )
            except (OSError, ValueError) as error:
                problems.append(f"{relative}: {error}")
    return MigrationPreview(tuple(files), tuple(problems), retained_originals)


def _parse_file(row: object) -> LegacyFile:
    if not isinstance(row, dict):
        raise TypeError("invalid migration file")
    try:
        file = LegacyFile(**row)
    except TypeError as error:
        raise ValueError("invalid migration fields") from error
    if (
        not all(
            isinstance(s, str)
            for s in (file.path, file.kind, file.sha256, file.dataset, file.folder)
        )
        or not _SHA256.fullmatch(file.sha256)
        or type(file.size_bytes) is not int
        or file.size_bytes < 0
        or (
            file.original_sha256 is not None
            and (
                not isinstance(file.original_sha256, str)
                or not _SHA256.fullmatch(file.original_sha256)
            )
        )
    ):
        raise ValueError("invalid migration path, digest, or size")
    parts = PurePosixPath(file.path).parts
    if file.kind in _FOLDER_SOURCES and not (
        _single_component(file.dataset) and _single_component(file.folder)
    ):
        raise ValueError("invalid dataset or tag folder name")
    match file.kind:
        case "legacy_dataset":
            valid = len(parts) == 4 and parts[:3] == ("datasets", file.dataset, file.folder)
        case "legacy_cache":
            valid = file.original_sha256 is not None and parts == (
                "cache",
                file.dataset,
                "images",
                file.folder,
                f"{file.original_sha256}.webp",
            )
        case "legacy_input" | "legacy_output":
            valid = len(parts) > 1 and parts[0] == file.kind.removeprefix("legacy_")
        case _:
            valid = False
    if not valid or (file.kind != "legacy_cache" and file.original_sha256 is not None):
        raise ValueError(f"source does not match its declared legacy path: {file.path}")
    return file


def read_migration_files(preview_path: Path) -> tuple[LegacyFile, ...]:
    """Validate the versioned file list from a saved migration preview."""
    report = json.loads(preview_path.read_text(encoding="utf-8-sig"))
    if not isinstance(report, dict) or report.get("format_version") != 1:
        raise ValueError("unsupported migration preview format")
    if not isinstance(report.get("files"), list):
        raise TypeError("migration preview has no file list")
    return tuple(_parse_file(row) for row in report["files"])


def read_confirmed_map(path: Path) -> dict[tuple[str, str], tuple[LegacyTag, ...]]:
    """Read explicitly confirmed positive mappings for selected old folders."""
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, list):
        raise TypeError("confirmed mapping must be a JSON array")
    mapping: dict[tuple[str, str], tuple[LegacyTag, ...]] = {}
    for row in payload:
        if not isinstance(row, dict) or set(row) != {"dataset", "folder", "tags"}:
            raise ValueError("expected dataset, folder, and tags for each confirmed mapping")
        dataset, folder, tags = row["dataset"], row["folder"], row["tags"]
        if (
            not isinstance(dataset, str)
            or not _single_component(dataset)
            or not isinstance(folder, str)
            or not _single_component(folder)
            or not isinstance(tags, list)
            or not tags
            or (dataset, folder) in mapping
        ):
            raise ValueError("invalid or repeated dataset-folder mapping")
        specs = []
        for tag in tags:
            if (
                not isinstance(tag, dict)
                or set(tag) != {"kind", "namespace", "name"}
                or not all(isinstance(value, str) for value in tag.values())
                or tag["kind"] not in {"character", "work", "collection"}
                or not tag["name"].strip()
            ):
                raise ValueError("each tag needs a valid kind, namespace, and name")
            specs.append(LegacyTag(**tag))
        mapping[dataset, folder] = tuple(specs)
    return mapping


def apply_migration(
    library: Library,
    project_root: Path,
    files: Iterable[LegacyFile],
    *,
    confirmed_map: dict[tuple[str, str], tuple[LegacyTag, ...]] | None = None,
) -> dict[str, object]:
    """Copy a reviewed inventory while preserving human edits and recording failures."""
    root = project_root.resolve(strict=True)
    sources = tuple(files)
    mapping = confirmed_map or {}
    selected_folders = {
        (file.dataset, file.folder) for file in sources if file.kind in _FOLDER_SOURCES
    }
    if unused := mapping.keys() - selected_folders:
        raise ValueError(f"confirmed mapping has folders absent from the preview: {sorted(unused)}")
    tag_ids = {
        folder: tuple(
            library.get_or_create_tag(tag.kind, tag.namespace, tag.name).id for tag in tags
        )
        for folder, tags in mapping.items()
    }
    failures = []
    accepted = created = imported = 0
    for file in sources:
        try:
            path = _safe_path(root, file.path)
            result = library.import_file(
                path,
                source_kind=file.kind,
                original_sha256=file.original_sha256,
                expected_sha256=file.sha256,
                initial_state="review",
                provenance=json.dumps(
                    {"dataset": file.dataset, "folder": file.folder}, ensure_ascii=False
                ),
            )
            imported += 1
            created += result.created
            ids = tag_ids.get((file.dataset, file.folder)) if file.kind in _FOLDER_SOURCES else None
            if (
                ids
                and library.apply_batch(
                    (result.asset.sha256,),
                    present=ids,
                    only_unknown=True,
                    source="legacy_confirmed",
                )
                is not None
            ):
                accepted += 1
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
            failures.append({"path": file.path, "error": str(error)})
    return {
        "source_files": len(sources),
        "imported": imported,
        "created_assets": created,
        "positive_annotation_batches": accepted,
        "failures": failures,
    }


def load_legacy_splits(project_root: Path) -> tuple[dict[str, set[str]], tuple[Path, ...]]:
    """Collect all historical assignments for each original digest, retaining conflicts."""
    root = project_root.resolve(strict=True)
    manifests = tuple(sorted(root.glob("logs/*/split_manifest.jsonl")))
    assignments: dict[str, set[str]] = defaultdict(set)
    for path in manifests:
        trusted = _safe_path(root, path.relative_to(root).as_posix())
        for line, row in _json_lines(trusted):
            sha = row.get("sha256") if isinstance(row, dict) else None
            split = row.get("split") if isinstance(row, dict) else None
            if (
                not isinstance(sha, str)
                or not _SHA256.fullmatch(sha)
                or (not isinstance(split, str) or split not in _SPLITS)
            ):
                raise ValueError(f"invalid historical split: {path}:{line}")
            assignments[sha].add(split)
    return dict(assignments), manifests
