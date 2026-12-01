#!/usr/bin/env python3
"""Import, verify, back up and export the local AstraTag image library."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from astratag.core.image_files import ALLOWED_SUFFIXES, is_allowed_image
from astratag.core.paths import library_root
from astratag.library.legacy_import import (
    apply_migration,
    preview_migration,
    read_confirmed_map,
    read_migration_files,
)

if TYPE_CHECKING:
    from astratag.library import Library


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, help="Override the desktop library location")
    commands = parser.add_subparsers(dest="command", required=True)

    preview = commands.add_parser("migrate-preview", help="Inventory originals and legacy caches")
    preview.add_argument("--project", type=Path, default=PROJECT_ROOT)
    preview.add_argument("--dataset", action="append", default=[], help="Repeat to select a subset")
    preview.add_argument("--no-cache", action="store_true")
    preview.add_argument("--include-input", action="store_true")
    preview.add_argument("--include-output", action="store_true")
    preview.add_argument("--output", type=Path, required=True)

    apply = commands.add_parser("migrate-apply", help="Copy a saved preview into the library")
    apply.add_argument("--project", type=Path, default=PROJECT_ROOT)
    apply.add_argument("--preview", type=Path, required=True)
    apply.add_argument("--confirmed-map", type=Path)
    apply.add_argument("--report", type=Path)

    add = commands.add_parser("import", help="Copy specific images or directories")
    add.add_argument("paths", type=Path, nargs="+")
    add.add_argument("--recursive", action="store_true")

    check = commands.add_parser("check", help="Verify the catalog and managed objects")
    check.add_argument("--skip-hashes", action="store_true")

    backup = commands.add_parser("backup", help="Copy the catalog snapshot and referenced objects")
    backup.add_argument("destination", type=Path)

    export = commands.add_parser("export", help="Copy a tag query and write its label manifest")
    export.add_argument("destination", type=Path)
    export.add_argument("--tag-id", type=int, action="append", default=[])
    export.add_argument("--any-tag", action="store_true")
    export.add_argument("--state", choices=("unlabeled", "review", "archived", "excluded"))
    return parser


def _format_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _write_report(path: Path, value: object) -> None:
    data = _format_json(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(data)


def _import_paths(library: Library, paths: Sequence[Path], recursive: bool) -> dict[str, object]:
    candidates = set()
    for path in paths:
        if path.is_dir():
            iterator = path.rglob("*") if recursive else path.iterdir()
            candidates.update(candidate for candidate in iterator if is_allowed_image(candidate))
        else:
            candidates.add(path)
    failures = []
    created = 0
    for path in sorted(candidates):
        try:
            created += library.import_file(path).created
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
            failures.append({"path": str(path), "error": str(error)})
    return {"files": len(candidates), "created_assets": created, "failures": failures}


def _export(library: Library, args: argparse.Namespace) -> None:
    from astratag.library.objects import publish_directory, stage_file

    destination = args.destination.resolve()
    if destination.is_relative_to(library.root):
        raise ValueError("export destination must be outside the image library")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    assets = library.list_assets(state=args.state, tag_ids=args.tag_id, match_all=not args.any_tag)
    tags = {tag.id: asdict(tag) for tag in library.list_tags(active_only=False)}
    files = []
    with tempfile.TemporaryDirectory(prefix=".export-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "export"
        staged.mkdir()
        for asset in assets:
            source = library.asset_path(asset.sha256)
            suffix = next(
                (
                    Path(item.path).suffix.lower()
                    for item in library.get_sources(asset.sha256)
                    if Path(item.path).suffix.lower() in ALLOWED_SUFFIXES
                ),
                "",
            )
            name = asset.sha256 + suffix
            with stage_file(source, staged) as (copy, digest, _):
                if digest != asset.sha256:
                    raise ValueError(f"managed file digest mismatch: {asset.sha256}")
                copy.replace(staged / name)
            files.append(
                {
                    "path": name,
                    "sha256": asset.sha256,
                    "state": asset.state,
                    "rating": asset.rating,
                    "annotations": library.get_annotations(asset.sha256),
                }
            )
        _write_report(staged / "labels.json", {"format_version": 1, "tags": tags, "files": files})
        publish_directory(staged, destination)
    print(_format_json({"exported": len(files), "destination": str(destination)}), end="")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested library operation without loading the ML dependencies."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "migrate-preview":
            preview = preview_migration(
                args.project,
                datasets=args.dataset,
                include_cache=not args.no_cache,
                include_input=args.include_input,
                include_output=args.include_output,
            ).payload()
            _write_report(args.output, preview)
            print(_format_json(preview["summary"]), end="")
            return 0

        from astratag.library import Library

        root = library_root(args.library, project_root=PROJECT_ROOT)
        if (
            args.command in {"check", "backup", "export"}
            and not (root / "library.sqlite3").is_file()
        ):
            raise FileNotFoundError(f"library does not exist: {root}")
        if args.command == "migrate-apply":
            files = read_migration_files(args.preview)
            mapping = read_confirmed_map(args.confirmed_map) if args.confirmed_map else None
            if args.report and args.report.exists():
                raise FileExistsError(args.report)
            report = apply_migration(Library(root), args.project, files, confirmed_map=mapping)
            if args.report:
                _write_report(args.report, report)
            print(_format_json(report), end="")
            return 2 if report["failures"] else 0

        library = Library(root)
        if args.command == "import":
            report = _import_paths(library, args.paths, args.recursive)
            print(_format_json(report), end="")
            return 2 if report["failures"] else 0
        if args.command == "check":
            report = library.integrity_check(verify_hashes=not args.skip_hashes)
            print(_format_json({**asdict(report), "ok": report.ok}), end="")
            return 0 if report.ok else 2
        if args.command == "backup":
            print(library.backup(args.destination))
        if args.command == "export":
            _export(library, args)
    except (OSError, TypeError, ValueError, RuntimeError, sqlite3.Error) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
