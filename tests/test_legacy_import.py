"""Exercise legacy migration and the normal command-line entry point."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

from astratag.core.image_files import sha256_file
from astratag.library import Library
from astratag.library.legacy_import import (
    LegacyTag,
    apply_migration,
    load_legacy_splits,
    preview_migration,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _image(path: Path, color: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (20, 20), color=color).save(path)
    return path


def test_migration_preserves_sources_and_confirmed_edits(tmp_path: Path) -> None:
    old = tmp_path / "old"
    first = _image(old / "datasets" / "demo" / "first" / "a.png", "navy")
    second = old / "datasets" / "demo" / "pair" / "b.png"
    second.parent.mkdir(parents=True)
    shutil.copyfile(first, second)
    unresolved = old / "output" / "OUTOFTAG" / "OUTOFTAG" / "copy.png"
    unresolved.parent.mkdir(parents=True)
    shutil.copyfile(first, unresolved)
    moved = _image(old / "legacy.png", "lime")
    original_hash = sha256_file(moved)
    cached = _image(
        old / "cache" / "demo" / "images" / "cache_only" / f"{original_hash}.webp", "lime"
    )
    index = cached.parents[2] / "cache_index.jsonl"
    index.write_text(
        json.dumps(
            {
                "sha256": original_hash,
                "tag": "cache_only",
                "cache_rel_path": cached.relative_to(old).as_posix(),
                "source_rel_path": "cache_only/legacy.png",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    preview = preview_migration(old, datasets=["demo"], include_output=True)
    assert not preview.problems
    assert len(preview.files) == 4
    assert preview.payload()["summary"] == {
        "source_files": 4,
        "unique_files": 2,
        "duplicate_sources": 2,
        "cross_folder_files": 1,
        "maximum_new_object_bytes": first.stat().st_size + cached.stat().st_size,
        "cache_files_with_original": 0,
        "by_source": {"legacy_dataset": 2, "legacy_cache": 1, "legacy_output": 1},
        "folder_sources": {"demo": {"first": 1, "pair": 1, "cache_only": 1}},
        "problems": 0,
    }

    library = Library(tmp_path / "library")
    mapping = {("demo", "first"): (LegacyTag("character", "demo", "First"),)}
    report = apply_migration(library, old, preview.files, confirmed_map=mapping)
    assert not report["failures"]
    assert report["created_assets"] == 2
    first_hash = sha256_file(first)
    tag = library.list_tags()[0]
    assert library.get_annotations(first_hash) == {tag.id: "present"}
    assert library.get_asset(first_hash).state == "review"
    assert len(library.get_sources(first_hash)) == 3
    assert library.find_original_matches(original_hash)[0].sha256 == sha256_file(cached)

    library.apply_batch([first_hash], absent=[tag.id], state="archived", rating="nsfw")
    report = apply_migration(library, old, preview.files, confirmed_map=mapping)
    assert not report["failures"]
    assert report["created_assets"] == 0
    assert library.get_annotations(first_hash) == {tag.id: "absent"}
    assert library.get_asset(first_hash).state == "archived"
    assert library.get_asset(first_hash).rating == "nsfw"
    assert first.is_file() and second.is_file() and unresolved.is_file()


def test_entrypoint_refuses_source_changed_after_preview(tmp_path: Path) -> None:
    project = tmp_path / "project"
    image = _image(project / "datasets" / "demo" / "a" / "image.png", "navy")
    library = tmp_path / "library"
    preview = tmp_path / "preview.json"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "astratag" / "cli" / "library.py"),
        "--library",
        str(library),
    ]
    before = subprocess.run(
        [*command, "migrate-preview", "--project", str(project), "--output", str(preview)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert json.loads(before.stdout)["unique_files"] == 1
    assert not library.exists()
    _image(image, "yellow")
    after = subprocess.run(
        [*command, "migrate-apply", "--project", str(project), "--preview", str(preview)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert after.returncode == 2, after.stderr
    assert json.loads(after.stdout)["failures"]
    assert Library(library).list_assets() == []
    assert image.is_file()


def test_historical_group_exposures_keep_all_roles(tmp_path: Path) -> None:
    digest = "a" * 64
    for task, split in (("first", "train"), ("second", "test")):
        manifest = tmp_path / "logs" / task / "split_manifest.jsonl"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({"sha256": digest, "split": split}) + "\n", encoding="utf-8")
    history, manifests = load_legacy_splits(tmp_path)
    assert history == {digest: {"train", "test"}}
    assert len(manifests) == 2


def test_preview_skips_the_managed_library_inside_datasets(tmp_path: Path) -> None:
    original = _image(tmp_path / "datasets" / "demo" / "a" / "real.png", "navy")
    catalog = tmp_path / "datasets" / "library"
    managed = _image(catalog / "objects" / "managed.png", "yellow")
    (catalog / "library.sqlite3").touch()

    preview = preview_migration(tmp_path)
    assert [row.sha256 for row in preview.files] == [sha256_file(original)]
    assert managed.is_file()


def test_export_publishes_only_verified_files(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    source = _image(tmp_path / "source.png", "yellow")
    asset = library.import_file(source).asset
    destination = tmp_path / "first_export"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "astratag" / "cli" / "library.py"),
        "--library",
        str(library.root),
        "export",
    ]
    result = subprocess.run(
        [*command, str(destination)], capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert result.returncode == 0, result.stderr
    manifest = json.loads((destination / "labels.json").read_text(encoding="utf-8"))
    assert sha256_file(destination / manifest["files"][0]["path"]) == asset.sha256

    library.object_path(asset.sha256).write_bytes(b"invalid file")
    failed = tmp_path / "corrupt_export"
    result = subprocess.run(
        [*command, str(failed)], capture_output=True, text=True, encoding="utf-8", check=False
    )
    assert result.returncode == 2
    assert "managed file digest mismatch" in result.stderr
    assert not failed.exists()
    assert source.is_file()
