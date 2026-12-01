"""Exercise original-based identity and cache isolation without touching user images."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch
from PIL import Image

from astratag.core.image_files import sha256_file
from astratag.library import Library
from astratag.library.models import PENDING_REVIEW_GROUP
from astratag.library.original_import import (
    register_original_dataset,
    sync_original_dataset,
)
from astratag.library.schema import connect
from astratag.ml.encoding import (
    image_transform,
    read_image,
    read_training_image,
)
from astratag.ml.workflow import generate_cache


def _image(path: Path, color: str, *, difference: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (60, 34), color)
    if difference:
        image.putpixel((14, 18), (255, 200, 100))
    image.save(path)
    return path


def test_index_originals_reuses_labels_and_cache_only_selected_group(tmp_path: Path) -> None:
    root = tmp_path / "external"
    original = _image(root / "zzz" / "A" / "original.png", "red")
    variant = _image(root / "zzz" / "A" / "variant.png", "red", difference=True)
    other = _image(root / "hsr" / "B" / "other.png", "blue")
    alias = root / "input1" / "file with new name.png"
    alias.parent.mkdir()
    shutil.copyfile(original, alias)
    manual = _image(root / "zzz" / "unmapped" / "review.png", "green")
    sha, changed, different, untagged = map(sha256_file, (original, variant, other, manual))

    library = Library(tmp_path / "catalog")
    a = library.get_or_create_tag("character", "zzz", "A")
    b = library.get_or_create_tag("character", "hsr", "B")
    legacy_cache = _image(tmp_path / "derived.webp", "yellow")
    legacy = library.import_file(
        legacy_cache,
        source_kind="legacy_cache",
        original_sha256=sha,
    ).asset.sha256
    library.apply_batch((legacy,), present=(a.id,), absent=(b.id,), rating="sfw")
    mapping = tmp_path / "folders.json"
    mapping.write_text(
        json.dumps(
            [
                {
                    "dataset": tag.namespace,
                    "folder": tag.name,
                    "tags": [{"kind": tag.kind, "namespace": tag.namespace, "name": tag.name}],
                }
                for tag in (a, b)
            ]
        ),
        encoding="utf-8",
    )

    report = register_original_dataset(library, root, mapping)
    assert report == {
        "files": 5,
        "originals": 4,
        "linked": 1,
        "arranged_labels": 2,
        "ambiguous": 0,
        "errors": 0,
    }
    assert {asset.sha256 for asset in library.list_assets()} == {sha, changed, different, untagged}
    assert library.get_annotations(sha) == {a.id: "present", b.id: "absent"}
    assert library.get_annotations(untagged) == {}
    assert library.get_asset(sha).rating == "sfw"
    assert {Path(source.path) for source in library.get_sources(sha)} == {original, alias}
    assert not library.object_path(sha).is_file()
    assert library.import_file(alias).asset.sha256 == sha
    assert not library.object_path(sha).is_file()
    assert library.integrity_check().ok
    assert library.training_datasets() == ["hsr", "zzz"]

    with pytest.raises(ValueError, match="dataset group"):
        generate_cache(library, tmp_path, "", resolution=32)
    with pytest.raises(ValueError, match="dataset group"):
        generate_cache(library, tmp_path, "input1", resolution=32)
    made = generate_cache(library, tmp_path, "zzz", resolution=32)
    assert made == {"files": 2, "generated": 2, "reused": 0, "errors": 0}
    cache_root = tmp_path / "cache" / "multilabel"
    assert {item.parent.name + item.stem for item in cache_root.rglob("*.webp")} == {sha, changed}
    assert generate_cache(library, tmp_path, "zzz", resolution=32)["reused"] == 2
    direct = read_image(original, image_transform(32), sha)[1]
    cached = read_training_image(original, sha, cache_root, 32, image_transform(32))
    assert torch.equal(direct, cached)
    offline = read_training_image(
        tmp_path / "offline.png", sha, cache_root, 32, image_transform(32)
    )
    assert torch.equal(direct, offline)
    assert all(
        sha256_file(path) == value
        for path, value in zip(
            (original, variant, other, manual), (sha, changed, different, untagged), strict=True
        )
    )

    library.apply_batch((changed,), clear=(a.id,))
    register_original_dataset(library, root, mapping)
    assert library.get_annotations(changed) == {}


def test_reindex_original_mapping_skips_deleted_tag_and_its_alias(tmp_path: Path) -> None:
    root = tmp_path / "original"
    path = _image(root / "hsr" / "robin" / "first.png", "red")
    digest = sha256_file(path)
    library = Library(tmp_path / "catalog")
    tag = library.get_or_create_tag("character", "hsr", "Robin")
    library.add_alias(tag.id, "Robin (old)")
    mapping = tmp_path / "folders.json"
    mapping.write_text(
        json.dumps(
            [
                {
                    "dataset": "hsr",
                    "folder": "robin",
                    "tags": [
                        {"kind": "character", "namespace": "hsr", "name": name}
                        for name in ("Robin", "Robin (old)")
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    register_original_dataset(library, root, mapping)
    assert library.get_annotations(digest) == {tag.id: "present"}

    library.delete_tag(tag.id)
    report = register_original_dataset(library, root, mapping)
    assert not report["arranged_labels"]
    assert not library.get_annotations(digest)
    assert not library.list_tags(namespace="hsr")
    assert (
        library.get_or_create_tag("character", "hsr", "Robin", require_unique_name=True).id
        != tag.id
    )


def test_shared_legacy_bytes_never_transfer_tags_to_distinct_originals(tmp_path: Path) -> None:
    root = tmp_path / "external"
    originals = [
        _image(root / f"{index}.png", color) for index, color in enumerate(("red", "blue"))
    ]
    derivative = _image(tmp_path / "shared.webp", "yellow")
    library = Library(tmp_path / "catalog")
    tag = library.get_or_create_tag("character", "zzz", "A")
    for path in originals:
        cached = library.import_file(
            derivative, source_kind="legacy_cache", original_sha256=sha256_file(path)
        ).asset
        library.apply_batch((cached.sha256,), present=(tag.id,))
    mapping = tmp_path / "map.json"
    mapping.write_text("[]", encoding="utf-8")
    report = register_original_dataset(library, root, mapping)
    assert report["ambiguous"] == 2 and report["linked"] == 0
    assert all(library.get_annotations(sha256_file(path)) == {} for path in originals)
    assert library.get_annotations(cached.sha256) == {tag.id: "present"}
    assert library.training_assets() == []


def test_curated_original_labels_take_precedence_over_automatic_tags(tmp_path: Path) -> None:
    root = tmp_path / "external"
    curated = _image(root / "band" / "A" / "curated.png", "red")
    unmapped = _image(root / "band" / "loose.png", "blue")
    library = Library(tmp_path / "library")
    a = library.get_or_create_tag("character", "band", "A")
    b = library.get_or_create_tag("character", "band", "B")
    for path in (curated, unmapped):
        sha = library.import_file(path, source_kind="workflow_input").asset.sha256
        library.record_suggestions(
            sha,
            model_version="m1",
            threshold_version="t1",
            scores={a.id: 0.98, b.id: 0.88},
            to_output=True,
        )
    mapping = tmp_path / "folders.json"
    mapping.write_text(
        json.dumps(
            [
                {
                    "dataset": "band",
                    "folder": "A",
                    "tags": [{"kind": "character", "namespace": "band", "name": "A"}],
                }
            ]
        ),
        encoding="utf-8",
    )

    register_original_dataset(library, root, mapping)
    curated_sha, unmapped_sha = map(sha256_file, (curated, unmapped))
    assert library.get_annotations(curated_sha) == {a.id: "present"}
    assert list(library.get_tag_records(curated_sha, include_model_output=True)) == [a.id]
    assert library.get_annotations(unmapped_sha) == {}
    assert {asset.sha256 for asset in library.training_assets()} == {curated_sha}
    assert library.object_path(curated_sha).is_file()
    assert library.asset_path(curated_sha) == curated
    curated.rename(tmp_path / curated.name)
    assert library.asset_path(curated_sha) == library.object_path(curated_sha)


def test_pending_original_folders_migrate_and_follow_formal_labels(tmp_path: Path) -> None:
    root = tmp_path / "external"
    first = _image(root / "hsr" / "robinabi" / "first.png", "red")
    loose = _image(root / "zzz" / "loose.png", "blue")
    duplicate = first.with_name("copy.png")
    second_folder = root / "gi" / "robinabi" / "copy.png"
    second_folder.parent.mkdir(parents=True)
    shutil.copyfile(first, duplicate)
    shutil.copyfile(first, second_folder)
    mapping = tmp_path / "folders.json"
    mapping.write_text("[]", encoding="utf-8")
    library = Library(tmp_path / "library")
    register_original_dataset(library, root, mapping)
    first_sha, loose_sha = map(sha256_file, (first, loose))
    collection = library.get_or_create_tag("collection", "hsr", "robinabi")
    formal = library.get_or_create_tag("character", "hsr", "Robin")
    library.apply_batch((first_sha,), present=(collection.id,))
    library.record_suggestions(
        loose_sha, model_version="m", threshold_version="t", scores={formal.id: 0.9}, to_output=True
    )
    with connect(library.db_path) as connection:
        connection.execute("DROP TABLE original_review_folders")
        connection.execute("DELETE FROM tags WHERE namespace = ?", (PENDING_REVIEW_GROUP,))
        connection.execute("PRAGMA user_version = 7")
    library = Library(library.root)

    pending = {tag.name: tag.id for tag in library.list_tags(namespace=PENDING_REVIEW_GROUP)}
    assert set(pending) == {"gi/robinabi", "hsr/robinabi", "zzz"}
    assert library.pending_folder_counts() == {pending["zzz"]: 1}
    assert PENDING_REVIEW_GROUP in library.list_tag_groups()
    assert PENDING_REVIEW_GROUP not in library.training_datasets()
    assert library.get_annotations(first_sha) == {collection.id: "present"}
    assert set(pending.values()).isdisjoint(tag.id for tag in library.list_tags())
    assert set(pending.values()).isdisjoint(library.prediction_tag_ids())
    library.apply_batch((first_sha,), clear=(collection.id,))
    assert library.pending_folder_counts() == dict.fromkeys(pending.values(), 1)
    both = (pending["hsr/robinabi"], pending["gi/robinabi"])
    assert [
        asset.sha256 for asset in library.list_assets(tag_group=PENDING_REVIEW_GROUP, tag_ids=both)
    ] == [first_sha]
    assert library.tag_counts(tag_group=PENDING_REVIEW_GROUP, tag_ids=both) == dict.fromkeys(
        both, 1
    )
    assert library.list_assets(tag_group=PENDING_REVIEW_GROUP, output_view="all") == []
    with pytest.raises(ValueError, match="仅用于浏览"):
        library.apply_batch((first_sha,), present=(both[0],))

    library.apply_batch((first_sha,), present=(formal.id,))
    assert library.pending_folder_counts() == {pending["zzz"]: 1}
    library.delete_tag(formal.id)
    assert library.pending_folder_counts() == dict.fromkeys(pending.values(), 1)


def test_sync_originals_tracks_moves_deletes_restores_and_disconnected_root(tmp_path: Path) -> None:
    root = tmp_path / "external"
    moved_src = _image(root / "hsr" / "Robin" / "a.png", "red")
    deleted_src = _image(root / "hsr" / "Robin" / "b.png", "blue")
    stay_src = _image(root / "hsr" / "Robin" / "c.png", "green")
    moved_sha, deleted_sha, stay_sha = map(sha256_file, (moved_src, deleted_src, stay_src))

    library = Library(tmp_path / "catalog")
    robin = library.get_or_create_tag("character", "hsr", "Robin")
    mapping = tmp_path / "folders.json"
    mapping.write_text(
        json.dumps(
            [
                {
                    "dataset": "hsr",
                    "folder": "Robin",
                    "tags": [{"kind": "character", "namespace": "hsr", "name": "Robin"}],
                }
            ]
        ),
        encoding="utf-8",
    )
    register_original_dataset(library, root, mapping)
    assert library.get_asset(moved_sha).state == "archived"
    assert library.get_asset(deleted_sha).state == "archived"
    assert library.has_live_original(moved_sha)
    assert library.has_live_original(deleted_sha)

    # 1. Move/rename moved_src and delete deleted_src (save backup bytes outside root to test restore).
    moved_dst = root / "hsr" / "renamed_folder" / "new_name.png"
    moved_dst.parent.mkdir(parents=True, exist_ok=True)
    moved_src.rename(moved_dst)
    deleted_backup = tmp_path / "deleted_backup.png"
    shutil.copyfile(deleted_src, deleted_backup)
    deleted_src.unlink()

    report = sync_original_dataset(library)
    assert report["scanned"] == 2
    assert report["reused"] == 1  # stay_src reused without re-hashing
    assert report["hashed"] == 1  # moved_dst hashed once
    assert report["moved"] == 1
    assert report["added"] == 0
    assert report["removed_paths"] == 2
    assert report["missing_excluded"] == 1
    assert report["demoted_archived"] == 0
    assert report["errors"] == 0

    # Moved file keeps its sha256, annotations, and archived state, and points to new path.
    assert library.get_annotations(moved_sha) == {robin.id: "present"}
    assert library.get_asset(moved_sha).state == "archived"
    assert library.asset_path(moved_sha) == moved_dst
    assert library.has_live_original(moved_sha)

    # Deleted file is excluded and removed from training assets and live original checks.
    assert library.get_asset(deleted_sha).state == "excluded"
    assert not library.has_live_original(deleted_sha)
    assert {asset.sha256 for asset in library.training_assets()} == {moved_sha, stay_sha}

    # 2. Second sync with no changes fast-paths everything without re-hashing.
    idle = sync_original_dataset(library)
    assert idle["scanned"] == 2 and idle["reused"] == 2 and idle["hashed"] == 0
    assert idle["removed_paths"] == 0 and idle["missing_excluded"] == 0

    # 3. Re-adding the deleted file under a new name restores its archived state and labels.
    restored_path = root / "hsr" / "restored.png"
    shutil.copyfile(deleted_backup, restored_path)
    restored = sync_original_dataset(library)
    assert restored["restored"] == 1
    assert library.get_asset(deleted_sha).state == "archived"
    assert library.get_annotations(deleted_sha) == {robin.id: "present"}
    assert library.asset_path(deleted_sha) == restored_path

    # 4. Deleting an archived original and re-importing from input demotes archived -> review.
    restored_path.unlink()
    library.import_file(deleted_backup, source_kind="workflow_input")
    assert library.object_path(deleted_sha).is_file()
    assert not library.has_live_original(deleted_sha)
    demoted = library.demote_missing_original(deleted_sha)
    assert demoted.state == "review"
    assert library.get_annotations(deleted_sha) == {robin.id: "present"}

    # 5. Disconnected root never wipes database records and has_live_original stays safe.
    moved_dst.unlink()
    stay_src.unlink()
    shutil.rmtree(root)
    with pytest.raises(NotADirectoryError):
        sync_original_dataset(library)
    assert library.get_asset(moved_sha).state == "archived"
    assert library.has_live_original(moved_sha)


def test_infer_input_allows_untagged_original_copy_and_dedup_keeps_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Copying an untagged original into input allows inference, archiving, and later dedup."""
    from types import SimpleNamespace

    from astratag.library.output_archive import archive_output_to_dataset
    from astratag.ml import artifacts, inference, registry
    from astratag.ml.workflow import infer_input

    root = tmp_path / "external"
    pending_file = _image(root / "hsr" / "unsorted" / "pending.png", "red")
    labeled_file = _image(root / "hsr" / "Robin" / "labeled.png", "blue")
    pending_sha, labeled_sha = map(sha256_file, (pending_file, labeled_file))

    library = Library(tmp_path / "catalog")
    robin = library.get_or_create_tag("character", "hsr", "Robin")
    mapping = tmp_path / "folders.json"
    mapping.write_text(
        json.dumps(
            [
                {
                    "dataset": "hsr",
                    "folder": "Robin",
                    "tags": [{"kind": "character", "namespace": "hsr", "name": "Robin"}],
                }
            ]
        ),
        encoding="utf-8",
    )
    register_original_dataset(library, root, mapping)
    # Even if an untagged original had state='archived' (e.g. after clearing tags), it must still infer.
    library.apply_batch((pending_sha,), state="archived")
    assert library.get_asset(pending_sha).state == "archived"
    assert library.get_asset(labeled_sha).state == "archived"

    # Copy both into project/input.
    project = tmp_path / "project"
    input_dir = project / "input"
    input_dir.mkdir(parents=True)
    shutil.copyfile(pending_file, input_dir / "pending.png")
    shutil.copyfile(labeled_file, input_dir / "labeled.png")

    monkeypatch.setattr(
        "astratag.ml.workflow.get_model",
        lambda _reg, _mid: SimpleNamespace(checkpoint=tmp_path / "ckpt.pt"),
    )
    monkeypatch.setattr(
        artifacts, "read_artifact", lambda _path: {"catalog_id": library.catalog_id}
    )
    monkeypatch.setattr(registry, "registry_path", lambda _proj, _cid: tmp_path)

    def fake_predict(paths, **_kwargs):
        for path in paths:
            yield SimpleNamespace(
                path=path,
                sha256=sha256_file(path),
                model_version="m1",
                threshold_version="t1",
                scores={robin.id: 0.96},
                status="ready",
                error="",
            )

    monkeypatch.setattr(inference, "predict", fake_predict)

    report = infer_input(library, project)
    assert report == {
        "files": 2,
        "output": 1,
        "no_tags": 0,
        "archived": 1,
        "duplicates": 0,
        "errors": 0,
    }
    assert [asset.sha256 for asset in library.list_assets(output_view="tagged")] == [pending_sha]

    # Archive moves the input copy into external/hsr/ and confirms the tag.
    archived = archive_output_to_dataset(library, input_root=input_dir, dataset_root=root)
    assert archived.archived == 1
    assert not (input_dir / "pending.png").exists()
    assert (root / "hsr" / "pending.png").is_file()
    assert library.get_asset(pending_sha).state == "archived"
    assert library.get_annotations(pending_sha) == {robin.id: "present"}

    # Later dedup removes the old duplicate in unsorted/; sync keeps archived copy and tags intact.
    pending_file.unlink()
    sync_report = sync_original_dataset(library)
    assert sync_report["removed_paths"] == 1
    assert sync_report["missing_excluded"] == 0
    assert library.get_asset(pending_sha).state == "archived"
    assert library.get_annotations(pending_sha) == {robin.id: "present"}
    assert library.asset_path(pending_sha) == root / "hsr" / "pending.png"


def test_sync_originals_preserves_records_when_walk_hits_read_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transient directory read errors must never prune or exclude existing catalog originals."""
    import os

    root = tmp_path / "external"
    protected_img = _image(root / "hsr" / "Locked" / "stay.png", "red")
    readable_img = _image(root / "hsr" / "Open" / "gone.png", "blue")
    protected_sha, readable_sha = map(sha256_file, (protected_img, readable_img))

    library = Library(tmp_path / "catalog")
    mapping = tmp_path / "folders.json"
    mapping.write_text(
        json.dumps(
            [
                {
                    "dataset": "hsr",
                    "folder": "Locked",
                    "tags": [{"kind": "character", "namespace": "hsr", "name": "LockedChar"}],
                },
                {
                    "dataset": "hsr",
                    "folder": "Open",
                    "tags": [{"kind": "character", "namespace": "hsr", "name": "OpenChar"}],
                },
            ]
        ),
        encoding="utf-8",
    )
    register_original_dataset(library, root, mapping)
    readable_img.unlink()

    locked_dir = root / "hsr" / "Locked"
    real_walk = os.walk

    def flaky_walk(top, *, onerror=None, **kwargs):
        for dirpath, dirnames, filenames in real_walk(top, onerror=onerror, **kwargs):
            if Path(dirpath) == locked_dir:
                if onerror is not None:
                    err = PermissionError(13, "Access denied", str(locked_dir))
                    onerror(err)
                dirnames[:] = []
                continue
            yield dirpath, dirnames, filenames

    monkeypatch.setattr(os, "walk", flaky_walk)
    summary = sync_original_dataset(library)
    assert summary["errors"] == 1
    # Unreadable Locked/ image must remain archived and intact; deleted Open/ image is still cleaned.
    assert library.get_asset(protected_sha).state == "archived"
    assert library.asset_path(protected_sha) == protected_img
    assert library.get_asset(readable_sha).state == "excluded"
    assert summary["missing_excluded"] == 1

    # Unattributed walk errors (filename=None) must protect all remaining active originals.
    def unattributed_walk(top, *, onerror=None, **kwargs):
        if onerror is not None:
            onerror(OSError("drive briefly unreadable"))
        return iter(())

    monkeypatch.setattr(os, "walk", unattributed_walk)
    summary2 = sync_original_dataset(library)
    assert summary2["errors"] == 1
    assert summary2["removed_paths"] == 0
    assert summary2["missing_excluded"] == 0
    assert library.get_asset(protected_sha).state == "archived"


def test_scan_errors_large_scale_lookup_and_common_atomic_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_ScanErrors lookup must scale linearly and common.py atomic helpers must retry WinError 32."""
    import logging
    import time

    from astratag.core import common
    from astratag.library.original_import import _ScanErrors

    errors = _ScanErrors()
    for i in range(2000):
        errors.record_file_error(Path(f"M:/sample_datasets/group/img_{i}.png"), OSError("io"))
    errors.record_walk_error(PermissionError(13, "denied", "M:/sample_datasets/locked"))

    start = time.perf_counter()
    assert errors.is_protected("m:\\sample_datasets\\group\\IMG_1999.PNG")
    assert errors.is_protected("M:/sample_datasets/locked/sub/file.png")
    assert not errors.is_protected("M:/sample_datasets/locked_other/file.png")
    misses = sum(errors.is_protected(f"M:/sample_datasets/group/other_{i}.png") for i in range(2000))
    assert misses == 0
    assert time.perf_counter() - start < 1.0

    # Verify atomic_write_text, atomic_torch_save, and atomic_copy all retry transient WinError 32.
    real_replace = common.os.replace
    src_file = tmp_path / "src.bin"
    src_file.write_bytes(b"payload")
    for name, fn in (
        ("text", lambda p: common.atomic_write_text(p, "hello")),
        ("torch", lambda p: common.atomic_torch_save(p, {"k": 1})),
        ("copy", lambda p: common.atomic_copy(src_file, p)),
    ):
        attempts = 0

        def flaky_replace(src: object, dst: object) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                exc = PermissionError("sharing violation")
                exc.winerror = 32  # type: ignore[attr-defined]
                raise exc
            real_replace(src, dst)

        monkeypatch.setattr(common.os, "replace", flaky_replace)
        target = tmp_path / f"out_{name}.bin"
        fn(target)
        assert attempts == 2
        assert target.is_file()
    monkeypatch.setattr(common.os, "replace", real_replace)

    # Verify configure_logging closes previous handlers before replacing them.
    log1 = tmp_path / "one.log"
    log2 = tmp_path / "two.log"
    logger = common.configure_logging(log1)
    first_file_handlers = [h for h in logger.handlers if isinstance(h, logging.FileHandler)]
    assert len(first_file_handlers) == 1
    common.configure_logging(log2)
    assert first_file_handlers[0].stream is None
    for handler in tuple(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
