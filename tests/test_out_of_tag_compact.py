"""Verify compact WebP storage, external move-import, compaction, and deduplication for OUTOFTAG."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from astratag.cli.workflow import main as workflow_main
from astratag.core.image_files import sha256_file
from astratag.library import (
    Library,
    compact_out_of_tag_library,
    import_file_to_out_of_tag,
)
from astratag.library.original_import import register_original_dataset
from astratag.library.out_of_tag import stage_compact_webp
from astratag.ml.snapshot import SPLITS, build_snapshot
from astratag.ml.workflow import DEFAULT_RESOLUTION, infer_input


def _textured_image(
    path: Path,
    size: tuple[int, int] = (1024, 768),
    *,
    fmt: str = "PNG",
    seed: int = 24,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.effect_noise(size, seed).convert("RGB")
    if fmt == "JPEG":
        img.save(path, "JPEG", quality=95)
    elif fmt == "WEBP":
        img.save(path, "WEBP", quality=85, method=4)
    else:
        img.save(path, fmt)
    return path


def test_stage_compact_webp_resizes_and_is_idempotent(tmp_path: Path) -> None:
    """Oversized images shrink to <=512px WebP; already-compact WebPs reuse exact bytes."""
    large = _textured_image(tmp_path / "large.png", (1200, 800), fmt="PNG")
    staging = tmp_path / "staging"

    with stage_compact_webp(large, staging) as compact:
        assert not compact.reused_original_bytes
        assert compact.compact_size < compact.original_size
        with Image.open(compact.staged_path) as encoded:
            assert encoded.format == "WEBP"
            assert encoded.size == (512, 341)
        out_webp = tmp_path / "already.webp"
        shutil.copyfile(compact.staged_path, out_webp)
        expected_compact_sha = compact.compact_sha256

    assert not list(staging.glob("*.part"))

    with stage_compact_webp(out_webp, staging) as second:
        assert second.reused_original_bytes
        assert second.compact_sha256 == expected_compact_sha == second.original_sha256


def test_import_file_to_out_of_tag_moves_deduplicates_and_protects_originals(
    tmp_path: Path,
) -> None:
    """External move-import stores <=512px WebP, removes external source, and guards internal originals."""
    library = Library(tmp_path / "library")
    out_of_tag_root = tmp_path / "datasets"
    orig_root = tmp_path / "originals"
    orig_char_dir = orig_root / "hsr" / "Robin"
    orig_char_dir.mkdir(parents=True)
    char_img = _textured_image(orig_char_dir / "robin.png", (600, 600), seed=11)
    char_sha = sha256_file(char_img)
    mapping = tmp_path / "mapping.json"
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
    register_original_dataset(library, orig_root, mapping)
    robin = library.get_or_create_tag("character", "hsr", "Robin")
    library.apply_batch((char_sha,), present=(robin.id,), state="archived")

    # 1. External large image is moved -> compressed WebP in datasets/OUTOFTAG, source deleted, no objects blob.
    ext_dir = tmp_path / "incoming"
    src = _textured_image(ext_dir / "scene.png", (1024, 1024), seed=77)
    dup = ext_dir / "scene_copy.png"
    shutil.copyfile(src, dup)
    orig_sha = sha256_file(src)
    orig_size = src.stat().st_size

    first = import_file_to_out_of_tag(library, src, out_of_tag_root=out_of_tag_root)
    assert first.created is True
    assert first.moved_source is True
    assert not src.exists()
    assert first.destination == out_of_tag_root / "OUTOFTAG" / "scene.webp"
    assert first.destination.is_file()
    assert first.asset.sha256 == sha256_file(first.destination)
    assert first.asset.state == "archived"
    assert first.saved_bytes == orig_size - first.destination.stat().st_size
    assert not library.object_path(orig_sha).exists()
    assert not library.object_path(first.asset.sha256).exists()
    out_tag = next(t for t in library.list_tags() if t.name == "OUTOFTAG")
    assert library.get_annotations(first.asset.sha256) == {out_tag.id: "present"}
    assert library.find_original_matches(orig_sha) == [first.asset]

    # 2. Re-importing an identical copy deduplicates and deletes duplicate external file without creating _2.webp.
    assert sha256_file(dup) == orig_sha
    second = import_file_to_out_of_tag(library, dup, out_of_tag_root=out_of_tag_root)
    assert second.created is False
    assert second.moved_source is True
    assert not dup.exists()
    assert second.asset.sha256 == first.asset.sha256
    assert list((out_of_tag_root / "OUTOFTAG").glob("*.webp")) == [first.destination]

    # 3. Importing an already-in-place WebP in datasets/OUTOFTAG never deletes itself.
    in_place = import_file_to_out_of_tag(library, first.destination, out_of_tag_root=out_of_tag_root)
    assert in_place.created is False
    assert in_place.moved_source is False
    assert first.destination.is_file()

    # 4. Protects files inside original_dataset_root, library.root, and character-tagged copies.
    with pytest.raises(ValueError, match="原图库目录"):
        import_file_to_out_of_tag(library, char_img, out_of_tag_root=out_of_tag_root)

    char_ext_copy = ext_dir / "robin_dup.png"
    shutil.copyfile(char_img, char_ext_copy)
    with pytest.raises(ValueError, match="具体角色"):
        import_file_to_out_of_tag(library, char_ext_copy, out_of_tag_root=out_of_tag_root)
    assert char_ext_copy.is_file()

    report = library.integrity_check()
    assert not (report.missing or report.corrupt or report.orphaned or report.database_errors)
    backup_dir = library.backup(tmp_path / "backup_lib")
    assert (backup_dir / "library.sqlite3").is_file()


def test_import_workflow_inputs_deduplicates_compacted_out_of_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Putting a previously compacted OUTOFTAG original back into input/ skips objects copy & GPU inference."""
    library = Library(tmp_path / "library")
    out_of_tag_root = tmp_path / "datasets"
    pool = tmp_path / "pool"
    orig = _textured_image(pool / "unrelated.png", (900, 900), seed=55)
    orig_copy = tmp_path / "again.png"
    shutil.copyfile(orig, orig_copy)
    orig_sha = sha256_file(orig)

    moved = import_file_to_out_of_tag(library, orig, out_of_tag_root=out_of_tag_root)
    assert not orig.exists()

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    returned = input_dir / "unrelated_returned.png"
    shutil.copyfile(orig_copy, returned)

    imported, errors = library.import_workflow_inputs([returned])
    assert not errors
    assert len(imported) == 1
    assert imported[0][1].sha256 == moved.asset.sha256
    assert imported[0][1].state == "archived"
    assert not library.object_path(orig_sha).exists()
    assert library.get_asset(orig_sha) is None

    # Verify infer_input treats it as already archived without invoking predict().
    model_id = "0" * 64
    fake_model_dir = tmp_path / "models" / "multilabel" / library.catalog_id / model_id
    fake_model_dir.mkdir(parents=True)
    ckpt = fake_model_dir / "best.pt"
    ckpt.write_bytes(b"stub")
    (fake_model_dir / "model.json").write_text(
        json.dumps(
            {
                "name": "stub-model",
                "input_size": DEFAULT_RESOLUTION,
                "trained_tags": 1,
                "ready_tags": 0,
                "registered_at": "2026-11-28T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    import astratag.ml.artifacts as artifacts_mod
    import astratag.ml.inference as inference_mod

    monkeypatch.setattr(
        artifacts_mod, "read_artifact", lambda _p: {"catalog_id": library.catalog_id}
    )

    def fail_predict(*_a, **_kw):
        raise AssertionError("predict() should not run when compacted OUTOFTAG already exists")

    monkeypatch.setattr(inference_mod, "predict", fail_predict)
    infer_report = infer_input(library, tmp_path, model_id=model_id)
    assert infer_report["archived"] == 1
    assert infer_report["output"] == 0


def test_compact_out_of_tag_library_preserves_metadata_splits_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Compacting existing OUTOFTAG images preserves tags, rating, group, and prior split provenance."""
    lib_dir = tmp_path / "datasets" / "library"
    library = Library(lib_dir)
    out_of_tag_root = tmp_path / "datasets"
    out_tag = library.get_or_create_tag("character", "", "OUTOFTAG")
    col_tag = library.get_or_create_tag("collection", "meta", "Poster")

    # Case A: OUTOFTAG only in objects/ (legacy managed import) with manual edit + rating + group.
    src_a = _textured_image(tmp_path / "src_a.png", (1024, 768), seed=31)
    sha_a = library.import_file(src_a).asset.sha256
    library.apply_batch(
        (sha_a,),
        present=(out_tag.id, col_tag.id),
        rating="nsfw",
        group_id="group-a",
        state="archived",
    )

    # Case B: OUTOFTAG stored as uncompressed .jpg inside datasets/OUTOFTAG AND duplicated in objects/.
    out_jpg = _textured_image(out_of_tag_root / "OUTOFTAG" / "old_scene.jpg", (960, 720), fmt="JPEG", seed=42)
    sha_b = library.import_file(out_jpg, source_kind="original_dataset", initial_state="archived").asset.sha256
    library.apply_batch((sha_b,), present=(out_tag.id,), state="archived")
    # Register old_scene.jpg in original_files by simulating register_original_dataset / manual insert.
    with pytest.MonkeyPatch.context():
        import sqlite3

        con = sqlite3.connect(library.db_path)
        con.execute(
            "INSERT OR REPLACE INTO original_files(path, root, sha256, size_bytes) VALUES (?, ?, ?, ?)",
            (str(out_jpg), str(out_of_tag_root), sha_b, out_jpg.stat().st_size),
        )
        con.commit()
        con.close()

    # Build a prior snapshot before compaction to verify split preservation & replay priority.
    tags_before, rows_before = library.snapshot_data(training_only=True, accepted_labels=True)
    prior_snap = build_snapshot(
        rows_before,
        tags_before,
        catalog_id=library.catalog_id,
        fractions=dict(zip(SPLITS, (0.5, 0.25, 0.25, 0.0), strict=True)),
    )
    prior_split_a = next(row.split for row in prior_snap.rows if row.sha256 == sha_a)

    res = compact_out_of_tag_library(library, out_of_tag_root=out_of_tag_root)
    assert res.converted == 2
    assert res.skipped == 0
    assert res.cleaned_objects == 2
    assert res.saved_bytes > 0
    assert not out_jpg.exists()
    assert not library.object_path(sha_a).exists()
    assert not library.object_path(sha_b).exists()

    comp_a = library.find_original_matches(sha_a)[0]
    assert comp_a.state == "archived"
    assert comp_a.rating == "nsfw"
    assert comp_a.group_id == "group-a"
    assert library.get_annotations(comp_a.sha256) == {out_tag.id: "present", col_tag.id: "present"}
    assert library.get_asset(sha_a).state == "excluded"

    # Second run is idempotent -> already_compact == 2.
    second = compact_out_of_tag_library(library, out_of_tag_root=out_of_tag_root)
    assert second.converted == 0 and second.already_compact == 2 and second.cleaned_objects == 0

    # Prior split and manual edit replay priority propagate through compaction.
    tags_after, rows_after = library.snapshot_data(training_only=True, accepted_labels=True)
    next_snap = build_snapshot(
        rows_after, tags_after, catalog_id=library.catalog_id, previous=prior_snap
    )
    next_row_a = next(row for row in next_snap.rows if row.sha256 == comp_a.sha256)
    assert next_row_a.split == prior_split_a

    manually_edited, _ = library.replay_priority_metadata()
    assert comp_a.sha256 in manually_edited

    report = library.integrity_check()
    assert not (report.missing or report.corrupt or report.orphaned or report.database_errors)

    # CLI compact-outoftag executes cleanly against the same library.
    rc = workflow_main(
        ["--library", str(lib_dir), "compact-outoftag", "--out-of-tag-root", str(out_of_tag_root)]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["already_compact"] == 2
    assert payload["converted"] == 0
