"""Tests for soft-deletion to Recycle Bin, tombstones, and exact-identity recovery."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
from PIL import Image

from astratag.library import Library
from astratag.library.original_import import (
    register_original_dataset,
    sync_original_dataset,
)
from astratag.library.output_archive import archive_output_to_dataset
from astratag.library.schema import SCHEMA_VERSION, connect
from astratag.ml.snapshot import build_snapshot


def _image(path: Path, color: str | tuple[int, int, int] = "red") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.new("RGB", (32, 32), color) as img:
        img.save(path)
    return path


class _MockRecycleBin:
    """In-temp Recycle Bin simulator storing original relative layout per unique slot."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.trashed: dict[Path, Path] = {}
        self.counter = 0

    def trash(self, raw_path: str) -> None:
        src = Path(raw_path)
        self.counter += 1
        bucket = self.root / f"item_{self.counter}"
        bucket.mkdir(parents=True, exist_ok=True)
        dst = bucket / src.name
        shutil.move(str(src), str(dst))
        self.trashed[src] = dst

    def restore(self, original_path: Path) -> None:
        stored = self.trashed.pop(original_path)
        original_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(stored), str(original_path))


def test_schema_v8_migrates_in_place_to_v9(tmp_path: Path) -> None:
    db_root = tmp_path / "library"
    library = Library(db_root)
    with connect(library.db_path) as connection:
        connection.execute("DROP TABLE asset_deletions")
        connection.execute("PRAGMA user_version = 8")
    reopened = Library(db_root)
    with connect(reopened.db_path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        row = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'asset_deletions'"
        ).fetchone()
        assert row is not None


def test_trash_and_restore_external_original_both_same_and_moved_path(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    dataset_root = tmp_path / "datasets"
    recycle = _MockRecycleBin(tmp_path / "recycle")

    robin_img = _image(dataset_root / "hsr" / "Robin" / "robin_01.png", "purple")
    _image(dataset_root / "hsr" / "Stay" / "stay_01.png", "blue")
    mapping = tmp_path / "mapping.json"
    mapping.write_text(
        json.dumps(
            [
                {
                    "dataset": "hsr",
                    "folder": "Robin",
                    "tags": [{"kind": "character", "namespace": "hsr", "name": "Robin"}],
                },
                {
                    "dataset": "hsr",
                    "folder": "Stay",
                    "tags": [{"kind": "character", "namespace": "hsr", "name": "Stay"}],
                },
            ]
        ),
        encoding="utf-8",
    )
    register_original_dataset(library, dataset_root, mapping)
    robin_sha = library.asset_path(
        library.list_assets(source_query="robin_01.png")[0].sha256
    )
    assert robin_sha == robin_img
    robin_digest = library.list_assets(source_query="robin_01.png")[0].sha256
    robin_tag = library.get_or_create_tag("character", "hsr", "Robin")
    stay_digest = library.list_assets(source_query="stay_01.png")[0].sha256
    stay_tag = library.get_or_create_tag("character", "hsr", "Stay")

    library.apply_batch((robin_digest,), rating="nsfw", group_id="robin-set-1")

    res = library.trash_assets((robin_digest,), trash_fn=recycle.trash)
    assert res.deleted == (robin_digest,)
    assert res.trashed_files == 1
    assert res.failed == {}
    assert not robin_img.exists()
    assert library.get_asset(robin_digest).state == "excluded"
    assert not library.has_live_original(robin_digest)
    assert library.list_assets(include_excluded=False) == [library.get_asset(stay_digest)]
    assert library.tag_counts() == {stay_tag.id: 1}
    assert [a.sha256 for a in library.training_assets()] == [stay_digest]
    assert library.integrity_check().ok

    backup_dir = library.backup(tmp_path / "backup")
    assert Library(backup_dir).integrity_check().ok

    # Restore from Recycle Bin back to exact path -> automatic tombstone recovery.
    recycle.restore(robin_img)
    assert robin_img.is_file()
    restored = library.reconcile_restored_deletions()
    assert restored.restored == (robin_digest,)
    assert restored.restored_paths == 1
    asset_after = library.get_asset(robin_digest)
    assert asset_after.state == "archived"
    assert asset_after.rating == "nsfw"
    assert asset_after.group_id == "robin-set-1"
    assert library.get_annotations(robin_digest) == {robin_tag.id: "present"}
    assert library.tag_counts() == {robin_tag.id: 1, stay_tag.id: 1}
    assert library.has_live_original(robin_digest)

    # Trash again, then restore under a renamed/moved path inside the original dataset root -> sync_original_dataset recovers it.
    res2 = library.trash_assets((robin_digest,), trash_fn=recycle.trash)
    assert res2.deleted == (robin_digest,)
    trashed_copy = recycle.trashed.pop(robin_img)
    moved_restore = dataset_root / "hsr" / "Robin" / "robin_renamed.png"
    shutil.move(str(trashed_copy), str(moved_restore))
    sync_summary = sync_original_dataset(library)
    assert sync_summary["restored"] == 1
    assert library.get_asset(robin_digest).state == "archived"
    assert library.asset_path(robin_digest) == moved_restore
    assert library.get_annotations(robin_digest) == {robin_tag.id: "present"}
    with connect(library.db_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM asset_deletions").fetchone()[0] == 0


def test_trash_and_restore_outoftag_and_output_input_and_managed_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = Library(tmp_path / "library")
    recycle = _MockRecycleBin(tmp_path / "recycle")
    monkeypatch.setattr("astratag.library.deletion.send2trash", recycle.trash)

    # 1. OUTOFTAG archived via archive_output_to_dataset (outside main original_dataset_root).
    project = tmp_path / "project"
    input_dir = project / "input"
    datasets_root = project / "datasets"
    input_dir.mkdir(parents=True)
    out_src = _image(input_dir / "crowd.png", "orange")
    out_tag = library.get_or_create_tag("character", "", "OUTOFTAG")
    out_imported, out_errors = library.import_workflow_inputs([out_src])
    assert not out_errors
    out_sha = out_imported[0][1].sha256
    library.record_suggestions(out_sha, model_version="m1", threshold_version="t1", scores={out_tag.id: 0.9}, to_output=True)
    library.apply_batch((out_sha,), present=(out_tag.id,))
    archive_res = archive_output_to_dataset(
        library,
        input_root=input_dir,
        dataset_root=tmp_path / "main_datasets",
        out_of_tag_root=datasets_root,
    )
    assert archive_res.archived == 1
    compact_out_sha = library.training_assets("OUTOFTAG")[0].sha256
    out_archived_path = library.asset_path(compact_out_sha)
    assert out_archived_path.parent == datasets_root / "OUTOFTAG"
    assert out_archived_path.suffix == ".webp"

    trashed_out = library.trash_assets((compact_out_sha,))
    assert trashed_out.deleted == (compact_out_sha,)
    assert not out_archived_path.exists()
    assert not library.object_path(compact_out_sha).exists()
    recycle.restore(out_archived_path)
    restored_out = library.reconcile_restored_deletions()
    assert restored_out.restored == (compact_out_sha,)
    assert library.get_asset(compact_out_sha).state == "archived"
    assert library.get_annotations(compact_out_sha) == {out_tag.id: "present"}

    # 2. Active Output (workflow_input) -> only input/ goes to Recycle Bin, objects/ silently cleaned.
    alice = library.get_or_create_tag("character", "hsr", "Alice")
    wf_path = _image(input_dir / "pending.png", "green")
    wf_imported, wf_errors = library.import_workflow_inputs([wf_path])
    assert not wf_errors
    wf_sha = wf_imported[0][1].sha256
    library.record_suggestions(
        wf_sha, model_version="m1", threshold_version="t1", scores={alice.id: 0.92}, to_output=True
    )
    assert [a.sha256 for a in library.list_assets(output_view="all")] == [wf_sha]
    wf_del = library.trash_assets((wf_sha,))
    assert wf_del.deleted == (wf_sha,)
    assert wf_del.removed_objects == 1
    assert not wf_path.exists()
    assert not library.object_path(wf_sha).exists()
    assert list(recycle.trashed.keys()) == [wf_path]  # No hex blob in Recycle Bin
    assert library.list_assets(output_view="all") == []
    assert library.output_counts() == (0, 0, {})

    recycle.restore(wf_path)
    wf_restored = library.reconcile_restored_deletions()
    assert wf_restored.restored == (wf_sha,)
    assert library.object_path(wf_sha).is_file()
    assert [a.sha256 for a in library.list_assets(output_view="all")] == [wf_sha]
    assert library.get_asset(wf_sha).state == "unlabeled"

    # 3. Managed-only asset (direct import_file) -> external source untouched, managed object trashed & restored.
    external_download = _image(tmp_path / "downloads" / "art.png", "cyan")
    managed_sha = library.import_file(external_download).asset.sha256
    library.apply_batch((managed_sha,), present=(alice.id,), state="review")
    managed_obj = library.object_path(managed_sha)
    managed_del = library.trash_assets((managed_sha,))
    assert managed_del.deleted == (managed_sha,)
    assert external_download.is_file()
    assert not managed_obj.exists()
    assert managed_obj in recycle.trashed

    recycle.restore(managed_obj)
    managed_restored = library.reconcile_restored_deletions()
    assert managed_restored.restored == (managed_sha,)
    assert library.get_asset(managed_sha).state == "review"
    assert library.get_annotations(managed_sha) == {alice.id: "present"}


def test_deletion_safety_guards_undo_block_and_snapshot_split_preservation(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    recycle = _MockRecycleBin(tmp_path / "recycle")
    tag_a = library.get_or_create_tag("character", "band", "Anon")
    tag_b = library.get_or_create_tag("character", "band", "Soyo")

    a_path = _image(tmp_path / "orig" / "band" / "Anon" / "a.png", "red")
    b_path = _image(tmp_path / "orig" / "band" / "Soyo" / "b.png", "blue")
    c_path = _image(tmp_path / "orig" / "band" / "Soyo" / "c.png", "yellow")
    mapping = tmp_path / "map.json"
    mapping.write_text(
        json.dumps(
            [
                {"dataset": "band", "folder": "Anon", "tags": [{"kind": "character", "namespace": "band", "name": "Anon"}]},
                {"dataset": "band", "folder": "Soyo", "tags": [{"kind": "character", "namespace": "band", "name": "Soyo"}]},
            ]
        ),
        encoding="utf-8",
    )
    register_original_dataset(library, tmp_path / "orig", mapping)
    sha_a = library.list_assets(source_query="a.png")[0].sha256
    sha_b = library.list_assets(source_query="b.png")[0].sha256
    sha_c = library.list_assets(source_query="c.png")[0].sha256

    # Replace file bytes with another image on disk -> SHA-256 mismatch refuses deletion.
    _image(b_path, "black")
    mismatch_res = library.trash_assets((sha_b,), trash_fn=recycle.trash)
    assert sha_b in mismatch_res.failed
    assert library.get_asset(sha_b).state == "archived"

    # Simulated OS lock on one file -> partial failure isolates cleanly without aborting others.
    def flaky_trash(raw: str) -> None:
        if os.path.normcase(raw) == os.path.normcase(str(b_path)):
            raise PermissionError("file locked")
        recycle.trash(raw)

    # Restore b_path bytes first so failure is strictly the lock error.
    _image(b_path, "blue")
    partial = library.trash_assets((sha_a, sha_b), trash_fn=flaky_trash)
    assert partial.deleted == (sha_a,)
    assert sha_b in partial.failed
    assert library.get_asset(sha_a).state == "excluded"
    assert library.get_asset(sha_b).state == "archived"

    # undo_batch must reject asset_delete batch.
    delete_batch = library.latest_batch_id(source="asset_delete")
    assert delete_batch is not None
    with pytest.raises(ValueError, match="文件删除"):
        library.undo_batch(delete_batch)

    # Already-missing file on disk still soft-deletes cleanly.
    c_path.unlink()
    missing_res = library.trash_assets((sha_c,), trash_fn=recycle.trash)
    assert missing_res.already_missing == (sha_c,)
    assert library.get_asset(sha_c).state == "excluded"

    # Snapshot with include_excluded=True skips deleted sha_a in rows but preserves its split in retained_splits.
    recycle.restore(a_path)
    library.reconcile_restored_deletions()
    assert library.get_asset(sha_a).state == "archived"

    tags, rows_before = library.snapshot_data(training_only=True, include_excluded=True, accepted_labels=True)
    snap1 = build_snapshot(rows_before, tags, catalog_id=library.catalog_id, accepted_labels=True)
    split_a = next(row.split for row in snap1.rows if row.sha256 == sha_a)

    library.trash_assets((sha_a,), trash_fn=recycle.trash)
    tags2, rows_excluded = library.snapshot_data(training_only=True, include_excluded=True, accepted_labels=True)
    snap2 = build_snapshot(rows_excluded, tags2, catalog_id=library.catalog_id, previous=snap1, accepted_labels=True)
    assert all(row.sha256 != sha_a for row in snap2.rows)
    assert dict(snap2.retained_splits).get(sha_a) == (split_a,)

    recycle.restore(a_path)
    library.reconcile_restored_deletions()
    tags3, rows_restored = library.snapshot_data(training_only=True, include_excluded=True, accepted_labels=True)
    snap3 = build_snapshot(rows_restored, tags3, catalog_id=library.catalog_id, previous=snap2, accepted_labels=True)
    assert next(row.split for row in snap3.rows if row.sha256 == sha_a) == split_a
    assert library.tag_counts() == {tag_a.id: 1, tag_b.id: 1}


def test_trash_keeps_tombstone_when_managed_cleanup_fails_and_blocks_false_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Locked managed cache file must not lose tombstone or prematurely resurrect a trashed input."""
    library = Library(tmp_path / "library")
    recycle = _MockRecycleBin(tmp_path / "recycle")
    input_dir = tmp_path / "input"
    wf_path = _image(input_dir / "locked_cache.png", "magenta")
    imported, errors = library.import_workflow_inputs([wf_path])
    assert not errors
    sha = imported[0][1].sha256
    assert library.object_path(sha).is_file()

    def deny_unlink(_path: Path) -> None:
        raise PermissionError("thumbnail reader holds handle")

    monkeypatch.setattr("astratag.library.deletion._unlink_with_retry", deny_unlink)
    res = library.trash_assets((sha,), trash_fn=recycle.trash)
    assert res.deleted == (sha,)
    assert res.failed == {}
    assert res.removed_objects == 0
    assert not wf_path.exists()
    assert library.object_path(sha).is_file()
    assert library.get_asset(sha).state == "excluded"

    # Lingering objects/ copy must NOT falsely resurrect the asset while user file is in Recycle Bin.
    reconciled = library.reconcile_restored_deletions()
    assert reconciled.restored == ()
    assert library.get_asset(sha).state == "excluded"

    # Restoring the actual user file from Recycle Bin restores the asset cleanly.
    recycle.restore(wf_path)
    restored = library.reconcile_restored_deletions()
    assert restored.restored == (sha,)
    assert library.get_asset(sha).state == "unlabeled"


def test_has_redirect_ancestor_respects_stop_at_and_bounds(tmp_path: Path) -> None:
    """has_redirect_ancestor must stop cleanly at stop_at and handle unrelated stop_at safely."""
    from astratag.library.objects import has_redirect_ancestor

    root = tmp_path / "root"
    deep = root / "a" / "b" / "img.png"
    deep.parent.mkdir(parents=True)
    deep.write_bytes(b"ok")
    unrelated = tmp_path / "other"
    unrelated.mkdir()

    assert not has_redirect_ancestor(deep, stop_at=root)
    assert not has_redirect_ancestor(root, stop_at=root)
    assert not has_redirect_ancestor(deep, stop_at=unrelated)
    assert not has_redirect_ancestor(deep, stop_at=None)
