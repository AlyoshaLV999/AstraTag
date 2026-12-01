"""Exercise grouped file archiving and exact-byte Input cleanup."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PIL import Image

from astratag.core.image_files import sha256_file
from astratag.library import Library, output_archive
from astratag.library.output_archive import (
    active_output_shas,
    archive_output_to_dataset,
)


def _output(library: Library, path: Path, *groups: str) -> str:
    Image.new("RGB", (12, 12), "green" if path.stem == "a" else "red").save(path)
    sha = library.import_file(path, source_kind="workflow_input").asset.sha256
    library.record_suggestions(
        sha, model_version="v1", threshold_version="t1", scores={}, to_output=True
    )
    if groups:
        tags = [
            library.get_or_create_tag("character", group, f"{group} character {i}")
            for i, group in enumerate(groups)
        ]
        library.apply_batch((sha,), present=[tag.id for tag in tags])
    return sha


def test_scoped_archive_uses_the_majority_group_and_removes_only_exact_input_copies(
    tmp_path: Path,
) -> None:
    library = Library(tmp_path / "library")
    input_root = tmp_path / "input"
    dataset_root = tmp_path / "datasets"
    input_root.mkdir()
    dataset_root.mkdir()
    first = input_root / "a.png"
    second = input_root / "b.png"
    sha = _output(library, first, "hsr", "zzz", "zzz")
    another = _output(library, second, "zzz")
    duplicate = input_root / "nested" / "renamed.bin"
    duplicate.parent.mkdir()
    shutil.copyfile(first, duplicate)
    renamed_image = input_root / "000.png"
    shutil.copyfile(first, renamed_image)
    elsewhere = tmp_path / "copy.png"
    shutil.copyfile(first, elsewhere)
    assert active_output_shas(library, [sha, another]) == {sha, another}

    result = archive_output_to_dataset(
        library, input_root=input_root, dataset_root=dataset_root, shas=[sha]
    )
    assert (result.archived, result.remaining, result.removed_inputs, result.errors) == (
        1,
        1,
        3,
        (),
    )
    assert [path.relative_to(dataset_root).as_posix() for path in dataset_root.rglob("*.png")] == [
        "zzz/a.png"
    ]
    assert (dataset_root / "zzz" / first.name).read_bytes() == elsewhere.read_bytes()
    assert not first.exists() and not duplicate.exists() and not renamed_image.exists()
    assert second.exists() and elsewhere.exists()
    assert active_output_shas(library, [sha, another]) == {another}
    assert library.latest_batch_id(source="dataset_archive") is not None
    assert library.latest_batch_id(source="manual") < library.latest_batch_id(
        source="dataset_archive"
    )
    assert len(library.get_annotations(sha)) == 3
    assert library.dataset_tag_ids() == {}
    assert [asset.sha256 for asset in library.training_assets("hsr")] == [sha]
    # Archiving registered the external originals for use when the managed copy is unavailable.
    library.object_path(sha).unlink()
    assert library.asset_path(sha).parent.parent == dataset_root


def test_archive_renames_collisions_and_leaves_untagged_input(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    input_root = tmp_path / "input"
    dataset_root = tmp_path / "datasets"
    input_root.mkdir()
    (dataset_root / "zzz").mkdir(parents=True)
    first = input_root / "a.png"
    sha = _output(library, first, "zzz")
    unconfirmed = _output(library, input_root / "b.png")
    original = first.read_bytes()
    colliding = dataset_root / "zzz" / first.name
    colliding.write_bytes(b"existing")
    alternate = dataset_root / "zzz" / f"a_{sha[:8]}.png"
    alternate.write_bytes(b"existing alternate")

    result = archive_output_to_dataset(library, input_root=input_root, dataset_root=dataset_root)
    assert result.archived == result.removed_inputs == 1
    assert result.remaining == 1 and not result.errors
    assert colliding.read_bytes() == b"existing"
    assert alternate.read_bytes() == b"existing alternate"
    assert (dataset_root / "zzz" / f"a_{sha[:8]}_2.png").read_bytes() == original
    assert not first.exists() and (input_root / "b.png").is_file()
    assert active_output_shas(library, [sha, unconfirmed]) == {unconfirmed}


def test_tied_archive_selects_one_group_and_reuses_existing_identical_file(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    input_root = tmp_path / "input"
    dataset_root = tmp_path / "datasets"
    input_root.mkdir()
    dataset_root.mkdir()
    first = input_root / "a.png"
    sha = _output(library, first, "hsr", "zzz")
    tied_groups = ("hsr", "zzz")
    chosen = tied_groups[int(sha, 16) % len(tied_groups)]
    directory = dataset_root / chosen
    directory.mkdir()
    destination = directory / first.name
    shutil.copyfile(first, destination)

    result = archive_output_to_dataset(library, input_root=input_root, dataset_root=dataset_root)
    assert result.archived == result.removed_inputs == 1 and not result.errors
    assert not first.exists() and list(dataset_root.rglob("*.png")) == [destination]
    assert len(library.get_annotations(sha)) == 2


def test_failed_publish_preserves_input_and_keeps_the_image_in_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = Library(tmp_path / "library")
    input_root = tmp_path / "input"
    dataset_root = tmp_path / "datasets"
    input_root.mkdir()
    dataset_root.mkdir()
    first = input_root / "a.png"
    sha = _output(library, first, "zzz")

    def fail_publish(_staged: Path, _destination: Path) -> bool:
        raise OSError("simulated inability to write the destination")

    with monkeypatch.context() as context:
        context.setattr(output_archive, "_publish_staged", fail_publish)
        result = archive_output_to_dataset(
            library, input_root=input_root, dataset_root=dataset_root
        )
    assert result.archived == result.removed_inputs == 0
    assert result.remaining == 1 and len(result.errors) == 1
    assert first.is_file() and library.get_asset(sha).state != "archived"
    assert not list(dataset_root.rglob("*.*"))

    retry = archive_output_to_dataset(library, input_root=input_root, dataset_root=dataset_root)
    assert retry.archived == retry.removed_inputs == 1 and not retry.errors
    assert (dataset_root / "zzz" / first.name).is_file() and not first.exists()


def test_out_of_tag_can_be_archived_with_external_drive_unavailable(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    input_root = tmp_path / "input"
    input_root.mkdir()
    dataset_root = tmp_path / "offline"
    local_root = tmp_path / "datasets"
    path = input_root / "a.png"
    other = input_root / "b.png"
    sha = _output(library, path)
    ordinary = _output(library, other, "zzz")
    out = library.get_or_create_tag("character", "", "OUTOFTAG")
    collection = library.get_or_create_tag("collection", "zzz", "Reviewed")
    library.apply_batch((sha,), present=(out.id, collection.id))

    result = archive_output_to_dataset(
        library, input_root=input_root, dataset_root=dataset_root, out_of_tag_root=local_root
    )
    assert result.archived == result.removed_inputs == 1 and result.remaining == 1
    assert len(result.errors) == 1 and "offline" in result.errors[0]
    assert not path.exists() and other.is_file()
    archived_path = local_root / "OUTOFTAG" / "a.webp"
    assert archived_path.is_file()
    compact_sha = sha256_file(archived_path)
    assert library.asset_path(compact_sha) == archived_path
    assert [a.sha256 for a in library.find_original_matches(sha)] == [compact_sha]
    assert [a.sha256 for a in library.training_assets("OUTOFTAG")] == [compact_sha]
    assert library.get_annotations(compact_sha) == {out.id: "present", collection.id: "present"}
    assert library.get_asset(sha).state == "excluded"
    assert not library.object_path(sha).exists()
    report = library.integrity_check()
    assert not (report.missing or report.corrupt or report.database_errors)
    assert library.get_asset(ordinary).state != "archived"


def test_retry_cleans_pending_input_without_redeleting_later_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = Library(tmp_path / "library")
    input_root = tmp_path / "input"
    dataset_root = tmp_path / "f-datasets"
    out_of_tag_root = tmp_path / "datasets"
    input_root.mkdir()
    dataset_root.mkdir()
    path = input_root / "a.png"
    sha = _output(library, path)
    out = library.get_or_create_tag("character", "", "OUTOFTAG")
    library.apply_batch((sha,), present=(out.id,))
    unlink = Path.unlink

    def deny_input(target: Path, *, missing_ok: bool = False) -> None:
        if target == path:
            raise PermissionError("file is still open")
        unlink(target, missing_ok=missing_ok)

    with monkeypatch.context() as context:
        context.setattr(Path, "unlink", deny_input)
        first = archive_output_to_dataset(
            library,
            input_root=input_root,
            dataset_root=dataset_root,
            out_of_tag_root=out_of_tag_root,
        )
    assert first.archived == 1 and first.remaining == first.removed_inputs == 0
    assert first.errors and path.exists()
    archived = out_of_tag_root / "OUTOFTAG" / "a.webp"
    assert archived.is_file()

    second = archive_output_to_dataset(
        library, input_root=input_root, dataset_root=dataset_root, out_of_tag_root=out_of_tag_root
    )
    assert second.archived == 0 and second.removed_inputs == 1 and not second.errors
    assert not path.exists()
    Image.new("RGB", (12, 12), "red").save(path)
    third = archive_output_to_dataset(
        library, input_root=input_root, dataset_root=dataset_root, out_of_tag_root=out_of_tag_root
    )
    assert third.removed_inputs == 0 and not third.errors and path.is_file()


def test_archive_batch_is_non_reversible_and_skipped_by_default_latest_batch(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    input_root = tmp_path / "input"
    dataset_root = tmp_path / "datasets"
    input_root.mkdir()
    dataset_root.mkdir()
    path = input_root / "archived.png"
    sha = _output(library, path, "hsr")
    manual_batch = library.latest_batch_id(source="manual")
    assert manual_batch is not None

    result = archive_output_to_dataset(library, input_root=input_root, dataset_root=dataset_root)
    assert result.archived == 1 and not result.errors
    archive_batch = library.latest_batch_id(source="dataset_archive")
    assert archive_batch is not None and archive_batch > manual_batch
    assert library.latest_batch_id() == manual_batch
    with pytest.raises(ValueError, match="归档"):
        library.undo_batch(archive_batch)
    assert library.get_asset(sha).state == "archived"


def test_archive_prioritizes_recorded_custom_source_and_cleans_duplicates(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    input_root = tmp_path / "missing_input"
    custom_dir = tmp_path / "custom_x"
    custom_dir.mkdir()
    dataset_root = tmp_path / "datasets"
    dataset_root.mkdir()

    primary = custom_dir / "IMG_1001.png"
    duplicate = custom_dir / "nested" / "IMG_1001_copy.png"
    duplicate.parent.mkdir()
    unrelated_copy = tmp_path / "backup" / "IMG_1001.png"
    unrelated_copy.parent.mkdir()

    sha = _output(library, primary, "hsr")
    shutil.copyfile(primary, duplicate)
    library.import_file(duplicate, source_kind="workflow_input")
    shutil.copyfile(primary, unrelated_copy)

    result = archive_output_to_dataset(library, input_root=input_root, dataset_root=dataset_root)
    assert (result.archived, result.remaining, result.removed_inputs, result.errors) == (
        1,
        0,
        2,
        (),
    )
    archived_path = dataset_root / "hsr" / "IMG_1001_copy.png"
    archived_by_primary = dataset_root / "hsr" / "IMG_1001.png"
    assert archived_path.is_file() or archived_by_primary.is_file()
    actual = archived_path if archived_path.is_file() else archived_by_primary
    assert sha256_file(actual) == sha
    assert not primary.exists() and not duplicate.exists()
    assert unrelated_copy.is_file()
    assert library.get_asset(sha).state == "archived"


def test_retry_cleans_pending_custom_source_without_deleting_later_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = Library(tmp_path / "library")
    input_root = tmp_path / "input"
    input_root.mkdir()
    custom_dir = tmp_path / "custom_x"
    custom_dir.mkdir()
    dataset_root = tmp_path / "f-datasets"
    out_of_tag_root = tmp_path / "datasets"
    dataset_root.mkdir()

    source = custom_dir / "custom_out.png"
    sha = _output(library, source)
    out = library.get_or_create_tag("character", "", "OUTOFTAG")
    library.apply_batch((sha,), present=(out.id,))

    unlink = Path.unlink

    def deny_custom(target: Path, *, missing_ok: bool = False) -> None:
        if target == source.resolve():
            raise PermissionError("file is still open")
        unlink(target, missing_ok=missing_ok)

    with monkeypatch.context() as context:
        context.setattr(Path, "unlink", deny_custom)
        first = archive_output_to_dataset(
            library,
            input_root=input_root,
            dataset_root=dataset_root,
            out_of_tag_root=out_of_tag_root,
        )
    assert first.archived == 1 and first.remaining == first.removed_inputs == 0
    assert first.errors and source.is_file()
    archived_webp = out_of_tag_root / "OUTOFTAG" / "custom_out.webp"
    assert archived_webp.is_file()

    second = archive_output_to_dataset(
        library,
        input_root=input_root,
        dataset_root=dataset_root,
        out_of_tag_root=out_of_tag_root,
    )
    assert second.archived == 0 and second.removed_inputs == 1 and not second.errors
    assert not source.exists()

    Image.new("RGB", (12, 12), "blue").save(source)
    third = archive_output_to_dataset(
        library,
        input_root=input_root,
        dataset_root=dataset_root,
        out_of_tag_root=out_of_tag_root,
    )
    assert third.removed_inputs == 0 and not third.errors and source.is_file()


def test_archive_falls_back_to_managed_object_for_ordinary_and_outoftag(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    input_root = tmp_path / "input"
    custom_dir = tmp_path / "custom_x"
    custom_dir.mkdir()
    dataset_root = tmp_path / "datasets"
    out_of_tag_root = tmp_path / "oot_datasets"
    dataset_root.mkdir()

    normal_src = custom_dir / "a.png"
    out_src = custom_dir / "crowd_orig.png"
    normal_sha = _output(library, normal_src, "hsr")
    out_sha = _output(library, out_src)
    assert normal_sha != out_sha
    out = library.get_or_create_tag("character", "", "OUTOFTAG")
    library.apply_batch((out_sha,), present=(out.id,))

    # Physically delete both external inputs so only library/objects/* remain.
    normal_src.unlink()
    out_src.unlink()
    assert library.object_path(normal_sha).is_file()
    assert library.object_path(out_sha).is_file()

    result = archive_output_to_dataset(
        library,
        input_root=input_root,
        dataset_root=dataset_root,
        out_of_tag_root=out_of_tag_root,
    )
    assert (result.archived, result.remaining, result.removed_inputs, result.errors) == (
        2,
        0,
        0,
        (),
    )
    archived_normal = dataset_root / "hsr" / "a.png"
    archived_out = out_of_tag_root / "OUTOFTAG" / "crowd_orig.webp"
    assert archived_normal.is_file() and sha256_file(archived_normal) == normal_sha
    assert archived_out.is_file()
    compact_sha = sha256_file(archived_out)
    assert library.get_asset(normal_sha).state == "archived"
    assert library.get_asset(compact_sha).state == "archived"
    assert library.get_asset(out_sha).state == "excluded"
    assert not library.object_path(out_sha).exists()


def test_archive_preserves_recorded_workflow_source_inside_protected_dataset_root(
    tmp_path: Path,
) -> None:
    library = Library(tmp_path / "library")
    input_root = tmp_path / "input"
    input_root.mkdir()
    dataset_root = tmp_path / "datasets"
    source = dataset_root / "existing_folder" / "inside.png"
    source.parent.mkdir(parents=True)

    sha = _output(library, source, "zzz")
    result = archive_output_to_dataset(library, input_root=input_root, dataset_root=dataset_root)
    assert (result.archived, result.remaining, result.removed_inputs, result.errors) == (
        1,
        0,
        0,
        (),
    )
    assert source.is_file()
    assert (dataset_root / "zzz" / "inside.png").is_file()
    assert sha256_file(dataset_root / "zzz" / "inside.png") == sha
    assert library.get_asset(sha).state == "archived"
