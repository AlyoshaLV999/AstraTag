"""Catalog invariants for image identity, annotations, and recoverable writes."""

from __future__ import annotations

import hashlib
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import UUID

import pytest
from PIL import Image, UnidentifiedImageError

from astratag.library import Library
from astratag.library.schema import connect


def image_file(path: Path, color: str = "red") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Image.new("RGB", (8, 12), color) as image:
        image.save(path)
    return path


def test_import_by_bytes_and_provenance(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    first = image_file(tmp_path / "first" / "a.png")
    alias = tmp_path / "renamed.png"
    shutil.copyfile(first, alias)
    actual_hash = hashlib.sha256(first.read_bytes()).hexdigest()
    different = image_file(tmp_path / "second" / "a.png", "blue")
    original = "c" * 64

    asset = library.import_file(first, expected_sha256=actual_hash).asset
    tag = library.get_or_create_tag("character", "story", "Alice")
    library.apply_batch([asset.sha256], present=[tag.id], state="archived")
    duplicate = library.import_file(alias, source_kind="migrated", initial_state="review")
    derivative = library.import_file(different, original_sha256=original, initial_state="review")
    library.import_file(alias, source_kind="migrated")

    assert asset.sha256 == duplicate.asset.sha256 == actual_hash
    assert duplicate.asset.state == "archived"
    assert not duplicate.created
    assert derivative.asset.state == "review"
    assert derivative.asset.sha256 != actual_hash
    assert library.get_annotations(actual_hash) == {tag.id: "present"}
    assert library.object_path(actual_hash).read_bytes() == alias.read_bytes()
    assert [source.path for source in library.get_sources(actual_hash)] == [str(first), str(alias)]
    assert library.get_primary_sources([actual_hash])[actual_hash].path == str(first)
    assert library.find_original_matches(original) == [derivative.asset]
    _, rows = library.snapshot_data()
    assert {row.asset.sha256: row.original_sha256s for row in rows} == {
        actual_hash: (),
        derivative.asset.sha256: (original,),
    }


def test_failed_import_and_concurrent_retry(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    source = image_file(tmp_path / "origin.png")
    same = tmp_path / "duplicate.png"
    shutil.copyfile(source, same)
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"hello world")
    with pytest.raises(ValueError, match="bytes changed"):
        library.import_file(source, expected_sha256="f" * 64)
    with pytest.raises(UnidentifiedImageError):
        library.import_file(bad)
    assert library.list_assets() == []
    assert library.integrity_check().staged == ()

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(library.import_file, (source, same)))
    assert sum(result.created for result in results) == 1
    assert len({result.asset.sha256 for result in results}) == 1
    assert len(library.get_sources(results[0].asset.sha256)) == 2
    assert library.integrity_check().ok


def test_multilabel_review_unknown_group_and_filters(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    alice = library.get_or_create_tag("character", "work-a", "Alice")
    bob = library.get_or_create_tag("character", "work-a", "Bob")
    carol = library.get_or_create_tag("character", "work-a", "Carol")
    first = library.import_file(image_file(tmp_path / "first.png")).asset.sha256
    second = library.import_file(image_file(tmp_path / "second.png", "blue")).asset.sha256
    library.apply_batch(
        [first],
        present=[alice.id, bob.id],
        reviewed_scope=[alice.id, bob.id, carol.id],
        group_id="same art",
        rating="nsfw",
        state="archived",
    )
    library.apply_batch([second], present=[alice.id], group_id="same art")
    late = library.get_or_create_tag("character", "work-a", "Late addition")

    assert [asset.sha256 for asset in library.list_assets(tag_ids=[alice.id, bob.id])] == [first]
    assert {
        asset.sha256 for asset in library.list_assets(tag_ids=[alice.id, bob.id], match_all=False)
    } == {
        first,
        second,
    }
    assert library.list_assets(tag_ids=[carol.id]) == []
    assert [asset.sha256 for asset in library.list_assets(rating="nsfw", group_id="same art")] == [
        first
    ]
    tags, rows = library.snapshot_data(namespace="work-a")
    assert [tag.id for tag in tags] == [alice.id, bob.id, carol.id, late.id]
    preview = {row.asset.sha256: row for row in rows}
    assert preview[first].annotations == {
        alice.id: "present",
        bob.id: "present",
        carol.id: "absent",
    }
    assert preview[first].reviewed_scope == {alice.id, bob.id, carol.id}
    assert preview[second].annotations == {alice.id: "present"}
    assert preview[second].reviewed_scope == set()

    assert library.apply_batch([first], present=[carol.id], only_unknown=True) is None
    library.apply_batch([first], clear=[carol.id])
    library.apply_batch([first], state="excluded")
    assert {row.asset.sha256 for row in library.snapshot_data()[1]} == {second}
    restored = {row.asset.sha256: row for row in library.snapshot_data(include_excluded=True)[1]}
    assert carol.id not in restored[first].reviewed_scope
    assert carol.id not in restored[first].annotations
    assert library.object_path(first).is_file()


def test_dataset_browsing_combines_sources_and_confirmed_tags(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    source = image_file(tmp_path / "band.png")
    legacy = library.import_file(
        source, source_kind="legacy_cache", provenance='{"dataset":"band","folder":"pair"}'
    ).asset.sha256
    library.import_file(source, source_kind="legacy_dataset", provenance='{"dataset":"band"}')
    native = library.import_file(image_file(tmp_path / "native.png", "blue")).asset.sha256
    library.import_file(
        image_file(tmp_path / "bad-provenance.png", "green"), provenance='{"dataset":"band"'
    )
    library.import_file(
        image_file(tmp_path / "numeric-provenance.png", "white"), provenance='{"dataset":27}'
    )
    absent = library.import_file(
        image_file(tmp_path / "other.png", "yellow"), provenance='{"dataset":"source-only"}'
    ).asset.sha256
    foreign = library.get_or_create_tag("character", "mygo_pilot", "Alice")
    native_tag = library.get_or_create_tag("character", "band", "Bob")
    library.get_or_create_tag("collection", "collection-only", "Favorite")
    library.get_or_create_tag("collection", "", "Global")
    library.apply_batch([legacy], present=[foreign.id], state="review")
    library.apply_batch([native], present=[native_tag.id])
    library.apply_batch([absent], absent=[native_tag.id])

    assert library.list_datasets() == ["band", "collection-only", "mygo_pilot", "source-only"]
    assert library.dataset_tag_ids() == {"band": {foreign.id}}
    assert {asset.sha256 for asset in library.list_assets(dataset="band")} == {legacy, native}
    assert [asset.sha256 for asset in library.list_assets(dataset="mygo_pilot")] == [legacy]
    assert [asset.sha256 for asset in library.list_assets(dataset="source-only")] == [absent]
    assert [
        asset.sha256
        for asset in library.list_assets(
            dataset="band", tag_ids=[foreign.id], state="review", source_kind="legacy_cache"
        )
    ] == [legacy]
    assert library.list_assets(dataset="band' OR 1=1 --") == []


def test_output_tag_counts_and_results_follow_the_selected_dataset(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    local = library.get_or_create_tag("character", "east", "Local")
    linked = library.get_or_create_tag("character", "special", "Linked")
    other = library.get_or_create_tag("character", "west", "Other")

    reference = library.import_file(
        image_file(tmp_path / "reference.png", "white"), provenance='{"dataset":"east"}'
    ).asset.sha256
    library.apply_batch((reference,), present=(linked.id,))

    def queue_image(color: str, scores: dict[int, float], provenance: str = "") -> str:
        sha = library.import_file(
            image_file(tmp_path / f"{color}.png", color), provenance=provenance
        ).asset.sha256
        library.record_suggestions(
            sha, model_version="m1", threshold_version="t1", scores=scores, to_output=True
        )
        return sha

    mixed = queue_image("red", {local.id: 0.9, other.id: 0.8})
    associated = queue_image("blue", {linked.id: 0.9})
    sourced = queue_image("green", {other.id: 0.9}, '{"dataset":"east"}')
    elsewhere = queue_image("yellow", {other.id: 0.9})
    unknown = queue_image("orange", {}, '{"dataset":"east"}')

    assert library.output_counts(dataset="east") == (3, 1, {local.id: 1, linked.id: 1})
    assert library.output_counts(dataset="west") == (3, 0, {other.id: 3})
    assert library.output_counts() == (5, 1, {local.id: 1, linked.id: 1, other.id: 3})
    assert {asset.sha256 for asset in library.list_assets(dataset="east", output_view="all")} == {
        mixed,
        associated,
        unknown,
    }
    assert {asset.sha256 for asset in library.list_assets(output_view="all")} == {
        mixed,
        associated,
        sourced,
        elsewhere,
        unknown,
    }
    assert library.list_assets(dataset="east", output_view=other.id) == []
    assert [
        asset.sha256 for asset in library.list_assets(dataset="east", output_view=linked.id)
    ] == [associated]
    assert [asset.sha256 for asset in library.list_assets(output_view="untagged")] == [unknown]
    assert library.output_counts(tag_group="east") == (1, 0, {local.id: 1})
    assert [asset.sha256 for asset in library.list_assets(tag_group="east", output_view="all")] == [
        mixed
    ]


def test_tag_groups_move_merge_and_preserve_legacy_ids(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    first = library.import_file(image_file(tmp_path / "first.png")).asset.sha256
    second = library.import_file(image_file(tmp_path / "second.png", "blue")).asset.sha256
    old = library.get_or_create_tag("character", "east", "Alice")
    current = library.get_or_create_tag("character", "west", "Alice")
    another = library.get_or_create_tag("character", "east", "Bob")
    library.add_alias(old.id, "Alicia")
    library.apply_batch((first,), present=(old.id,), absent=(current.id,))
    library.record_suggestions(
        second, model_version="v", threshold_version="t", scores={old.id: 0.9}
    )
    suggestion = library.get_suggestions(second)[0].suggestions[0]
    assert library.create_tag_group(" New ") == "new"
    with pytest.raises(ValueError, match="已在"):
        library.get_or_create_tag("character", "new", " ALICE ", require_unique_name=True)
    assert library.move_tags_to_group((old.id, another.id), "west") == {
        old.id: current.id,
        another.id: another.id,
    }
    assert library.get_annotations(first) == {current.id: "present"}
    assert library.get_or_create_tag("character", "east", "Alicia").id == current.id
    assert library.get_or_create_tag("character", "east", "Bob").id == another.id
    assert library.get_tag(old.id).active is False
    assert old.id in library.prediction_tag_ids()
    assert library.get_suggestions(second)[0].suggestions[0].tag_id == current.id
    library.review_suggestion(suggestion.id, True)
    assert library.get_annotations(second) == {current.id: "present"}
    assert library.move_tags_to_group((current.id,), "east") == {current.id: current.id}
    assert [tag.id for tag in library.list_tags(namespace="east")] == [current.id]
    assert Library(library.root).list_tag_groups() == ["east", "new", "west"]
    assert library.integrity_check().ok


def test_delete_tag_removes_image_bindings_but_preserves_model_history(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    first = library.import_file(image_file(tmp_path / "first.png")).asset.sha256
    second = library.import_file(image_file(tmp_path / "second.png", "blue")).asset.sha256
    third = library.import_file(image_file(tmp_path / "third.png", "green")).asset.sha256
    archived = library.get_or_create_tag("character", "east", "Alice")
    deleted = library.get_or_create_tag("character", "west", "Alice")
    retained = library.get_or_create_tag("character", "west", "Bob")
    library.add_alias(deleted.id, "Alicia")
    library.move_tags_to_group((archived.id,), "west")
    library.apply_batch((first,), present=(retained.id,), absent=(deleted.id,))
    library.apply_batch((third,), present=(deleted.id,))
    removed = library.apply_batch((third,), clear=(deleted.id,))
    assert removed is not None
    run = library.record_suggestions(
        second,
        model_version="v",
        threshold_version="t",
        scores={archived.id: 0.95},
        to_output=True,
    )
    suggestion = library.get_suggestions(second)[0].suggestions[0]
    assert suggestion.tag_id == deleted.id
    assert library.get_tag_records(second, include_model_output=True)[deleted.id].value == "present"
    revision = library.get_asset(first).revision

    assert library.delete_tag(deleted.id) == 1

    assert library.get_asset(first).revision == revision + 1
    assert library.get_annotations(first) == {retained.id: "present"}
    assert library.get_tag_records(second, include_model_output=True) == {}
    assert [tag.id for tag in library.list_tags()] == [retained.id]
    assert library.prediction_tag_ids() == {retained.id}
    assert library.get_suggestions(second)[0].id == run
    assert not library.get_suggestions(second)[0].suggestions
    assert [a.sha256 for a in library.list_assets(output_view="untagged")] == [second]
    with pytest.raises(ValueError, match="Unknown tag ID"):
        library.review_suggestion(suggestion.id, True)
    with pytest.raises(ValueError, match="Unknown tag ID"):
        library.set_tag_active(deleted.id, True)
    with pytest.raises(ValueError, match="标签已删除"):
        library.apply_batch((first,), present=(deleted.id,))
    with pytest.raises(ValueError, match="标签已删除"):
        library.apply_batch((first,), present=(archived.id,))
    with pytest.raises(ValueError, match="Asset changed"):
        library.undo_batch(removed)
    with connect(library.db_path) as connection:
        assert (
            connection.execute(
                "SELECT tag_id FROM suggestions WHERE id = ?", (suggestion.id,)
            ).fetchone()[0]
            == archived.id
        )

    # An inference job can finish with scores from before the deletion.
    library.record_suggestions(
        second,
        model_version="v",
        threshold_version="t",
        scores={archived.id: 0.95, retained.id: 0.8},
        to_output=True,
    )
    assert set(library.get_tag_records(second, include_model_output=True)) == {retained.id}
    fresh = library.get_or_create_tag("character", "west", "Alice", require_unique_name=True)
    assert fresh.id > deleted.id
    assert library.get_or_create_tag("character", "east", "Alice").id != deleted.id
    assert library.get_or_create_tag("character", "west", "Alicia").id != deleted.id
    assert library.integrity_check().ok


def test_delete_last_tag_keeps_group_and_protects_outoftag(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    tag = library.get_or_create_tag("collection", "west", "Only Tag")
    reserved = library.get_or_create_tag("character", "", "OUTOFTAG")

    assert library.delete_tag(tag.id) == 0
    assert "west" in library.list_tag_groups()
    with pytest.raises(ValueError, match="OUTOFTAG"):
        library.delete_tag(reserved.id)


def test_output_tags_follow_predictions_until_reviewed_and_can_be_cleared(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    sha = library.import_file(image_file(tmp_path / "a.png")).asset.sha256
    first, second, manual = (
        library.get_or_create_tag("character", "band", name).id for name in ("A", "B", "C")
    )
    library.apply_batch((sha,), absent=(manual,))

    def publish(scores: dict[int, float], *, status: str = "ready", model: str = "m1") -> None:
        library.record_suggestions(
            sha,
            model_version=model,
            threshold_version="t1",
            scores=scores,
            status=status,
            to_output=True,
        )

    publish({first: 0.03, second: 0.25}, status="review")
    assert [a.sha256 for a in library.list_assets(output_view="all")] == [sha]
    assert library.list_assets(output_view="tagged") == []
    publish({first: 0.95, second: 0.88, manual: 0.99})
    assert library.output_counts() == (1, 0, {first: 1, second: 1})
    assert library.get_annotations(sha) == {manual: "absent"}
    _, rows = library.snapshot_data()
    assert rows[0].annotations == {manual: "absent"}
    publish({second: 0.66}, model="m2")
    assert library.output_counts()[2] == {second: 1}
    publish({first: 0.95, second: 0.88, manual: 0.99})
    library.apply_batch((sha,), present=(manual,), replace_present=True)
    assert library.output_counts()[2] == {manual: 1}
    publish({first: 0.92}, model="m3")
    assert library.output_counts()[2] == {manual: 1}

    cleared = library.apply_batch((sha,), replace_present=True)
    assert cleared is not None
    assert library.get_tag_records(sha, include_model_output=True) == {}
    publish({second: 0.9}, model="m4")
    assert [a.sha256 for a in library.list_assets(output_view="untagged")] == [sha]
    library.undo_batch(cleared)
    assert library.output_counts()[2] == {manual: 1}
    library.apply_batch((sha,), replace_present=True)
    assert library.dismiss_output([sha]) == 1
    assert library.list_assets(output_view="all") == []
    # Re-running inference on a cleared & dismissed image re-admits it with fresh model tags.
    publish({second: 0.9}, model="m5")
    assert library.output_counts() == (1, 0, {second: 1})


def test_previous_output_migration_applies_only_unedited_threshold_hits(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    model_tag = library.get_or_create_tag("character", "band", "Model").id
    user_tag = library.get_or_create_tag("character", "band", "User").id
    ready, weak, corrected, dismissed = (
        library.import_file(image_file(tmp_path / f"{color}.png", color)).asset.sha256
        for color in ("red", "blue", "green", "yellow")
    )
    library.apply_batch((corrected,), present=(user_tag,))
    for sha in (ready, weak, corrected, dismissed):
        library.record_suggestions(
            sha,
            model_version="prior",
            threshold_version="t1",
            scores={model_tag: 0.02 if sha == weak else 0.95},
            status="review" if sha == weak else "ready",
            to_output=True,
        )
    library.dismiss_output((dismissed,))
    with connect(library.db_path) as db:
        db.execute("DELETE FROM asset_tags WHERE source = 'model_output'")
        db.execute("ALTER TABLE workflow_output DROP COLUMN tags_edited")
        db.execute("PRAGMA user_version = 5")

    reopened = Library(library.root)
    assert reopened.output_counts() == (3, 1, {user_tag: 1, model_tag: 1})
    assert reopened.get_annotations(corrected) == {user_tag: "present"}
    assigned = reopened.get_tag_records(ready, include_model_output=True)
    assert assigned[model_tag].source == "model_output"
    assert reopened.get_tag_records(dismissed, include_model_output=True) == {}


def test_legacy_folder_filter_matches_one_source_record(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    first = library.import_file(
        image_file(tmp_path / "first.png"), provenance='{"dataset":"band","folder":"双人"}'
    ).asset.sha256
    second_path = image_file(tmp_path / "second.png", "blue")
    second = library.import_file(
        second_path, provenance='{"dataset":"band","folder":"单人"}'
    ).asset.sha256
    library.import_file(second_path, provenance='{"dataset":"other","folder":"双人"}')
    library.import_file(
        image_file(tmp_path / "bad.png", "yellow"), provenance='{"dataset":"band","folder":8}'
    )
    library.import_file(image_file(tmp_path / "invalid.png", "green"), provenance="{")
    label = library.get_or_create_tag("character", "band", "Alice")
    library.apply_batch([first, second], present=[label.id])

    assert library.legacy_folders("band") == ["单人", "双人"]
    assert library.legacy_folders("other") == ["双人"]
    assert [
        asset.sha256
        for asset in library.list_assets(dataset="band", legacy_folder="双人", tag_ids=[label.id])
    ] == [first]
    assert [
        asset.sha256 for asset in library.list_assets(dataset="other", legacy_folder="双人")
    ] == [second]
    assert library.list_assets(dataset="band", legacy_folder="双人' OR 1=1 --") == []
    with pytest.raises(ValueError, match="requires a dataset"):
        library.list_assets(legacy_folder="双人")


def test_contextual_tag_counts_and_exact_single_tag_cover_all_scopes(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    alice = library.get_or_create_tag("character", "story", "Alice").id
    bob = library.get_or_create_tag("character", "story", "Bob").id
    foreign = library.get_or_create_tag("collection", "elsewhere", "Favorite").id
    assets = []
    for index, color in enumerate(("red", "blue", "green", "white", "yellow")):
        asset = library.import_file(
            image_file(tmp_path / f"{index}.png", color),
            source_kind="legacy_cache",
            provenance='{"dataset":"legacy","folder":"cast"}',
        ).asset
        assets.append(asset.sha256)
    only_alice, pair, foreign_pair, only_bob, untagged = assets
    library.apply_batch(
        [only_alice], present=[alice], absent=[bob], rating="sfw", group_id="g", state="review"
    )
    library.apply_batch([pair], present=[alice, bob], rating="sfw", state="review")
    library.apply_batch([foreign_pair], present=[alice, foreign], rating="sfw", state="review")
    library.apply_batch([only_bob], present=[bob], rating="nsfw", state="archived")
    assert library.tag_counts(dataset="legacy") == {alice: 3, bob: 2, foreign: 1}
    assert library.tag_counts(dataset="legacy", tag_ids=[alice, bob]) == {alice: 1, bob: 1}
    assert library.tag_counts(dataset="legacy", tag_ids=[alice, bob], match_all=False) == {
        alice: 3,
        bob: 2,
        foreign: 1,
    }
    assert library.tag_counts(
        dataset="legacy",
        legacy_folder="cast",
        state="review",
        rating="sfw",
        group_id="g",
        source_kind="legacy_cache",
        source_query="0.png",
        tag_ids=[alice],
    ) == {alice: 1}
    assert library.tag_counts(dataset="missing") == {}
    assert [
        asset.sha256
        for asset in library.list_assets(
            dataset="legacy", tag_ids=[alice], exact_single_tag=True, match_all=False
        )
    ] == [only_alice]
    assert library.tag_counts(dataset="legacy", tag_ids=[alice], exact_single_tag=True) == {
        alice: 1
    }
    assert library.list_assets(tag_ids=[alice], limit=1)
    assert library.tag_counts(tag_ids=[alice]) == {alice: 3, bob: 1, foreign: 1}
    with pytest.raises(ValueError, match="one selected tag"):
        library.list_assets(exact_single_tag=True)
    with pytest.raises(ValueError, match="one selected tag"):
        library.tag_counts(tag_ids=[alice, bob], exact_single_tag=True)
    assert library.get_annotations(untagged) == {}


def test_alias_stability_and_atomic_undo(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    first = library.import_file(image_file(tmp_path / "a.png")).asset
    second = library.import_file(image_file(tmp_path / "b.png", "blue")).asset
    tag = library.get_or_create_tag("character", "a", "Café")
    other_tag = library.get_or_create_tag("character", "b", "Café")
    library.add_alias(tag.id, "Cafe")
    renamed = library.rename_tag(tag.id, "New name")
    assert renamed.id == tag.id
    assert library.get_or_create_tag("character", "a", "CAFE\u0301") == renamed
    assert library.list_tags(query="cafe") == [renamed]
    assert other_tag.id != tag.id
    conflict = library.get_or_create_tag("character", "a", "Other")
    with pytest.raises(ValueError, match="already in use"):
        library.add_alias(conflict.id, "Cafe")

    batch = library.apply_batch([first.sha256, second.sha256], present=[tag.id], rating="sfw")
    assert batch is not None
    with pytest.raises(ValueError, match="changed since"):
        library.apply_batch(
            [first.sha256], rating="nsfw", expected_revisions={first.sha256: first.revision}
        )
    later = library.apply_batch([second.sha256], rating="nsfw")
    assert later is not None
    with pytest.raises(ValueError, match="changed after"):
        library.undo_batch(batch)
    assert library.get_annotations(first.sha256) == {tag.id: "present"}
    restored = Library(library.root)
    assert restored.latest_batch_id(source="manual") == later
    restored.undo_batch(later)
    restored.undo_batch(batch)
    assert restored.get_annotations(first.sha256) == {}
    assert restored.get_annotations(second.sha256) == {}
    assert restored.get_asset(first.sha256).rating == "sfw"
    assert restored.latest_batch_id() is None


def test_rating_default_migrates_unrated_assets_and_keeps_undo(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    prior = library.import_file(image_file(tmp_path / "prior.png")).asset.sha256
    tagged = library.import_file(image_file(tmp_path / "tagged.png", "blue")).asset.sha256
    with connect(library.db_path) as db:
        db.execute("UPDATE assets SET rating = 'unknown'")
        db.execute("PRAGMA user_version = 3")
    tag = library.get_or_create_tag("character", "band", "Alice")
    prior_batch = library.apply_batch((prior,), present=(tag.id,))
    rating_batch = library.apply_batch((tagged,), rating="nsfw")
    assert prior_batch is not None and rating_batch is not None

    reopened = Library(library.root)
    assert reopened.get_asset(prior).rating == "sfw"
    assert reopened.get_asset(tagged).rating == "nsfw"
    assert [asset.sha256 for asset in reopened.list_assets(rating="sfw")] == [prior]
    reopened.undo_batch(prior_batch)
    reopened.undo_batch(rating_batch)
    assert reopened.get_annotations(prior) == {}
    assert reopened.get_asset(tagged).rating == "sfw"


def test_suggestions_require_confirmation(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    digest = library.import_file(image_file(tmp_path / "a.png")).asset.sha256
    a = library.get_or_create_tag("character", "stories", "Alice")
    b = library.get_or_create_tag("character", "stories", "Bob")
    scores = {a.id: 0.95, b.id: 0.7}
    run = library.record_suggestions(
        digest, model_version="m1", threshold_version="t1", scores=scores
    )
    assert (
        library.record_suggestions(
            digest, model_version="m1", threshold_version="t1", scores=scores
        )
        == run
    )
    assert library.get_annotations(digest) == {}
    first, second = library.get_suggestions(digest)[0].suggestions
    with pytest.raises(ValueError, match="changed since"):
        library.review_suggestion(first.id, True, expected_revision=1)
    rejected = library.review_suggestion(second.id, False)
    accepted = library.review_suggestion(first.id, True)
    assert library.get_annotations(digest) == {a.id: "present"}
    assert [item.decision for item in library.get_suggestions(digest)[0].suggestions] == [
        "accepted",
        "rejected",
    ]
    assert rejected is not None and accepted is not None
    library.undo_batch(accepted)
    library.undo_batch(rejected)
    assert library.get_annotations(digest) == {}
    assert all(
        item.decision == "pending" for item in library.get_suggestions(digest)[0].suggestions
    )
    library.record_suggestions(
        digest, model_version="m1", threshold_version="t2", scores={}, status="review"
    )
    assert library.get_suggestions(digest)[0].status == "review"


def test_band_consolidation_preserves_tag_ids_output_and_history(tmp_path: Path) -> None:
    root = tmp_path / "library"
    library = Library(root)
    asset = library.import_file(
        image_file(tmp_path / "band.png"),
        source_kind="legacy_dataset",
        provenance='{"dataset": "girls_band_cry", "folder": "ninahina"}',
    ).asset
    anon = library.get_or_create_tag("character", "mygo_pilot", "千早爱音")
    duplicate = library.get_or_create_tag("character", "mygo", "千早爱音")
    library.set_tag_active(duplicate.id, False)
    nina = library.get_or_create_tag("character", "girls_band_cry", "井芹仁菜")
    library.add_alias(anon.id, "愛音")
    library.add_alias(nina.id, "Nina")
    library.add_alias(nina.id, "千早爱音")  # An exact name is preferred after consolidation.
    batch = library.apply_batch((asset.sha256,), present=(anon.id,), absent=(nina.id,))
    library.record_suggestions(
        asset.sha256,
        model_version="prior",
        threshold_version="v1",
        scores={nina.id: 0.8},
        to_output=True,
    )
    suggestions = library.get_suggestions(asset.sha256)
    with connect(library.db_path) as db:
        db.execute("PRAGMA user_version = 4")

    migrated = Library(root)
    assert migrated.list_datasets() == ["band"]
    assert {tag.id for tag in migrated.list_tags(namespace="band")} == {anon.id, nina.id}
    assert migrated.get_or_create_tag("character", "band", "千早爱音").id == anon.id
    assert migrated.get_or_create_tag("character", "band", "愛音").id == anon.id
    assert migrated.get_or_create_tag("character", "band", "Nina").id == nina.id
    assert not migrated.get_tag(duplicate.id).active
    assert migrated.get_annotations(asset.sha256) == {anon.id: "present", nina.id: "absent"}
    assert migrated.get_suggestions(asset.sha256) == suggestions
    assert migrated.legacy_folders("band") == ["ninahina"]
    migrated.undo_batch(batch)
    assert migrated.get_annotations(asset.sha256) == {}
    assert migrated.integrity_check().ok


def test_migration_replay_preserves_clears_and_undo(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    first = library.import_file(image_file(tmp_path / "first.png")).asset.sha256
    second = library.import_file(image_file(tmp_path / "second.png", "blue")).asset.sha256
    alice = library.get_or_create_tag("character", "story", "Alice").id
    bob = library.get_or_create_tag("character", "story", "Bob").id

    for sha256 in (first, second):
        imported = library.apply_batch(
            (sha256,), present=(alice,), only_unknown=True, source="legacy_confirmed"
        )
    assert imported is not None
    library.undo_batch(imported)
    library.apply_batch((first,), clear=(alice,))

    reopened = Library(library.root)
    reopened.apply_batch(
        (first, second), present=(alice, bob), only_unknown=True, source="legacy_confirmed"
    )
    assert reopened.get_annotations(first) == {bob: "present"}
    assert reopened.get_annotations(second) == {bob: "present"}
    reopened.apply_batch((first,), present=(alice,))
    assert reopened.get_annotations(first) == {alice: "present", bob: "present"}


def test_backup_restore_and_reimport_corrupt_object(tmp_path: Path) -> None:
    library = Library(tmp_path / "library")
    source = image_file(tmp_path / "a.png")
    asset = library.import_file(source).asset
    managed = library.object_path(asset.sha256)
    managed.write_bytes(b"corrupt")
    assert library.integrity_check().corrupt == (asset.sha256,)
    failed_destination = tmp_path / "failed-copy"
    with pytest.raises(ValueError, match="damaged object"):
        library.backup(failed_destination)
    assert not failed_destination.exists()

    assert not library.import_file(source).created
    assert managed.read_bytes() == source.read_bytes()
    restored = Library(library.backup(tmp_path / "copy"))
    assert library.catalog_id == restored.catalog_id == str(UUID(library.catalog_id))
    assert restored.object_path(asset.sha256).read_bytes() == source.read_bytes()
    assert restored.integrity_check().ok
