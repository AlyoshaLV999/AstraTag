"""Exercise the archive workflow through the visible dataset and tag controls."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QItemSelectionModel, QMimeData, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QContextMenuEvent, QDragEnterEvent, QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog, QMenu, QMessageBox, QToolButton

from astratag.core.image_files import sha256_file
from astratag.gui.library import OUTPUT_SOURCE, LibraryPage
from astratag.library import Library
from astratag.library.models import PENDING_REVIEW_GROUP
from astratag.library.original_import import register_original_dataset
from tests.test_library_gui import _image, _item_hashes, _wait


@pytest.fixture
def workspace(tmp_path: Path) -> Iterator[tuple[Library, LibraryPage]]:
    """Exercise the window using a temporary catalog and the offscreen Qt platform."""
    app = QApplication.instance() or QApplication([])
    library = Library(tmp_path / "library")
    destination = tmp_path / "f-datasets"
    destination.mkdir()
    page = LibraryPage(library, project_root=tmp_path, archive_root=destination)
    _wait(lambda: not page.busy)
    yield library, page
    page.prepare_close()
    _wait(lambda: not page.busy)
    page.deleteLater()
    app.processEvents()


def _import(
    library: Library, path: Path, color: str, dataset: str, *, folder: str = "legacy"
) -> str:
    return library.import_file(
        _image(path, color),
        source_kind="legacy_dataset",
        provenance=json.dumps({"dataset": dataset, "folder": folder}),
    ).asset.sha256


def _show(page: LibraryPage) -> None:
    page.resize(1280, 850)
    page.show()
    page.refresh_button.click()
    _wait(lambda: page.isVisible() and not page.busy)


def test_archive_lists_owned_group_tags_and_filters_multiple_labels(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    """Separate tag ownership from file provenance while sharing tagged images."""
    library, page = workspace
    primary = library.get_or_create_tag("character", "band", "Alice")
    secondary = library.get_or_create_tag("character", "band", "Bob")
    foreign = library.get_or_create_tag("character", "zzz", "Evelyn")
    both = _import(library, tmp_path / "both.png", "red", "band")
    one = _import(library, tmp_path / "one.png", "green", "band")
    elsewhere = _import(library, tmp_path / "elsewhere.png", "blue", "band")
    _import(library, tmp_path / "unlabeled.png", "purple", "band")
    library.apply_batch((both,), present=(primary.id, secondary.id, foreign.id))
    library.apply_batch((elsewhere,), present=(foreign.id,))
    library.apply_batch((one,), present=(primary.id,))

    _show(page)
    dataset_button = page.tags_panel._dataset_buttons["band"]
    assert dataset_button.isVisible()
    dataset_button.click()
    _wait(lambda: not page.busy and set(_item_hashes(page)) == {both, one})
    assert elsewhere not in _item_hashes(page)
    assert set(page.tags_panel.tag_buttons) == {primary.id, secondary.id}
    for tag_id in (primary.id, secondary.id):
        button = page.tags_panel.tag_buttons[tag_id]
        assert button.isVisible()
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        QTest.mouseDClick(button, Qt.MouseButton.LeftButton)
    _wait(lambda: not page.busy and _item_hashes(page) == [both])
    assert set(page.tags_panel.filter_ids) == {primary.id, secondary.id}

    page.match_mode.setCurrentIndex(page.match_mode.findData(False))
    _wait(lambda: not page.busy and set(_item_hashes(page)) == {both, one})
    page.tags_panel._dataset_buttons["zzz"].click()
    _wait(lambda: not page.busy and set(_item_hashes(page)) == {both, elsewhere})
    assert set(page.tags_panel.tag_buttons) == {foreign.id}


def test_exact_tags_counts_and_last_selected_tag_strip(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    library, page = workspace
    primary = library.get_or_create_tag("character", "zzz", "耀嘉音")
    secondary = library.get_or_create_tag("character", "hsr", "知更鸟")
    added = library.get_or_create_tag("character", "zzz", "伊芙琳")
    first = _import(library, tmp_path / "first.png", "red", "zzz")
    shared = _import(library, tmp_path / "shared.png", "green", "zzz")
    last = _import(library, tmp_path / "last.png", "blue", "hsr")
    library.apply_batch((first, shared), present=(primary.id,))
    library.apply_batch((shared, last), present=(secondary.id,))
    library.apply_batch((first,), absent=(secondary.id,))
    _show(page)

    buttons = page.tags_panel.tag_buttons
    assert buttons[secondary.id].text().endswith("(2)")
    QTest.mouseDClick(buttons[primary.id], Qt.MouseButton.LeftButton)
    _wait(lambda: not page.busy and set(_item_hashes(page)) == {first, shared})
    assert buttons[secondary.id].text().endswith("(1)")
    QTest.mouseClick(
        buttons[primary.id], Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier
    )
    _wait(lambda: not page.busy and _item_hashes(page) == [first])
    assert buttons[secondary.id].text().endswith("(0)")

    page.tags_panel.select_filter_tags(())
    _wait(lambda: not page.busy and len(_item_hashes(page)) == 3)
    for sha in (first, last):
        item = page.grid.item(_item_hashes(page).index(sha))
        page.grid.scrollToItem(item)
        QTest.mouseClick(
            page.grid.viewport(),
            Qt.MouseButton.LeftButton,
            pos=page.grid.visualItemRect(item).center(),
        )
    assert page.current_image_tags.title.toolTip() == "last.png"

    def chip(tag_id: int) -> QToolButton | None:
        return next(
            (
                button
                for button in page.current_image_tags.findChildren(QToolButton)
                if button.isVisible() and button.property("tag_id") == tag_id
            ),
            None,
        )

    _wait(lambda: chip(secondary.id) is not None)
    assert chip(primary.id) is None
    page.tags_panel._tab_group.button(1).click()
    page.tags_panel.tag_buttons[added.id].click()
    page.apply_target_button.click()
    _wait(lambda: not page.busy and chip(added.id) is not None)
    remove = chip(secondary.id)
    assert remove is not None
    remove.click()
    _wait(lambda: not page.busy and chip(secondary.id) is None)
    assert library.get_annotations(last) == {added.id: "present"}
    assert library.get_annotations(shared)[secondary.id] == "present"
    assert library.get_annotations(first)[secondary.id] == "absent"


def test_output_archives_all_retained_tags_and_leaves_cleared_input_files(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    library, page = workspace
    tag = library.get_or_create_tag("character", "hsr", "March")
    input_root = tmp_path / "input"
    input_root.mkdir()
    paths = tuple(
        input_root / f"{color}.png" for color in ("red", "green", "blue", "white", "purple")
    )
    shas = [
        library.import_file(_image(path, path.stem), source_kind="workflow_input").asset.sha256
        for path in paths
    ]
    first, irrelevant, dismissed, cleared, weak = shas
    for sha in shas:
        library.record_suggestions(
            sha,
            model_version="v1",
            threshold_version="t1",
            scores={tag.id: 0.02 if sha == weak else 0.9},
            status="review" if sha == weak else "ready",
            to_output=True,
        )
    _show(page)
    assert page.source_filter.itemText(page.source_filter.findData(OUTPUT_SOURCE)) == "Output"
    page.source_filter.setCurrentIndex(page.source_filter.findData(OUTPUT_SOURCE))
    _wait(lambda: not page.busy and set(_item_hashes(page)) == set(shas[:4]))
    assert list(page.tags_panel.tag_buttons) == [tag.id]
    assert page.tags_panel.tag_buttons[tag.id].text() == "March (4)"
    page.tags_panel._dataset_buttons["hsr"].click()
    _wait(lambda: not page.busy and set(_item_hashes(page)) == set(shas[:4]))
    page.tags_panel.tag_buttons[tag.id].click()
    _wait(lambda: not page.busy and set(_item_hashes(page)) == set(shas[:4]))
    page.grid.setCurrentRow(_item_hashes(page).index(cleared))
    assert page.clear_output_tags_button.isEnabled()
    assert page.clear_output_tags_button.text() == "清除标签"
    page.clear_output_tags_button.click()
    _wait(lambda: not page.busy and set(_item_hashes(page)) == {first, irrelevant, dismissed})
    assert paths[3].is_file()
    assert library.get_tag_records(cleared, include_model_output=True) == {}
    assert page.tags_panel.tag_buttons[tag.id].text() == "March (3)"

    page.grid.setCurrentRow(_item_hashes(page).index(irrelevant))
    page.out_of_tag_button.click()
    _wait(lambda: not page.busy and set(_item_hashes(page)) == {first, dismissed})
    out = next(item for item in library.list_tags() if item.name == "OUTOFTAG")
    assert library.get_annotations(irrelevant) == {out.id: "present"}
    page.grid.setCurrentRow(
        _item_hashes(page).index(dismissed), QItemSelectionModel.SelectionFlag.ClearAndSelect
    )
    assert page._selected_shas() == (dismissed,)
    page.clear_output_tags_button.click()
    _wait(lambda: not page.busy and _item_hashes(page) == [first])
    assert library.get_annotations(dismissed) == {}
    assert library.get_annotations(first) == {}

    page.tags_panel.select_filter_group(None)
    _wait(lambda: not page.busy and set(_item_hashes(page)) == {first, irrelevant})
    page.grid.clearSelection()
    assert page.archive_output_button.text() == "归档当前结果"
    page.archive_output_button.click()
    _wait(lambda: not page.busy and _item_hashes(page) == [])
    assert library.get_asset(first).state == "archived"
    archived_out_path = tmp_path / "datasets" / "OUTOFTAG" / f"{paths[1].stem}.webp"
    assert archived_out_path.is_file()
    compact_out_sha = sha256_file(archived_out_path)
    assert library.get_asset(compact_out_sha).state == "archived"
    assert library.get_asset(irrelevant).state == "excluded"
    assert library.get_annotations(first) == {tag.id: "present"}
    assert {a.sha256 for a in library.list_assets(output_view="all")} == {weak}
    assert {a.sha256 for a in library.list_assets(output_view="untagged")} == {weak}
    assert not paths[0].exists() and not paths[1].exists()
    assert all(path.is_file() for path in paths[2:])
    assert sha256_file(tmp_path / "f-datasets" / "hsr" / paths[0].name) == first
    assert not (tmp_path / "f-datasets" / "OUTOFTAG").exists()
    assert not library.object_path(irrelevant).exists()
    assert [asset.sha256 for asset in library.training_assets("OUTOFTAG")] == [compact_out_sha]
    _, training = library.snapshot_data(training_only=True)
    assert {item.asset.sha256: item.annotations for item in training} == {
        first: {tag.id: "present", out.id: "absent"},
        compact_out_sha: {tag.id: "absent", out.id: "present"},
    }


def test_output_target_clicks_append_or_replace_current_tags(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    library, page = workspace
    a, b, c = [library.get_or_create_tag("character", "band", name) for name in ("A", "B", "C")]
    assets = [
        library.import_file(_image(tmp_path / f"{color}.png", color)).asset
        for color in ("blue", "red")
    ]
    for asset in assets:
        library.record_suggestions(
            asset.sha256,
            model_version="m1",
            threshold_version="t1",
            scores={a.id: 0.94, b.id: 0.91},
            to_output=True,
        )
    _show(page)
    page.source_filter.setCurrentIndex(page.source_filter.findData(OUTPUT_SOURCE))
    _wait(lambda: not page.busy and len(_item_hashes(page)) == 2)
    page.tags_panel._dataset_buttons["band"].click()
    _wait(lambda: not page.busy and len(_item_hashes(page)) == 2)
    page.grid.selectAll()
    assert len(page._selected_shas()) == 2

    def current_tags() -> set[int]:
        return {
            button.property("tag_id")
            for button in page.current_image_tags.findChildren(QToolButton)
            if button.isVisible()
        }

    _wait(lambda: current_tags() == {a.id, b.id})
    assert set(page.tags_panel.tag_buttons) == {a.id, b.id}
    page.tags_panel._tab_group.button(1).click()
    page.tags_panel.tag_buttons[c.id].click()
    assert current_tags() == {a.id, b.id}
    assert page.tags_panel.target_tag == c
    QTest.mouseClick(
        page.tags_panel.tag_buttons[c.id],
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.ControlModifier,
    )
    assert current_tags() == {a.id, b.id}
    QTest.mouseClick(
        page.tags_panel.tag_buttons[c.id],
        Qt.MouseButton.MiddleButton,
    )
    _wait(lambda: not page.busy and current_tags() == {a.id, b.id, c.id})
    assert page.tags_panel.tag_buttons[c.id].text() == "C (2)"
    QTest.mouseDClick(page.tags_panel.tag_buttons[b.id], Qt.MouseButton.LeftButton)
    _wait(lambda: not page.busy and current_tags() == {b.id})
    page.tags_panel._tab_group.button(0).click()
    assert {key: button.text() for key, button in page.tags_panel.tag_buttons.items()} == {
        b.id: "B (2)"
    }
    assert all(library.get_annotations(asset.sha256) == {b.id: "present"} for asset in assets)


def test_confirm_and_advance_archives_only_current_output(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    library, page = workspace
    tag = library.get_or_create_tag("character", "zzz", "Evelyn")
    input_root = tmp_path / "input"
    input_root.mkdir()
    paths = tuple(_image(input_root / f"{color}.png", color) for color in ("red", "blue"))
    shas = tuple(
        library.import_file(path, source_kind="workflow_input").asset.sha256 for path in paths
    )
    library.apply_batch(shas, present=(tag.id,))
    for sha in shas:
        library.record_suggestions(
            sha,
            model_version="v1",
            threshold_version="t1",
            scores={},
            to_output=True,
        )
    _show(page)
    page.source_filter.setCurrentIndex(page.source_filter.findData(OUTPUT_SOURCE))
    _wait(lambda: not page.busy and set(_item_hashes(page)) == set(shas))
    page.grid.setCurrentRow(_item_hashes(page).index(shas[0]))
    page.save_current(archive=True)
    _wait(lambda: not page.busy and _item_hashes(page) == [shas[1]])
    assert library.get_asset(shas[0]).state == "archived"
    assert not paths[0].exists() and paths[1].is_file()


def test_group_switch_scopes_confirmed_and_output_tag_rows(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    library, page = workspace
    march = library.get_or_create_tag("character", "hsr", "March")
    unpredicted = library.get_or_create_tag("character", "hsr", "Robin")
    evelyn = library.get_or_create_tag("character", "zzz", "Evelyn")
    chars = (march, evelyn)
    hashes = [
        library.import_file(_image(tmp_path / f"{name}.png", color)).asset.sha256
        for name, color in (("march", "red"), ("evelyn", "blue"), ("no-tag", "green"))
    ]
    for sha, tag in zip(hashes[:2], chars, strict=True):
        library.apply_batch((sha,), present=(tag.id,))
        library.record_suggestions(
            sha,
            model_version="v1",
            threshold_version="t1",
            scores={tag.id: 0.9},
            to_output=True,
        )
    library.record_suggestions(
        hashes[2],
        model_version="v1",
        threshold_version="t1",
        scores={},
        to_output=True,
    )
    _show(page)
    page.source_filter.setCurrentIndex(page.source_filter.findData(OUTPUT_SOURCE))
    _wait(lambda: not page.busy and set(_item_hashes(page)) == set(hashes[:2]))
    page.tags_panel._dataset_buttons["hsr"].click()
    _wait(lambda: not page.busy and _item_hashes(page) == [hashes[0]])
    assert list(page.tags_panel.tag_buttons) == [march.id]
    assert page.tags_panel.tag_buttons[march.id].text() == "March (1)"
    page.tags_panel.tag_buttons[march.id].click()
    _wait(lambda: not page.busy and page.tags_panel.output_view == march.id)
    page.tags_panel._tab_group.button(1).click()
    page.tags_panel.select_target_group("hsr")
    assert set(page.tags_panel.tag_buttons) == {march.id, unpredicted.id}
    assert page.tags_panel.output_view == march.id
    page.tags_panel._tab_group.button(0).click()

    page.tags_panel._dataset_buttons["zzz"].click()
    _wait(lambda: not page.busy and _item_hashes(page) == [hashes[1]])
    assert page.tags_panel.output_view == "tagged"
    assert list(page.tags_panel.tag_buttons) == [evelyn.id]
    page.source_filter.setCurrentIndex(page.source_filter.findData(None))
    _wait(lambda: not page.busy and page.tags_panel.output_view is None)
    page.tags_panel.tag_buttons[evelyn.id].click()
    _wait(lambda: not page.busy)
    assert page.tags_panel.output_view is None
    assert page.tags_panel.filter_group == "zzz"
    assert page.tags_panel.filter_ids == (evelyn.id,)


def test_archive_applies_target_tag_to_selected_images_and_keeps_files(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    """Use the target controls, preserve prior metadata, and undo the batch."""
    library, page = workspace
    existing = library.get_or_create_tag("character", "band", "Existing")
    additional = library.get_or_create_tag("character", "target", "Additional")
    paths = (tmp_path / "first.png", tmp_path / "second.png", tmp_path / "third.png")
    first, second, third = (
        _import(library, path, color, "band")
        for path, color in zip(paths, ("red", "blue", "green"), strict=True)
    )
    library.apply_batch((first,), present=(existing.id,), rating="sfw")
    managed = [
        (library.object_path(sha), path.read_bytes())
        for sha, path in zip((first, second, third), paths, strict=True)
    ]

    _show(page)
    page.tags_panel._tab_group.button(1).click()
    page.tags_panel._dataset_buttons["target"].click()
    target_button = page.tags_panel.tag_buttons[additional.id]
    assert target_button.isVisible()
    target_button.click()
    _wait(lambda: not page.busy and len(_item_hashes(page)) == 3)
    assert not page.apply_target_button.isEnabled()
    for sha in (first, second):
        item = page.grid.item(_item_hashes(page).index(sha))
        page.grid.scrollToItem(item)
        QTest.mouseClick(
            page.grid.viewport(),
            Qt.MouseButton.MiddleButton,
            pos=page.grid.visualItemRect(item).center(),
        )
    assert len(page.grid.selectedItems()) == 2
    assert page.apply_target_button.isEnabled()
    page.apply_target_button.click()
    _wait(lambda: not page.busy)

    assert library.get_annotations(first) == {existing.id: "present", additional.id: "present"}
    assert library.get_annotations(second) == {additional.id: "present"}
    assert library.get_annotations(third) == {}
    assert library.get_asset(first).rating == "sfw"
    for original, (stored, expected) in zip(paths, managed, strict=True):
        assert original.read_bytes() == stored.read_bytes() == expected

    page.undo_button.click()
    _wait(lambda: not page.busy)
    assert library.get_annotations(first) == {existing.id: "present"}
    assert library.get_annotations(second) == {}


def test_new_group_and_dropping_selected_tags(
    workspace: tuple[Library, LibraryPage], monkeypatch: pytest.MonkeyPatch
) -> None:
    library, page = workspace
    alice = library.get_or_create_tag("character", "band", "Alice")
    bob = library.get_or_create_tag("character", "band", "Bob")
    _show(page)
    assert not page.new_target_button.isEnabled()
    monkeypatch.setattr(QInputDialog, "getText", lambda *_: ("new-group", True))
    page.tags_panel.new_group_button.click()
    assert page.tags_panel.target_group == "new-group"
    assert page.new_target_button.isEnabled()
    assert library.list_tag_groups() == ["band", "new-group"]

    page.tags_panel._tab_group.button(0).click()
    page.tags_panel.select_filter_tags((alice.id, bob.id))
    mime = QMimeData()
    mime.setData("application/x-astratag-tag-ids", f"{alice.id} {bob.id}".encode("ascii"))
    target = page.tags_panel._dataset_buttons["new-group"]
    args = (
        Qt.DropAction.MoveAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    enter = QDragEnterEvent(QPoint(2, 2), *args)
    drop = QDropEvent(QPointF(2, 2), *args)
    QApplication.sendEvent(target, enter)
    assert enter.isAccepted()
    QApplication.sendEvent(target, drop)
    assert drop.isAccepted()
    _wait(lambda: not page.busy and page.tags_panel.filter_group == "new-group")
    assert set(page.tags_panel.filter_ids) == {alice.id, bob.id}
    assert library.list_tags(namespace="band") == []
    assert {tag.id for tag in library.list_tags(namespace="new-group")} == {alice.id, bob.id}


def test_delete_gallery_tag_from_context_menu(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    library, page = workspace
    alice = library.get_or_create_tag("character", "band", "Alice")
    bob = library.get_or_create_tag("character", "band", "Bob")
    sha = _import(library, tmp_path / "original.png", "red", "band")
    library.apply_batch((sha,), present=(alice.id, bob.id), source="manual")
    original = library.asset_paths((sha,))[sha]
    _show(page)
    page.tags_panel.select_filter_tags((alice.id,))
    _wait(lambda: not page.busy)
    button = page.tags_panel.tag_buttons[alice.id]

    point = button.rect().center()
    dialogs: list[tuple[str, str]] = []

    def choose_delete(answer: str) -> None:
        def answer_confirmation() -> None:
            dialog = QApplication.activeModalWidget()
            if not isinstance(dialog, QMessageBox):
                return
            dialogs.append((dialog.text(), dialog.informativeText()))
            matching = next((item for item in dialog.buttons() if item.text() == answer), None)
            if matching is None:
                dialog.reject()
            else:
                matching.click()

        event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point, button.mapToGlobal(point))
        QApplication.sendEvent(button, event)
        menu = page.tags_panel.findChild(QMenu)
        assert menu is not None
        options = [option for option in menu.actions() if not option.isSeparator()]
        assert [option.text() for option in options] == ["重命名标签…", "删除标签…"]
        options[1].trigger()
        menu.close()
        QTimer.singleShot(20, answer_confirmation)

    choose_delete("取消")
    _wait(lambda: len(dialogs) == 1)
    assert library.get_annotations(sha) == {alice.id: "present", bob.id: "present"}
    assert page.tags_panel.filter_ids == (alice.id,)

    choose_delete("删除标签")
    _wait(lambda: alice.id not in page.tags_panel.tag_buttons and not page.busy)
    assert len(dialogs) == 2
    assert "Alice" in dialogs[1][0]
    assert "原图会保留" in dialogs[1][1]
    assert page.tags_panel.filter_ids == ()
    assert bob.id in page.tags_panel.tag_buttons
    page.tags_panel._tab_group.button(1).click()
    assert alice.id not in page.tags_panel.tag_buttons
    assert "已从 1 张图片移除" in page.status.text()
    assert library.get_annotations(sha) == {bob.id: "present"}
    assert sha256_file(original) == sha


def test_rename_gallery_tag_from_context_menu_and_uniqueness(
    workspace: tuple[Library, LibraryPage],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Renaming a tag keeps its stable ID, updates the gallery/panels, and blocks cross-group duplicates."""
    library, page = workspace
    hi3_bronya = library.get_or_create_tag("character", "hi3", "布洛妮娅")
    hsr_bronya = library.get_or_create_tag("character", "hsr", "布洛妮娅")
    sha = _import(library, tmp_path / "bronya.png", "blue", "hi3")
    library.apply_batch((sha,), present=(hi3_bronya.id,), source="manual")
    _show(page)

    # Backend uniqueness check rejects renaming into another group's active tag name.
    with pytest.raises(ValueError, match="已在「hsr」使用"):
        library.rename_tag(hi3_bronya.id, "布洛妮娅", require_unique_name=True)

    # Trigger rename from the right-click context menu in the tag panel.
    monkeypatch.setattr(
        QInputDialog, "getText", lambda *_args, **_kwargs: ("布洛妮娅(崩坏3)", True)
    )
    button = page.tags_panel.tag_buttons[hi3_bronya.id]
    point = button.rect().center()
    event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point, button.mapToGlobal(point))
    QApplication.sendEvent(button, event)
    menu = page.tags_panel.findChild(QMenu)
    assert menu is not None
    rename_action = next(action for action in menu.actions() if action.text() == "重命名标签…")
    rename_action.trigger()
    menu.close()
    _wait(
        lambda: not page.busy
        and page.tags_panel.tag_buttons[hi3_bronya.id].text().startswith("布洛妮娅(崩坏3)")
    )

    # Tag ID and existing image annotations remain unchanged; other group's tag is untouched.
    assert library.get_annotations(sha) == {hi3_bronya.id: "present"}
    assert library.get_tag(hi3_bronya.id).name == "布洛妮娅(崩坏3)"
    assert library.get_tag(hsr_bronya.id).name == "布洛妮娅"
    assert "无需重新训练" in page.status.text()

    # Right-click rename is also available in the tagging tab.
    page.tags_panel._tab_group.button(1).click()
    target_btn = page.tags_panel.tag_buttons[hsr_bronya.id]
    assert target_btn.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu


def test_pending_gallery_folder_clears_when_formal_label_is_applied(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    library, page = workspace
    root = tmp_path / "originals"
    folder = root / "hsr" / "robinabi"
    folder.mkdir(parents=True)
    file = _image(folder / "unlabeled.png", "red")
    mapping = tmp_path / "folders.json"
    mapping.write_text("[]", encoding="utf-8")
    register_original_dataset(library, root, mapping)
    tag = library.get_or_create_tag("character", "hsr", "Robin")
    sha = sha256_file(file)
    _show(page)
    page.open_output()
    _wait(lambda: not page.busy and page.tags_panel.output_view == "tagged")
    page.tags_panel._dataset_buttons[PENDING_REVIEW_GROUP].click()
    _wait(lambda: not page.busy and _item_hashes(page) == [sha])
    assert page.tags_panel.output_view is None and not page.output_actions.isVisible()
    folder_id, chip = next(iter(page.tags_panel.tag_buttons.items()))
    assert chip.text() == "robinabi (1)"
    chip.click()
    _wait(lambda: not page.busy)
    assert page.tags_panel.tag_buttons[folder_id] is chip

    page.grid.selectAll()
    page.tags_panel._tab_group.button(1).click()
    page.tags_panel.select_target_group("hsr")
    page.tags_panel.tag_buttons[tag.id].click()
    page.apply_target_button.click()
    _wait(lambda: not page.busy and not _item_hashes(page))
    assert library.get_annotations(sha) == {tag.id: "present"}
    page.tags_panel._tab_group.button(0).click()
    assert page.tags_panel.tag_buttons[folder_id].text() == "robinabi (0)"
    assert page.tags_panel.filter_ids == (folder_id,)

    page.open_output()
    _wait(lambda: not page.busy and page.tags_panel.output_view == "tagged")
    assert page.tags_panel.filter_group is None and page.output_actions.isVisible()


def test_right_click_excludes_tag_group_and_f2_renames_single_group(
    workspace: tuple[Library, LibraryPage],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Right-clicking a tag group excludes it from gallery results; F2 renames a single selected group."""
    library, page = workspace
    hsr_tag = library.get_or_create_tag("character", "hsr", "流萤")
    band_tag = library.get_or_create_tag("character", "band", "高松灯")
    zzz_tag = library.get_or_create_tag("character", "zzz", "雅")
    img_hsr = _import(library, tmp_path / "hsr.png", "red", "hsr")
    img_band = _import(library, tmp_path / "band.png", "blue", "band")
    img_both = _import(library, tmp_path / "both.png", "green", "hsr")
    img_zzz = _import(library, tmp_path / "zzz.png", "yellow", "zzz")
    library.apply_batch((img_hsr,), present=(hsr_tag.id,))
    library.apply_batch((img_band,), present=(band_tag.id,))
    library.apply_batch((img_both,), present=(hsr_tag.id, band_tag.id))
    library.apply_batch((img_zzz,), present=(zzz_tag.id,))
    _show(page)
    _wait(lambda: not page.busy and set(_item_hashes(page)) == {img_hsr, img_band, img_both, img_zzz})

    # Right-click `hsr` group button -> excludes img_hsr and img_both.
    hsr_btn = page.tags_panel._dataset_buttons["hsr"]
    point = hsr_btn.rect().center()
    QApplication.sendEvent(
        hsr_btn,
        QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point, hsr_btn.mapToGlobal(point)),
    )
    _wait(lambda: not page.busy and set(_item_hashes(page)) == {img_band, img_zzz})
    assert page.tags_panel.excluded_groups == ("hsr",)
    assert bool(hsr_btn.property("groupExcluded")) is True
    assert "排除 hsr" in page.tags_panel._summary.text()

    # Right-click `band` as well -> only img_zzz remains.
    band_btn = page.tags_panel._dataset_buttons["band"]
    b_point = band_btn.rect().center()
    QApplication.sendEvent(
        band_btn,
        QContextMenuEvent(QContextMenuEvent.Reason.Mouse, b_point, band_btn.mapToGlobal(b_point)),
    )
    _wait(lambda: not page.busy and _item_hashes(page) == [img_zzz])
    assert page.tags_panel.excluded_groups == ("band", "hsr")

    # Right-click `hsr` again toggles it off; left-clicking `band` clears band's exclusion and selects it.
    QApplication.sendEvent(
        hsr_btn,
        QContextMenuEvent(QContextMenuEvent.Reason.Mouse, point, hsr_btn.mapToGlobal(point)),
    )
    _wait(lambda: not page.busy and set(_item_hashes(page)) == {img_hsr, img_zzz})
    band_btn.click()
    _wait(lambda: not page.busy and set(_item_hashes(page)) == {img_band, img_both})
    assert page.tags_panel.excluded_groups == ()
    assert page.tags_panel.filter_group == "band"

    # With only `band` selected, pressing F2 renames the group while keeping tag IDs and annotations.
    calls: list[str] = []

    def fake_get_text(_parent, title: str, _label: str, text: str = ""):
        calls.append(f"{title}:{text}")
        return ("mygo", True)

    monkeypatch.setattr(QInputDialog, "getText", fake_get_text)
    page.tags_panel.select_filter_group(None)
    _wait(lambda: not page.busy)
    # F2 does nothing when 全部分组 (None) is selected.
    page._rename_selected_tag_group()
    assert calls == []

    # Select single group `band` and invoke F2 rename.
    page.tags_panel.select_filter_group("band")
    _wait(lambda: not page.busy)
    page._rename_selected_tag_group()
    _wait(lambda: not page.busy and page.tags_panel.filter_group == "mygo")
    assert calls == ["重命名标签分组:band"]
    assert "mygo" in library.list_tag_groups()
    assert "band" not in library.list_tag_groups()
    assert library.get_tag(band_tag.id).namespace == "mygo"
    assert library.get_annotations(img_band) == {band_tag.id: "present"}
    assert set(_item_hashes(page)) == {img_band, img_both}

    # Switch to tagging mode: right-clicking a group excludes its tags from the target tag list.
    page.tags_panel._tab_group.button(1).click()
    assert set(page.tags_panel.tag_buttons) == {hsr_tag.id, band_tag.id, zzz_tag.id}
    hsr_target_btn = page.tags_panel._dataset_buttons["hsr"]
    t_point = hsr_target_btn.rect().center()
    QApplication.sendEvent(
        hsr_target_btn,
        QContextMenuEvent(
            QContextMenuEvent.Reason.Mouse, t_point, hsr_target_btn.mapToGlobal(t_point)
        ),
    )
    assert page.tags_panel.excluded_target_groups == ("hsr",)
    assert bool(hsr_target_btn.property("groupExcluded")) is True
    assert set(page.tags_panel.tag_buttons) == {band_tag.id, zzz_tag.id}
    # Gallery selection/filter from filter mode stays untouched.
    assert set(_item_hashes(page)) == {img_band, img_both}
    # Second right-click restores `hsr` tags in tagging mode.
    QApplication.sendEvent(
        hsr_target_btn,
        QContextMenuEvent(
            QContextMenuEvent.Reason.Mouse, t_point, hsr_target_btn.mapToGlobal(t_point)
        ),
    )
    assert page.tags_panel.excluded_target_groups == ()
    assert set(page.tags_panel.tag_buttons) == {hsr_tag.id, band_tag.id, zzz_tag.id}


def test_gui_import_and_drop_into_outoftag_moves_and_compacts_only_outoftag(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    """External file/folder/drop import moves and compacts ONLY when OUTOFTAG is the target."""
    from PIL import Image as PilImage
    from PySide6.QtCore import QUrl

    library, page = workspace
    hsr_tag = library.get_or_create_tag("character", "hsr", "Robin")
    out_tag = library.get_or_create_tag("character", "", "OUTOFTAG")
    _show(page)

    assert not page.compact_out_of_tag_button.isVisible()

    # 1. Selecting a normal character tag keeps non-destructive copy import.
    ext_dir = tmp_path / "external_sources"
    ext_dir.mkdir()
    char_src = _image(ext_dir / "robin_ext.png", "blue")
    char_orig_sha = sha256_file(char_src)

    page.tags_panel.select_filter_group("hsr")
    page.tags_panel.select_filter_tags((hsr_tag.id,))
    _wait(lambda: not page.busy)
    assert not page.compact_out_of_tag_button.isVisible()
    page.start_import((char_src,))
    _wait(lambda: not page.busy)
    assert char_src.is_file()  # Non-OUTOFTAG keeps original external file untouched.
    assert library.get_asset(char_orig_sha) is not None
    assert library.get_annotations(char_orig_sha) == {hsr_tag.id: "present"}
    assert not (tmp_path / "datasets" / "OUTOFTAG").exists()

    # 2. Selecting OUTOFTAG group (even without clicking inner tag) activates move + WebP compaction.
    out_file_src = ext_dir / "noise_banner.png"
    PilImage.effect_noise((900, 700), 48).convert("RGB").save(out_file_src)
    folder_sub = ext_dir / "drop_folder" / "nested"
    folder_sub.mkdir(parents=True)
    out_folder_src = folder_sub / "photo_bg.jpg"
    PilImage.effect_noise((800, 600), 32).convert("RGB").save(out_folder_src, "JPEG", quality=95)
    drop_src = ext_dir / "dragged_irrelevant.png"
    PilImage.effect_noise((640, 640), 64).convert("RGB").save(drop_src)

    page.tags_panel.select_filter_group("OUTOFTAG")
    _wait(lambda: not page.busy)
    assert page.compact_out_of_tag_button.isVisible()
    assert page.compact_out_of_tag_button.isEnabled()

    # File import via start_import (simulating "导入图片…")
    page.start_import((out_file_src,))
    _wait(lambda: not page.busy)
    assert not out_file_src.exists()
    out_dir = tmp_path / "datasets" / "OUTOFTAG"
    assert (out_dir / "noise_banner.webp").is_file()
    assert "OUTOFTAG" in page.status.text()

    # Directory import via start_import (simulating "导入目录…")
    page.start_import(directory=ext_dir / "drop_folder")
    _wait(lambda: not page.busy)
    assert not out_folder_src.exists()
    assert (out_dir / "photo_bg.webp").is_file()

    # Drag-and-drop import onto GalleryDropArea with OUTOFTAG tag selected under 全部分组.
    page.tags_panel.select_filter_group(None)
    page.tags_panel.select_filter_tags((out_tag.id,))
    _wait(lambda: not page.busy)
    assert page.compact_out_of_tag_button.isVisible()

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(drop_src))])
    center = QPointF(page.gallery_content.rect().center())
    drag = QDragEnterEvent(
        center.toPoint(),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(page.gallery_content, drag)
    assert drag.isAccepted()
    drop = QDropEvent(
        center,
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(page.gallery_content, drop)
    _wait(lambda: not page.busy)
    assert not drop_src.exists()
    assert (out_dir / "dragged_irrelevant.webp").is_file()
    assert len(library.training_assets("OUTOFTAG")) == 3
    report = library.integrity_check()
    assert not (report.missing or report.corrupt or report.database_errors)


def test_gui_compact_out_of_tag_button_compacts_legacy_assets(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    """Clicking 压缩 OUTOFTAG converts legacy uncompressed OUTOFTAG files and frees objects."""
    from PIL import Image as PilImage

    library, page = workspace
    out_tag = library.get_or_create_tag("character", "", "OUTOFTAG")
    legacy_src = tmp_path / "legacy_big.png"
    PilImage.effect_noise((1024, 768), 40).convert("RGB").save(legacy_src)
    legacy_sha = library.import_file(legacy_src).asset.sha256
    library.apply_batch((legacy_sha,), present=(out_tag.id,), state="archived")
    assert library.object_path(legacy_sha).is_file()

    _show(page)
    page.tags_panel.select_filter_group("OUTOFTAG")
    _wait(lambda: not page.busy and _item_hashes(page) == [legacy_sha])
    assert page.compact_out_of_tag_button.isVisible()

    page.compact_out_of_tag_button.click()
    _wait(lambda: not page.busy and "OUTOFTAG 压缩完成" in page.status.text())

    out_webp = tmp_path / "datasets" / "OUTOFTAG" / f"{legacy_sha[:12]}.webp"
    assert out_webp.is_file()
    compact_sha = sha256_file(out_webp)
    assert compact_sha != legacy_sha
    assert not library.object_path(legacy_sha).exists()
    assert _item_hashes(page) == [compact_sha]
    report = library.integrity_check()
    assert not (report.missing or report.corrupt or report.database_errors)
