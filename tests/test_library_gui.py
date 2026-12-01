"""Offscreen checks of the manual review UI with temporary synthetic images."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from time import monotonic, sleep

import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from astratag.gui.library import OUTPUT_SOURCE, LibraryPage
from astratag.gui.library.editor import BulkEdit, BulkEditDialog
from astratag.gui.runtime import load_preferences, save_preferences
from astratag.gui.shell import WorkspaceWindow
from astratag.library import Library


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    """Use an isolated Qt event loop with the offscreen platform."""
    return QApplication.instance() or QApplication([])


def _wait(predicate: Callable[[], bool]) -> None:
    end = monotonic() + 5
    while not predicate() and monotonic() < end:
        QApplication.processEvents()
        sleep(0.01)
    assert predicate(), "Qt worker did not reach the expected state"


def _image(path: Path, color: str | tuple[int, int, int]) -> Path:
    with Image.new("RGB", (48, 32), color) as image:
        image.save(path)
    return path


@pytest.fixture
def workspace(qt_app: QApplication, tmp_path: Path) -> Iterator[tuple[Library, LibraryPage]]:
    """Open a temporary gallery with two fresh synthetic source files available."""
    db = Library(tmp_path / "library")
    page = LibraryPage(db)
    _wait(lambda: not page.busy)
    yield db, page
    page.prepare_close()
    _wait(lambda: not page.busy)
    page.deleteLater()
    qt_app.processEvents()


def _item_hashes(page: LibraryPage) -> list[str]:
    return [page.grid.item(row).data(Qt.ItemDataRole.UserRole) for row in range(page.grid.count())]


def _focus(page: LibraryPage, sha: str) -> None:
    page.grid.setCurrentRow(_item_hashes(page).index(sha))


@pytest.mark.parametrize(("old_page", "new_page"), ((0, 0), (1, 0), (2, 1), (99, 0)))
def test_workspace_navigation(
    qt_app: QApplication, tmp_path: Path, old_page: int, new_page: int
) -> None:
    """Remember settings and restore retired/invalid navigation to the library."""
    user_dir = tmp_path / "user"
    save_preferences({"navigation_page": old_page}, root=user_dir)
    window = WorkspaceWindow(
        tmp_path, user_dir, user_dir / "test.log", Library(tmp_path / "library")
    )
    _wait(lambda: not window.library_page.busy)
    assert window.pages.count() == 3
    assert window.pages.currentIndex() == new_page
    assert "astratag.gui.screening.page" not in sys.modules
    window.close()
    expected = "settings" if new_page == 1 else "library"
    assert load_preferences(root=user_dir)["workspace_page"] == expected
    window.deleteLater()
    qt_app.processEvents()


def test_import_applies_selected_gallery_tags(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    library, page = workspace
    first = _image(tmp_path / "direct.png", "red")
    nested = tmp_path / "folder" / "nested"
    nested.mkdir(parents=True)
    second = _image(nested / "nested.png", "blue")
    a, b = (library.get_or_create_tag("character", "band", name) for name in ("A", "B"))
    previous = library.get_or_create_tag("character", "other", "Previous")
    existing = library.import_file(second).asset
    library.apply_batch((existing.sha256,), present=(previous.id,), absent=(b.id,))
    page.refresh_catalog()
    _wait(lambda: not page.busy)
    page.tags_panel.select_filter_group("band")
    page.set_tag_filter((a.id, b.id), True)
    page.start_import((first,))
    page.set_tag_filter((b.id,), True)
    _wait(lambda: not page.busy)
    direct = library.list_assets(source_query=first.name)[0]
    assert library.get_annotations(direct.sha256) == {a.id: "present", b.id: "present"}

    page.set_tag_filter((a.id, b.id), True)
    page.start_import(directory=nested.parent)
    _wait(lambda: not page.busy)
    expected = {a.id: "present", b.id: "present"}
    assert library.get_annotations(existing.sha256) == expected
    assert "更新标签 1" in page.status.text()
    page.set_tag_filter((), True)
    page.start_import((second,))
    _wait(lambda: not page.busy)
    assert library.get_annotations(existing.sha256) == expected
    page.undo_button.click()
    _wait(lambda: not page.busy)
    assert library.get_annotations(existing.sha256) == {previous.id: "present", b.id: "absent"}
    assert first.is_file() and second.is_file()


def test_drop_imports_files_and_folders_with_current_tags(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    library, page = workspace
    page.show()
    tag = library.get_or_create_tag("character", "band", "A")
    page.refresh_catalog()
    _wait(lambda: not page.busy)
    page.set_tag_filter((tag.id,), True)
    _wait(lambda: not page.busy)
    folder = tmp_path / "子目录"
    folder.mkdir()
    nested = _image(folder / "nested.png", "red")
    direct = _image(tmp_path / "direct.png", "blue")
    another = _image(tmp_path / "another.png", "green")
    mime = QMimeData()
    keys = (Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    actions = Qt.DropAction.CopyAction | Qt.DropAction.MoveAction
    mime.setUrls([QUrl("https://example.org/image.png")])
    enter = QDragEnterEvent(QPoint(4, 4), actions, mime, *keys)
    QApplication.sendEvent(page.empty_gallery, enter)
    remote = QDropEvent(QPointF(4, 4), actions, mime, *keys)
    QApplication.sendEvent(page.empty_gallery, remote)
    assert not remote.isAccepted()
    for widget, paths in (
        (page.empty_gallery, [folder, nested, another]),
        (page.grid.viewport(), [direct]),
    ):
        mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
        enter = QDragEnterEvent(QPoint(4, 4), actions, mime, *keys)
        QApplication.sendEvent(widget, enter)
        assert enter.isAccepted()
        drop = QDropEvent(QPointF(4, 4), actions, mime, *keys)
        QApplication.sendEvent(widget, drop)
        assert drop.isAccepted() and drop.dropAction() == Qt.DropAction.CopyAction
        _wait(lambda: not page.busy)
        assert "已存在 0" in page.status.text()
    assert len(library.list_assets(tag_ids=[tag.id])) == 3
    assert direct.exists() and nested.exists()


def test_import_pickers_start_in_dataset_root(
    workspace: tuple[Library, LibraryPage], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, page = workspace
    dataset_root = tmp_path / "datasets"
    page._archive_root = dataset_root
    selected_directories: list[str] = []

    def choose_files(
        _parent: LibraryPage, _title: str, directory: str, _filter: str
    ) -> tuple[list[str], str]:
        selected_directories.append(directory)
        return [], ""

    def choose_directory(_parent: LibraryPage, _title: str, directory: str) -> str:
        selected_directories.append(directory)
        return ""

    monkeypatch.setattr(QFileDialog, "getOpenFileNames", choose_files)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", choose_directory)
    page.import_files_button.click()
    page.import_folder_button.click()
    dataset_root.mkdir()
    page.import_files_button.click()
    page.import_folder_button.click()
    assert selected_directories == [str(Path.home())] * 2 + [str(dataset_root)] * 2


def test_import_and_multiple_label_review(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    """Confirm two labels on one asset while preserving scoped unknowns and sources."""
    library, page = workspace
    first = _image(tmp_path / "first.png", "red")
    second = _image(tmp_path / "second.png", "blue")
    damaged = tmp_path / "damaged.png"
    damaged.write_bytes(b"broken image")
    alice = library.get_or_create_tag("character", "work", "Alice")
    bob = library.get_or_create_tag("character", "work", "Bob")
    carol = library.get_or_create_tag("character", "work", "Carol")
    external = library.get_or_create_tag("character", "other", "Other")
    library.add_alias(alice.id, "Alicia")
    page.refresh_button.click()
    _wait(lambda: not page.busy)
    page.start_import((first, second, damaged))
    _wait(lambda: not page.busy and page.grid.count() == 2)
    assert "失败 1" in page.status.text()
    assert all(source.is_file() for source in (first, second, damaged))
    sha = library.list_assets(source_query="first.png")[0].sha256
    other_sha = library.list_assets(source_query="second.png")[0].sha256
    _focus(page, sha)
    page.tag_search.setText("Alicia")
    _wait(lambda: page.tag_list.count() == 1)
    assert "Alice" in page.tag_list.item(0).text()
    page.tag_list.setCurrentRow(0)
    page.tag_actions["present"].click()
    page.tag_search.clear()
    _wait(lambda: page.tag_list.count() == 4)
    for row in range(page.tag_list.count()):
        if page.tag_list.item(row).data(Qt.ItemDataRole.UserRole) == bob.id:
            page.tag_list.setCurrentRow(row)
            break
    page.tag_actions["present"].click()
    page.rating_editor.setCurrentIndex(page.rating_editor.findData("nsfw"))
    assert page.dirty_count == 1
    _focus(page, other_sha)
    _focus(page, sha)
    assert page.dirty_count == 1
    page.save_button.click()
    _wait(lambda: not page.busy)
    assert library.get_annotations(sha) == {alice.id: "present", bob.id: "present"}
    assert library.get_asset(sha).rating == "nsfw"
    assert library.get_asset(sha).state == "review"

    for row in range(page.tag_list.count()):
        if page.tag_list.item(row).data(Qt.ItemDataRole.UserRole) == carol.id:
            page.tag_list.setCurrentRow(row)
            break
    page.tag_actions["absent"].click()
    page.archive_button.click()
    _wait(lambda: not page.busy)
    assert library.get_annotations(sha) == {
        alice.id: "present",
        bob.id: "present",
        carol.id: "absent",
    }
    assert external.id not in library.get_annotations(sha)
    assert library.get_asset(sha).state == "archived"

    alias = tmp_path / "reimported.png"
    shutil.copyfile(first, alias)
    page.start_import((alias,))
    _wait(lambda: not page.busy)
    assert page.grid.count() == 2
    assert len(library.get_sources(sha)) == 2
    library.apply_batch((other_sha,), present=(alice.id,))
    page.set_tag_filter((alice.id, bob.id), False)
    _wait(lambda: not page.busy)
    assert set(_item_hashes(page)) == {sha, other_sha}
    page.set_tag_filter((alice.id, bob.id), True)
    _wait(lambda: not page.busy)
    assert _item_hashes(page) == [sha]
    page.source_query.setText("does-not-exist")
    _wait(lambda: page.grid.count() == 0 and not page.busy)
    page.source_query.setText("reimported")
    _wait(lambda: _item_hashes(page) == [sha] and not page.busy)
    reopened = Library(library.root)
    assert reopened.get_asset(sha).rating == "nsfw"
    assert reopened.get_annotations(sha)[bob.id] == "present"


def test_output_editor_save_confirms_retained_model_tags(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    library, page = workspace
    a, b = (library.get_or_create_tag("character", "band", name) for name in ("Alice", "Bob"))
    sha = library.import_file(_image(tmp_path / "red.png", "red")).asset.sha256
    library.record_suggestions(
        sha, model_version="m", threshold_version="t", scores={a.id: 0.9, b.id: 0.9}, to_output=True
    )
    page.refresh_catalog()
    _wait(lambda: not page.busy)
    _focus(page, sha)
    assert page.tags_panel.output_view is None
    assert not page.save_button.isEnabled()
    assert library.get_annotations(sha) == {}
    assert {k: r.source for k, r in library.get_tag_records(sha, include_model_output=True).items()} == {
        a.id: "model_output",
        b.id: "model_output",
    }

    page.source_filter.setCurrentIndex(page.source_filter.findData(OUTPUT_SOURCE))
    _wait(lambda: not page.busy and page.tags_panel.output_view == "tagged")
    _focus(page, sha)
    assert page.save_button.isEnabled()
    for row in range(page.tag_list.count()):
        if page.tag_list.item(row).data(Qt.ItemDataRole.UserRole) == b.id:
            page.tag_list.setCurrentRow(row)
            break
    page.tag_actions["absent"].click()
    page.save_button.click()
    _wait(lambda: not page.busy)
    records = library.get_tag_records(sha, include_model_output=True)
    assert {tag: (row.value, row.source) for tag, row in records.items()} == {
        a.id: ("present", "manual"),
        b.id: ("absent", "manual"),
    }
    assert page.dirty_count == 0


def test_bulk_edit_dialog_excludes_review_operations(
    workspace: tuple[Library, LibraryPage],
) -> None:
    library, page = workspace
    dialog = BulkEditDialog(library, 2, page)
    keys = [dialog.operation.itemData(i) for i in range(dialog.operation.count())]
    assert "complete_group" not in keys
    assert "review" not in keys
    dialog.deleteLater()


def test_bulk_labeling_groups_exclusion_and_undo(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    """Use reversible catalog edits and preserve prior labels when adding one."""
    library, page = workspace
    old = library.get_or_create_tag("character", "work", "Existing")
    added = library.get_or_create_tag("character", "work", "Additional")
    a = library.import_file(_image(tmp_path / "a.png", "red")).asset.sha256
    b = library.import_file(_image(tmp_path / "b.png", "blue")).asset.sha256
    library.apply_batch((a,), present=(old.id,))
    page.refresh_button.click()
    _wait(lambda: not page.busy)
    page.grid.selectAll()
    assert "2" in page.bulk_button.text()
    page.apply_bulk((a, b), BulkEdit(present=(added.id,)))
    _wait(lambda: not page.busy)
    assert library.get_annotations(a) == {old.id: "present", added.id: "present"}
    assert library.get_annotations(b) == {added.id: "present"}
    assert "2" in page.bulk_button.text()
    page.undo_button.click()
    _wait(lambda: not page.busy)
    assert library.get_annotations(a) == {old.id: "present"}
    assert library.get_annotations(b) == {}

    page.apply_bulk((a, b), BulkEdit(group_id="same base art"))
    _wait(lambda: not page.busy)
    page.apply_bulk((a, b), BulkEdit(state="excluded"))
    _wait(lambda: not page.busy)
    assert not page.archive_button.isEnabled()
    page.apply_bulk((a,), BulkEdit(state="review"))
    _wait(lambda: not page.busy)
    assert {asset.sha256 for asset in library.list_assets(state="excluded")} == {b}
    assert library.get_asset(a).group_id == library.get_asset(b).group_id == "same base art"
    assert library.get_annotations(a) == {old.id: "present"}
    assert (tmp_path / "a.png").is_file() and (tmp_path / "b.png").is_file()


def test_model_suggestions_and_stale_draft(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    """Show inference errors and pending suggestions without silently writing observations."""
    library, page = workspace
    candidate = library.get_or_create_tag("character", "work", "Candidate")
    a = library.import_file(_image(tmp_path / "a.png", "red")).asset.sha256
    library.record_suggestions(
        a, model_version="v1", threshold_version="t1", scores={candidate.id: 0.93}
    )
    library.record_suggestions(
        a,
        model_version="v2",
        threshold_version="t1",
        scores={},
        status="error",
        error="decode failed",
    )
    page.refresh_button.click()
    _wait(lambda: not page.busy)
    assert library.get_annotations(a) == {}
    page.suggestions_button.click()
    assert "（1）" in page.suggestions_button.text()
    assert "decode failed" in page.suggestions.item(0).text()
    page.suggestions.setCurrentRow(1)
    page.accept_suggestion.click()
    _wait(lambda: not page.busy)
    assert library.get_annotations(a) == {candidate.id: "present"}
    page.undo_button.click()
    _wait(lambda: not page.busy)
    assert library.get_annotations(a) == {}

    page.rating_editor.setCurrentIndex(page.rating_editor.findData("nsfw"))
    library.apply_batch((a,), group_id="external-edit")
    page.save_button.click()
    assert page.dirty_count == 1
    assert library.get_asset(a).rating == "sfw"
    page.discard_button.click()
    assert page.dirty_count == 0
    assert page.rating_editor.currentData() == "sfw"


def test_rating_buttons_apply_to_selected_images_on_double_click(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    library, page = workspace
    first = library.import_file(_image(tmp_path / "a.png", "red")).asset
    second = library.import_file(_image(tmp_path / "b.png", "blue")).asset
    assert first.rating == second.rating == "sfw"
    page.show()
    page.refresh_catalog()
    _wait(lambda: page.grid.count() == 2 and not page.busy)
    one = page.grid.item(_item_hashes(page).index(first.sha256))
    one.setSelected(True)
    nsfw = page.rating_actions.buttons["nsfw"]
    assert nsfw.isEnabled()

    QTest.mouseClick(nsfw, Qt.MouseButton.LeftButton)
    assert library.get_asset(first.sha256).rating == "sfw"
    QTest.mouseDClick(nsfw, Qt.MouseButton.LeftButton)
    _wait(lambda: library.get_asset(first.sha256).rating == "nsfw" and not page.busy)
    assert library.get_asset(second.sha256).rating == "sfw"

    page.grid.selectAll()
    QTest.mouseDClick(page.rating_actions.buttons["sfw"], Qt.MouseButton.LeftButton)
    _wait(lambda: not page.busy)
    assert library.get_asset(first.sha256).rating == "sfw"
    assert library.get_asset(second.sha256).rating == "sfw"
    page.undo_button.click()
    _wait(lambda: not page.busy)
    assert library.get_asset(first.sha256).rating == "nsfw"


def test_continuous_gallery_and_source_search(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    """Keep every match in the scrollable view and decode thumbnails as needed."""
    library, page = workspace
    image_count = 75
    for index in range(image_count):
        library.import_file(_image(tmp_path / f"source-{index:02}.png", (index, 120, 180)))
    page.resize(1000, 680)
    page.show()
    page.refresh_button.click()
    _wait(lambda: bool(page.grid._icons) and not page.busy)
    assert page.grid.count() == image_count
    assert page.page_status.text() == "75 张"
    final = page.grid.item(image_count - 1)
    digest = page._item_sha(final)
    assert digest not in page.grid._icons
    page.grid.scrollToItem(final)
    _wait(lambda: digest in page.grid._icons and not page.busy)
    assert len(page.grid._icons) < image_count
    page.source_query.setText("source-09")
    _wait(lambda: page.grid.count() == 1 and not page.busy)
    assert page.grid.item(0).text() == "source-09.png"
    page.source_query.setText("does-not-match-a-source")
    _wait(lambda: page.gallery_content.currentWidget() is page.empty_gallery and not page.busy)
    assert page.empty_button.text() == "清空筛选"
    page.empty_button.click()
    _wait(lambda: page.gallery_content.currentWidget() is page.grid and not page.busy)
    assert page.grid.count() == image_count


def test_decode_image_falls_back_to_pillow_when_qt_reader_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtGui import QImage, QImageReader

    from astratag.gui.library.media import decode_image

    path = _image(tmp_path / "large.png", "purple")
    monkeypatch.setattr(QImageReader, "read", lambda _self: QImage())
    monkeypatch.setattr(
        QImageReader, "error", lambda _self: QImageReader.ImageReaderError.InvalidDataError
    )
    decoded = decode_image(path, 24)
    assert not decoded.image.isNull()
    assert decoded.error == ""
    assert max(decoded.image.width(), decoded.image.height()) <= 24


def test_gallery_tile_tag_pills_ellipsis_zoom_and_single_remove(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    """Display up to three removable tag pills per tile, adapt to zoom, and remove on click."""
    from PySide6.QtGui import QFontMetrics

    from astratag.gui.library.media import (
        TILE_TAGS_ROLE,
        _layout_tile_tags,
        _tile_rects,
        _tile_tag_font,
    )

    library, page = workspace
    tags = [
        library.get_or_create_tag("character", "hsr", name)
        for name in ("流萤", "知更鸟", "阮梅", "黄泉")
    ]
    first = library.import_file(_image(tmp_path / "one.png", "red")).asset
    second = library.import_file(_image(tmp_path / "two.png", "blue")).asset
    library.apply_batch((first.sha256,), present=[tag.id for tag in tags])
    library.apply_batch((second.sha256,), present=[tags[0].id])

    page.resize(1000, 680)
    page.show()
    page.refresh_catalog()
    _wait(lambda: page.grid.count() == 2 and not page.busy)

    first_item = page.grid.item(_item_hashes(page).index(first.sha256))
    tile_tags = first_item.data(TILE_TAGS_ROLE)
    assert [tag.tag_id for tag in tile_tags] == [tag.id for tag in sorted(tags, key=lambda t: (t.namespace, t.name, t.id))]

    # Check layout adapts across 50%, 100%, 150%, and >150% zoom with max 3 pills + ellipsis inside bounds.
    for zoom in (50, 100, 150, 250):
        page.grid.set_zoom(zoom)
        assert page.grid.zoom_percent == zoom
        side = page.grid.iconSize().width()
        item_rect = page.grid.visualItemRect(first_item)
        _, _, caption = _tile_rects(item_rect, side)
        metrics = QFontMetrics(_tile_tag_font(page.grid.font(), side))
        layout = _layout_tile_tags(caption, tile_tags, metrics)
        assert len(layout.pills) == 3
        assert layout.ellipsis_rect is not None
        assert caption.contains(layout.ellipsis_rect)
        for pill in layout.pills:
            assert caption.contains(pill.rect)
            assert pill.rect.contains(pill.close_rect)

    # Click the '×' on the first tag pill of `first` at 100% zoom.
    page.grid.set_zoom(100)
    side = page.grid.iconSize().width()
    item_rect = page.grid.visualItemRect(first_item)
    _, _, caption = _tile_rects(item_rect, side)
    metrics = QFontMetrics(_tile_tag_font(page.grid.font(), side))
    layout = _layout_tile_tags(caption, tile_tags, metrics)
    removed_tag_id = layout.pills[0].tag.tag_id

    QTest.mouseClick(
        page.grid.viewport(),
        Qt.MouseButton.LeftButton,
        pos=layout.pills[0].close_rect.center(),
    )
    _wait(lambda: removed_tag_id not in library.get_annotations(first.sha256) and not page.busy)
    # Only the clicked tag on `first` is removed; remaining 3 tags stay, and `second` is untouched.
    assert len(library.get_annotations(first.sha256)) == 3
    assert library.get_annotations(second.sha256) == {tags[0].id: "present"}
    updated_item = page.grid.item(_item_hashes(page).index(first.sha256))
    updated_layout = _layout_tile_tags(
        caption, updated_item.data(TILE_TAGS_ROLE), metrics
    )
    assert len(updated_layout.pills) == 3
    assert updated_layout.ellipsis_rect is None


def test_gallery_preserves_scroll_position_after_tag_edits(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    """Editing or removing tags must keep the user's scroll position instead of jumping to top."""
    library, page = workspace
    tag_a = library.get_or_create_tag("character", "hsr", "流萤")
    tag_b = library.get_or_create_tag("character", "hsr", "知更鸟")
    shas = []
    for index in range(60):
        sha = library.import_file(_image(tmp_path / f"img-{index:02}.png", (index * 3, 90, 160))).asset.sha256
        shas.append(sha)
    library.apply_batch(shas, present=[tag_a.id, tag_b.id])

    page.resize(1000, 620)
    page.show()
    page.refresh_catalog()
    _wait(lambda: page.grid.count() == 60 and not page.busy)

    bar = page.grid.verticalScrollBar()
    assert bar.maximum() > 200
    target_scroll = bar.maximum() // 2
    bar.setValue(target_scroll)
    _wait(lambda: bar.value() == target_scroll)

    # Remove a tag from a tile far down in the gallery (without selecting item 0).
    page._remove_tile_tag(shas[35], tag_a.id)
    _wait(lambda: tag_a.id not in library.get_annotations(shas[35]) and not page.busy)
    assert bar.value() == target_scroll

    # Add the tag back via bulk edit; scroll position must still stay put.
    page.apply_bulk((shas[35],), BulkEdit(present=(tag_a.id,)))
    _wait(lambda: tag_a.id in library.get_annotations(shas[35]) and not page.busy)
    assert bar.value() == target_scroll

    # Changing a filter should reset scroll to the top of the new results.
    page.source_query.setText("img-5")
    _wait(lambda: page.grid.count() == 10 and not page.busy)
    assert bar.value() == 0


def test_removing_last_tag_from_output_image_dismisses_it_from_output(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    """When all tags are removed from an Output image, remove it from Output automatically."""
    library, page = workspace
    tag_a = library.get_or_create_tag("character", "hsr", "流萤")
    tag_b = library.get_or_create_tag("character", "hsr", "知更鸟")
    sha = library.import_file(
        _image(tmp_path / "pred.png", "red"), source_kind="workflow_input"
    ).asset.sha256
    library.record_suggestions(
        sha,
        model_version="m1",
        threshold_version="t1",
        scores={tag_a.id: 0.95, tag_b.id: 0.92},
        to_output=True,
    )

    page.open_output()
    _wait(lambda: page.grid.count() == 1 and not page.busy)

    # Removing one of two tags keeps the image in Output with the remaining tag.
    page._remove_tile_tag(sha, tag_a.id)
    _wait(lambda: not page.busy)
    assert [asset.sha256 for asset in library.list_assets(output_view="all")] == [sha]
    assert page.grid.count() == 1

    # Removing the final tag immediately removes the image from Output.
    page._remove_tile_tag(sha, tag_b.id)
    _wait(lambda: not page.busy and page.grid.count() == 0)
    assert library.list_assets(output_view="all") == []

    # Future inference can re-admit the image to Output.
    library.record_suggestions(
        sha,
        model_version="m2",
        threshold_version="t1",
        scores={tag_a.id: 0.95},
        to_output=True,
    )
    assert [asset.sha256 for asset in library.list_assets(output_view="all")] == [sha]


def test_gallery_sorts_by_tag_and_blank_click_or_reclick_clears_tag_filter(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    """Sort gallery assets by primary tag, allow re-click unselect, and clear tags on blank click."""
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    library, page = workspace
    tag_b = library.get_or_create_tag("character", "hsr", "Beta")
    tag_a = library.get_or_create_tag("character", "hsr", "Alpha")
    tag_c = library.get_or_create_tag("character", "hsr", "Gamma")
    sha_c = library.import_file(_image(tmp_path / "01_c.png", "red")).asset.sha256
    sha_b = library.import_file(_image(tmp_path / "02_b.png", "green")).asset.sha256
    sha_a = library.import_file(_image(tmp_path / "03_a.png", "blue")).asset.sha256
    library.apply_batch((sha_c,), present=(tag_c.id,), state="archived")
    library.apply_batch((sha_b,), present=(tag_b.id,), state="archived")
    library.apply_batch((sha_a,), present=(tag_a.id,), state="archived")

    # Even though 01_c was imported first (and has lowest name), Alpha -> Beta -> Gamma order wins.
    ordered = [a.sha256 for a in library.list_assets(tag_group="hsr")]
    assert ordered == [sha_a, sha_b, sha_c]

    page.show()
    page.refresh_catalog()
    page.tags_panel.select_group("hsr")
    _wait(lambda: not page.busy and page.grid.count() == 3)
    assert page.tags_panel.filter_group == "hsr"

    # Clicking tag A selects it; clicking tag A again unselects it while keeping group "hsr".
    page.tags_panel.tag_buttons[tag_a.id].click()
    assert page.tags_panel.filter_ids == (tag_a.id,)
    assert page.tags_panel.filter_group == "hsr"

    page.tags_panel.tag_buttons[tag_a.id].click()
    assert page.tags_panel.filter_ids == ()
    assert page.tags_panel.filter_group == "hsr"

    # Multi-select tags, then click blank space in the tag flow -> clears tags, keeps group "hsr".
    page.tags_panel.select_filter_tags((tag_a.id, tag_b.id))
    assert set(page.tags_panel.filter_ids) == {tag_a.id, tag_b.id}
    QTest.mouseClick(
        page.tags_panel._tags_flow.viewport(),
        Qt.MouseButton.LeftButton,
        pos=QPoint(
            page.tags_panel._tags_flow.viewport().width() - 4,
            page.tags_panel._tags_flow.viewport().height() - 4,
        ),
    )
    assert page.tags_panel.filter_ids == ()
    assert page.tags_panel.filter_group == "hsr"


def test_gallery_left_click_single_select_and_middle_click_multi_select(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    """Left-click single-selects a tile while middle-click toggles multi-selection."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    library, page = workspace
    sha1 = library.import_file(_image(tmp_path / "m1.png", "red")).asset.sha256
    sha2 = library.import_file(_image(tmp_path / "m2.png", "green")).asset.sha256
    sha3 = library.import_file(_image(tmp_path / "m3.png", "blue")).asset.sha256
    library.apply_batch((sha1, sha2, sha3), state="archived")

    page.show()
    page.refresh_catalog()
    _wait(lambda: not page.busy and page.grid.count() == 3)
    QApplication.processEvents()

    def _center(row: int) -> object:
        item = page.grid.item(row)
        page.grid.scrollToItem(item)
        return page.grid.visualItemRect(item).center()

    # Left-click selects only the clicked tile.
    QTest.mouseClick(page.grid.viewport(), Qt.MouseButton.LeftButton, pos=_center(0))
    assert page.grid.selectedItems() == [page.grid.item(0)]

    QTest.mouseClick(page.grid.viewport(), Qt.MouseButton.LeftButton, pos=_center(1))
    assert page.grid.selectedItems() == [page.grid.item(1)]

    # Middle-click toggles additional tiles into/out of the selection.
    QTest.mouseClick(page.grid.viewport(), Qt.MouseButton.MiddleButton, pos=_center(0))
    QTest.mouseClick(page.grid.viewport(), Qt.MouseButton.MiddleButton, pos=_center(2))
    assert {page.grid.row(i) for i in page.grid.selectedItems()} == {0, 1, 2}

    QTest.mouseClick(page.grid.viewport(), Qt.MouseButton.MiddleButton, pos=_center(0))
    assert {page.grid.row(i) for i in page.grid.selectedItems()} == {1, 2}


def test_gallery_delete_button_confirm_cancel_trash_and_restore(
    workspace: tuple[Library, LibraryPage], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Trash selected images via the red delete icon beside zoom controls and auto-restore on Refresh."""
    import json

    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    from astratag.library.original_import import register_original_dataset

    trashed_dir = tmp_path / "recycle_bin"
    trashed_dir.mkdir()
    trashed_map: dict[Path, Path] = {}

    def fake_send2trash(raw_path: str) -> None:
        src = Path(raw_path)
        dst = trashed_dir / src.name
        shutil.move(str(src), str(dst))
        trashed_map[src] = dst

    monkeypatch.setattr("astratag.library.deletion.send2trash", fake_send2trash)
    monkeypatch.setattr("astratag.library.deletion.recycle_bin_available", lambda: True)
    monkeypatch.setattr("astratag.gui.library.archiving.recycle_bin_available", lambda: True)

    library, page = workspace
    ds_root = tmp_path / "datasets"
    (ds_root / "hsr" / "Robin").mkdir(parents=True)
    img1 = _image(ds_root / "hsr" / "Robin" / "r1.png", "red")
    img2 = _image(ds_root / "hsr" / "Robin" / "r2.png", "blue")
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
    register_original_dataset(library, ds_root, mapping)
    robin = library.get_or_create_tag("character", "hsr", "Robin")
    sha1 = library.list_assets(source_query="r1.png")[0].sha256
    sha2 = library.list_assets(source_query="r2.png")[0].sha256

    page.show()
    page.refresh_catalog()
    _wait(lambda: not page.busy and page.grid.count() == 2)
    assert not page.delete_assets_button.isEnabled()

    # Select r1.png -> delete button becomes enabled.
    row1 = _item_hashes(page).index(sha1)
    page.grid.item(row1).setSelected(True)
    _wait(lambda: page.delete_assets_button.isEnabled())

    seen_dialogs: list[str] = []

    def trigger_delete(button_prefix: str) -> None:
        def answer() -> None:
            dialog = QApplication.activeModalWidget()
            if not isinstance(dialog, QMessageBox):
                return
            seen_dialogs.append(dialog.text())
            target = next(
                (btn for btn in dialog.buttons() if btn.text().startswith(button_prefix)), None
            )
            assert target is not None
            target.click()

        QTimer.singleShot(20, answer)
        page.delete_assets_button.click()

    # 1. Cancel keeps everything untouched.
    trigger_delete("取消")
    _wait(lambda: len(seen_dialogs) == 1 and not page.busy)
    assert img1.is_file()
    assert page.grid.count() == 2
    assert library.tag_counts() == {robin.id: 2}

    # 2. Confirm moves r1.png to Recycle Bin and removes it from gallery & tag counts.
    trigger_delete("移入回收站")
    _wait(lambda: len(seen_dialogs) == 2 and not page.busy and page.grid.count() == 1)
    assert not img1.exists()
    assert img2.is_file()
    assert _item_hashes(page) == [sha2]
    assert library.get_asset(sha1).state == "excluded"
    assert library.tag_counts() == {robin.id: 1}
    assert not page.undo_button.isEnabled()

    # 3. Restore r1.png from Recycle Bin and click Refresh -> automatically recovers image and tag.
    shutil.move(str(trashed_map.pop(img1)), str(img1))
    page.refresh_catalog()
    _wait(lambda: not page.busy and page.grid.count() == 2)
    assert set(_item_hashes(page)) == {sha1, sha2}
    assert library.get_asset(sha1).state == "archived"
    assert library.tag_counts() == {robin.id: 2}
    assert "自动恢复" in page.status.text()


def test_sync_originals_blocks_concurrent_mutations(
    workspace: tuple[Library, LibraryPage], tmp_path: Path
) -> None:
    """Syncing or deleting must disable and guard against all overlapping catalog/FS mutations."""
    library, page = workspace
    _wait(lambda: not page.busy)
    assert page.sync_originals_button.isEnabled()

    # Load one asset so editor controls and undo state are exercised too.
    img = tmp_path / "sample.png"
    Image.new("RGB", (32, 32), "orange").save(img)
    asset = library.import_file(img).asset
    robin = library.get_or_create_tag("character", "hsr", "Robin")
    library.apply_batch((asset.sha256,), present=(robin.id,))
    page.refresh_catalog()
    _wait(lambda: not page.busy and page.grid.count() == 1)
    page.grid.setCurrentRow(0)
    page.grid.item(0).setSelected(True)
    _wait(lambda: not page.busy)
    assert page.undo_button.isEnabled()
    assert page.editor.isEnabled()

    page._archiving = True
    page._update_gallery_controls()
    assert not page.sync_originals_button.isEnabled()
    page._sync_originals()
    assert not page._syncing

    page._archiving = False
    for flag in ("_syncing", "_deleting_assets"):
        setattr(page, flag, True)
        page._update_gallery_controls()
        assert not page.sync_originals_button.isEnabled()
        assert not page.delete_assets_button.isEnabled()
        assert not page.bulk_button.isEnabled()
        assert not page.editor.isEnabled()
        assert not page.import_files_button.isEnabled()
        assert not page.import_folder_button.isEnabled()
        assert not page.undo_button.isEnabled()
        assert not page.tags_panel.new_group_button.isEnabled()
        # Direct handler calls must also no-op while mutating.
        page.start_import((img,))
        assert page._import_cancel is None
        page._mark_out_of_tag()
        assert library.get_annotations(asset.sha256) == {robin.id: "present"}
        setattr(page, flag, False)

    page._update_gallery_controls()
    assert page.sync_originals_button.isEnabled()
    assert page.editor.isEnabled()
    assert page.import_files_button.isEnabled()
    assert page.undo_button.isEnabled()


def test_library_page_default_project_root_resolves_to_repo_root(tmp_path: Path) -> None:
    """Default project_root on LibraryPage must point to the repository root, not astratag/gui."""
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    library = Library(tmp_path / "library")
    page = LibraryPage(library)
    try:
        _wait(lambda: not page.busy)
        repo_root = Path(__file__).resolve().parents[1]
        assert page._input_root == repo_root / "input"
        assert page._out_of_tag_root == repo_root / "datasets"
    finally:
        page.prepare_close()
        _wait(lambda: not page.busy)
        page.close()
        page.deleteLater()
        QApplication.processEvents()
