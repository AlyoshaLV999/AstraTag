"""Check modifier-based source filtering and stable count refreshes."""

from __future__ import annotations

import os
from itertools import pairwise

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from astratag.gui.widgets.tag_panels import TagPanel
from astratag.library import Library, Tag
from astratag.library.models import OUT_OF_TAG, PENDING_REVIEW_GROUP


def test_long_tag_lists_scroll_and_groups_fit_within_four_rows() -> None:
    app = QApplication.instance() or QApplication([])
    source = TagPanel()
    tags = [
        Tag(i, "character", "band", f"Long character tag number {i:02}", True) for i in range(1, 26)
    ]
    groups = ["band", "gi", "hi3", "hsr", "other", "persona5", "pixiv", "solo", "wx", "zzz"]
    source.set_catalog(groups, tags)
    source.resize(415, 260)
    source.show()
    QTest.qWait(40)
    flow = source._tags_flow
    assert any(flow.viewport().rect().contains(button.geometry()) for button in flow._buttons)
    assert flow.verticalScrollBar().maximum() > 0
    group_flow = source._groups_flow
    assert 1 <= len({button.y() for button in group_flow._buttons}) <= 4
    assert group_flow.verticalScrollBar().maximum() == 0
    source.close()
    app.processEvents()


def test_single_exact_double_inclusive_and_keyboard_steps() -> None:
    """Single clicks narrow immediately and double-clicks accumulate inclusive filters."""
    app = QApplication.instance() or QApplication([])
    panel = TagPanel()
    panel.set_catalog(
        ["band"],
        [
            Tag(1, "character", "band", "Alice", True),
            Tag(2, "character", "band", "Bob", True),
        ],
    )
    panel.resize(700, 130)
    panel.show()
    app.processEvents()
    panel.select_filter_tags((1, 2))
    QTest.mouseClick(
        panel.tag_buttons[1], Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier
    )
    assert panel.filter_ids == (1,)
    assert panel.exact_tag_id == 1
    assert "仅此标签" in panel.tag_buttons[1].toolTip()
    QTest.mouseClick(panel.tag_buttons[2], Qt.MouseButton.LeftButton)
    assert panel.filter_ids == (2,) and panel.exact_tag_id == 2
    QTest.mouseDClick(panel.tag_buttons[2], Qt.MouseButton.LeftButton)
    assert panel.filter_ids == (1, 2)
    assert panel.exact_tag_id is None
    assert "仅此标签" not in panel.tag_buttons[1].toolTip()
    panel.step_filter(1)
    assert panel.filter_ids == (1,) and panel.exact_tag_id == 1
    panel.close()
    panel.deleteLater()
    app.processEvents()


def test_tag_count_update_preserves_focus_and_exact_selection() -> None:
    """Refreshing counts updates existing button captions without recreating them."""
    app = QApplication.instance() or QApplication([])
    panel = TagPanel()
    panel.set_catalog(
        ["band"],
        [
            Tag(1, "character", "band", "Alice", True),
            Tag(2, "character", "band", "Bob", True),
        ],
    )
    panel.set_counts({1: 3, 2: 1}, output_counts=None, pending_counts=None)
    panel.resize(700, 130)
    panel.show()
    app.processEvents()
    panel.select_filter_tags((1,), exact=1)
    button = panel.tag_buttons[1]
    button.setFocus()
    app.processEvents()
    focused = app.focusWidget()
    panel.set_counts({1: 9, 2: 3}, output_counts=None, pending_counts=None)
    app.processEvents()
    assert panel.tag_buttons[1] is button
    assert app.focusWidget() is focused
    assert panel.exact_tag_id == 1
    assert button.text() == "Alice (9)"
    assert "仅此标签" in button.toolTip()
    assert panel.tag_buttons[2].text() == "Bob (3)"
    assert panel.tag_buttons[2].property("tagRelated")
    panel.set_counts({1: 9}, output_counts=None, pending_counts=None)
    assert panel.tag_buttons[2].text() == "Bob (0)"
    assert not panel.tag_buttons[2].property("tagRelated")
    panel.close()
    panel.deleteLater()
    app.processEvents()


def test_target_initial_index_jumps_without_changing_selected_tag() -> None:
    """Use the legacy pinyin buckets and keep the current destination when jumping."""
    app = QApplication.instance() or QApplication([])
    panel = TagPanel()
    panel.set_tagging(True)
    panel.set_catalog(
        ["band", "zzz"],
        [
            Tag(1, "character", "band", "千早爱音", True),
            Tag(2, "character", "band", "Alice", True),
            Tag(3, "character", "band", "3号", True),
            Tag(4, "character", "zzz", "耀嘉音", True),
            Tag(5, "character", "zzz", "朱鸢", True),
            Tag(6, "character", "zzz", "青衣", True),
        ],
    )
    panel.resize(220, 150)
    panel.show()
    app.processEvents()
    assert list(panel._letter_buttons) == ["A", "Q", "Y", "Z", "#"]
    positions = [button.pos() for button in panel._letter_buttons.values()]
    assert len({position.x() for position in positions}) == 1
    assert all(first.y() < second.y() for first, second in pairwise(positions))
    panel.tag_buttons[2].click()
    panel._letter_buttons["Z"].click()
    assert panel._tags_flow.verticalScrollBar().value() > 0
    assert panel._letter_buttons["Z"].isChecked()
    assert panel._tags_flow.section_rect("Z").isValid()
    assert panel.target_tag is not None and panel.target_tag.id == 2

    panel.select_target_group("zzz")
    app.processEvents()
    assert list(panel._letter_buttons) == ["Q", "Y", "Z"]
    assert panel.target_tag is None
    panel.close()
    panel.deleteLater()
    app.processEvents()


def test_pending_folders_are_read_only_gallery_filters() -> None:
    app = QApplication.instance() or QApplication([])
    source = TagPanel()
    groups = ("hsr", PENDING_REVIEW_GROUP)
    tags = (
        Tag(1, "character", "hsr", "Robin", True),
        Tag(2, "collection", PENDING_REVIEW_GROUP, "hsr/robinabi", True),
        Tag(3, "collection", PENDING_REVIEW_GROUP, "zzz/robinabi", True),
        Tag(4, "collection", PENDING_REVIEW_GROUP, ".", True),
    )
    source.set_catalog(groups, tags)
    assert set(source.tag_buttons) == {1}
    assert PENDING_REVIEW_GROUP in source._dataset_buttons
    assert not source._dataset_buttons[PENDING_REVIEW_GROUP].acceptDrops()
    source._tab_group.button(1).click()
    assert set(source.tag_buttons) == {1}
    assert PENDING_REVIEW_GROUP not in source._dataset_buttons
    source._tab_group.button(0).click()
    source.select_filter_group(PENDING_REVIEW_GROUP)
    source.set_counts({2: 8, 4: 3}, pending_counts={2: 8, 4: 3}, output_counts=None)
    assert set(source.tag_buttons) == {2, 4}
    assert source.tag_buttons[2].text() == "robinabi (8)"
    assert source.tag_buttons[2].toolTip().startswith("hsr/robinabi")
    assert source.tag_buttons[4].text() == "根目录 (3)"
    assert source.tag_buttons[2].contextMenuPolicy() != Qt.ContextMenuPolicy.CustomContextMenu

    source.set_counts({2: 8, 3: 2}, pending_counts={2: 8, 3: 2}, output_counts=None)
    assert source.tag_buttons[2].accessibleName().startswith("hsr/robinabi")
    assert source.tag_buttons[3].accessibleName().startswith("zzz/robinabi")
    source.select_filter_tags((2,))
    source.set_counts({3: 2}, pending_counts={3: 2}, output_counts=None)
    assert source.filter_ids == (2,)
    assert source.tag_buttons[2].text() == "robinabi (0)"
    source.deleteLater()
    app.processEvents()


def test_middle_click_tag_group_toggles_multi_group_inclusion() -> None:
    app = QApplication.instance() or QApplication([])
    panel = TagPanel()
    panel.set_catalog(
        ["band", "hsr", "zzz", OUT_OF_TAG],
        [
            Tag(1, "character", "band", "Anon", True),
            Tag(2, "character", "hsr", "Robin", True),
            Tag(3, "character", "zzz", "Miyabi", True),
            Tag(4, "character", "", OUT_OF_TAG, True),
        ],
    )
    panel.resize(700, 220)
    panel.show()
    app.processEvents()

    # Middle-click one group directly from all-groups view.
    QTest.mouseClick(panel._dataset_buttons["band"], Qt.MouseButton.MiddleButton)
    assert panel.filter_group is None
    assert panel.included_groups == ("band",)
    assert set(panel.tag_buttons) == {1}
    assert panel._dataset_buttons["band"].property("groupIncluded") is True

    # Middle-click a second group and OUT_OF_TAG to accumulate included groups.
    QTest.mouseClick(panel._dataset_buttons["hsr"], Qt.MouseButton.MiddleButton)
    QTest.mouseClick(panel._dataset_buttons[OUT_OF_TAG], Qt.MouseButton.MiddleButton)
    assert panel.included_groups == (OUT_OF_TAG, "band", "hsr")
    assert set(panel.tag_buttons) == {1, 2, 4}

    # Right-clicking an included group switches it to excluded; middle-clicking restores inclusion.
    panel.toggle_exclude_group("hsr")
    assert panel.included_groups == (OUT_OF_TAG, "band")
    assert panel.excluded_groups == ("hsr",)
    QTest.mouseClick(panel._dataset_buttons["hsr"], Qt.MouseButton.MiddleButton)
    assert panel.included_groups == (OUT_OF_TAG, "band", "hsr")
    assert panel.excluded_groups == ()

    # Middle-clicking an already-included group toggles it off.
    QTest.mouseClick(panel._dataset_buttons[OUT_OF_TAG], Qt.MouseButton.MiddleButton)
    assert panel.included_groups == ("band", "hsr")
    assert set(panel.tag_buttons) == {1, 2}

    # Left-clicking a single group clears multi-group inclusion, and middle-clicking another promotes both.
    QTest.mouseClick(panel._dataset_buttons["zzz"], Qt.MouseButton.LeftButton)
    assert panel.filter_group == "zzz"
    assert panel.included_groups == ()
    QTest.mouseClick(panel._dataset_buttons["band"], Qt.MouseButton.MiddleButton)
    assert panel.filter_group is None
    assert panel.included_groups == ("band", "zzz")
    assert set(panel.tag_buttons) == {1, 3}

    # Clear button clears included groups as well.
    panel.clear_button.click()
    assert panel.included_groups == ()
    assert set(panel.tag_buttons) == {1, 2, 3, 4}

    # Tagging mode supports independent middle-click group inclusion.
    panel.set_tagging(True)
    QTest.mouseClick(panel._dataset_buttons["hsr"], Qt.MouseButton.MiddleButton)
    QTest.mouseClick(panel._dataset_buttons["zzz"], Qt.MouseButton.MiddleButton)
    assert panel.included_target_groups == ("hsr", "zzz")
    assert panel.included_groups == ()
    assert set(panel.tag_buttons) == {2, 3}

    panel.close()
    panel.deleteLater()
    app.processEvents()


def test_catalog_included_tag_groups_filters_assets_and_counts(tmp_path: Path) -> None:
    from PIL import Image

    catalog = Library(tmp_path)
    band_tag = catalog.get_or_create_tag("character", "band", "Anon")
    hsr_tag = catalog.get_or_create_tag("character", "hsr", "Robin")
    zzz_tag = catalog.get_or_create_tag("character", "zzz", "Miyabi")

    shas: list[str] = []
    for index, color in enumerate(((255, 0, 0), (0, 255, 0), (0, 0, 255))):
        img_path = tmp_path / f"img_{index}.png"
        Image.new("RGB", (8, 8), color=color).save(img_path)
        shas.append(catalog.import_file(img_path).asset.sha256)
    sha_band, sha_hsr, sha_zzz = shas
    catalog.apply_batch([sha_band], present=[band_tag.id], state="archived")
    catalog.apply_batch([sha_hsr], present=[hsr_tag.id], state="archived")
    catalog.apply_batch([sha_zzz], present=[zzz_tag.id], state="archived")

    found = catalog.list_assets(included_tag_groups=("band", "hsr"))
    assert {asset.sha256 for asset in found} == {sha_band, sha_hsr}
    counts = catalog.tag_counts(included_tag_groups=("band", "hsr"))
    assert counts == {band_tag.id: 1, hsr_tag.id: 1}

