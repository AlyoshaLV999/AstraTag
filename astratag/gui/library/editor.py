"""The manual library's label picker and annotation drafts."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass, field

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...library import Library, Tag

TAG_KINDS = {"character": "人物", "work": "作品", "collection": "集合"}
RATINGS = {"unknown": "未知", "sfw": "SFW", "nsfw": "NSFW"}
STATES = {"unlabeled": "未标注", "review": "未归档", "archived": "已归档", "excluded": "已排除"}
LABEL_STATES = {"present": "出现", "absent": "确认未出现", None: "未知"}


def tag_text(tag: Tag) -> str:
    """Disambiguate equally named tags by kind and namespace."""
    namespace = f" / {tag.namespace}" if tag.namespace else ""
    return f"{tag.name} · {TAG_KINDS.get(tag.kind, tag.kind)}{namespace}"


def line_edit(hint: str, name: str) -> QLineEdit:
    """Create a named search field with a visible hint."""
    field = QLineEdit()
    field.setPlaceholderText(hint)
    field.setAccessibleName(name)
    field.setClearButtonEnabled(True)
    return field


class CurrentImageTags(QWidget):
    """Display saved positive labels on the last selected image."""

    remove_requested = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.title = QLabel("当前图片标签")
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setObjectName("currentImageTagTitle")
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.strip = QScrollArea()
        self.strip.setObjectName("currentImageTagStrip")
        self.strip.setAccessibleName("当前图片的标签")
        self.strip.setWidgetResizable(True)
        self.strip.setFixedHeight(34)
        self.strip.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.strip.horizontalScrollBar().rangeChanged.connect(self._resize_strip)
        content = QWidget()
        content.setObjectName("currentImageTagSurface")
        self._chips = QHBoxLayout(content)
        self._chips.setContentsMargins(4, 2, 4, 2)
        self._chips.setSpacing(5)
        self.strip.setWidget(content)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        layout.addWidget(self.title)
        layout.addWidget(self.strip)
        self.show_tags(None)

    def show_tags(
        self,
        image_name: str | None,
        tags: Iterable[Tag] = (),
        *,
        model_tags: frozenset[int] = frozenset(),
    ) -> None:
        """Replace the strip with the current image name and removable labels."""
        self.title.setText(
            "当前图片标签"
            if image_name is None
            else f"当前图片标签 · {image_name[:18]}{'…' if len(image_name) > 18 else ''}"
        )
        self.title.setToolTip(image_name or "")
        while self._chips.count():
            item = self._chips.takeAt(0)
            if (widget := item.widget()) is not None:
                widget.hide()
                widget.deleteLater()
        for tag in tags:
            chip = QWidget()
            chip.setObjectName("assignedTag")
            parts = QHBoxLayout(chip)
            parts.setContentsMargins(5, 0, 3, 0)
            parts.setSpacing(4)
            label = QLabel(tag.name)
            label.setTextFormat(Qt.TextFormat.PlainText)
            if tag.id in model_tags:
                label.setObjectName("secondaryLabel")
                label.setToolTip(f"{tag_text(tag)} · 模型自动标注")
            else:
                label.setToolTip(tag_text(tag))
            remove = QToolButton()
            remove.setText("×")
            remove.setObjectName("removeAssignedTag")
            remove.setProperty("tag_id", tag.id)
            remove.setToolTip(f"从当前图片移除 {tag_text(tag)}")
            remove.setAccessibleName(remove.toolTip())
            remove.clicked.connect(
                lambda _checked=False, tag_id=tag.id: self.remove_requested.emit(tag_id)
            )
            parts.addWidget(label)
            parts.addWidget(remove)
            self._chips.addWidget(chip)
        if not self._chips.count():
            label = QLabel("选择图片查看标签" if image_name is None else "暂无标签")
            label.setObjectName("secondaryLabel")
            self._chips.addWidget(label)
        self._chips.addStretch(1)
        content = self.strip.widget()
        content.setMinimumWidth(self._chips.minimumSize().width())

    def _resize_strip(self, _minimum: int, maximum: int) -> None:
        self.strip.setFixedHeight(46 if maximum else 34)


class TagSelection(QWidget):
    """Check tags across searches without dropping hidden selections."""

    def __init__(
        self,
        library: Library,
        selected_ids: tuple[int, ...] = (),
        *,
        allowed_ids: frozenset[int] | None = None,
    ) -> None:
        super().__init__()
        self.library = library
        self._allowed_ids = allowed_ids
        self._selected = set(selected_ids)
        if allowed_ids is not None:
            self._selected.intersection_update(allowed_ids)
        self.search = line_edit("搜索名称或别名", "搜索标签")
        self.items = QListWidget()
        self.items.setAccessibleName("选择标签")
        self.total = QLabel()
        self.total.setObjectName("secondaryLabel")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.search)
        layout.addWidget(self.items, 1)
        layout.addWidget(self.total)
        self._search_timer = QTimer(self)
        self._search_timer.setInterval(140)
        self._search_timer.setSingleShot(True)
        self._search_timer.timeout.connect(self._refresh)
        self.search.textChanged.connect(self._search_timer.start)
        self.items.itemChanged.connect(self._changed)
        self._refresh()

    def selected_ids(self) -> tuple[int, ...]:
        """Return all checked tag IDs, even if the search hides them."""
        return tuple(sorted(self._selected))

    def _refresh(self) -> None:
        try:
            tags = self.library.list_tags(query=self.search.text().strip() or None)
        except (OSError, ValueError, sqlite3.Error) as error:
            logging.getLogger(__name__).warning("读取标签失败：%s", error)
            self.items.clear()
            self.total.setText("读取标签失败，请重试搜索。")
            return
        with QSignalBlocker(self.items):
            self.items.clear()
            for tag in tags:
                if self._allowed_ids is not None and tag.id not in self._allowed_ids:
                    continue
                item = QListWidgetItem(tag_text(tag), self.items)
                item.setData(Qt.ItemDataRole.UserRole, tag.id)
                state = (
                    Qt.CheckState.Checked if tag.id in self._selected else Qt.CheckState.Unchecked
                )
                item.setCheckState(state)
        self._update_count()

    def _changed(self, item: QListWidgetItem) -> None:
        tag_id = int(item.data(Qt.ItemDataRole.UserRole))
        if item.checkState() == Qt.CheckState.Checked:
            self._selected.add(tag_id)
        else:
            self._selected.discard(tag_id)
        self._update_count()

    def _update_count(self) -> None:
        self.total.setText(f"已选 {len(self._selected)} 个标签 · 列出 {self.items.count()} 个")


def dialog_buttons(dialog: QDialog) -> QDialogButtonBox:
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
    )
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText("确定")
    buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    return buttons


class NewTagDialog(QDialog):
    """Collect the type and name of a label in the chosen target group."""

    def __init__(self, parent: QWidget, namespace: str) -> None:
        super().__init__(parent)
        self.setWindowTitle("新建标签")
        self.kind = QComboBox()
        for key, name in TAG_KINDS.items():
            self.kind.addItem(name, key)
        self.name = line_edit("例如 三月七", "标签名称")
        group = QLabel(namespace)
        group.setTextFormat(Qt.TextFormat.PlainText)
        fields = QFormLayout()
        fields.addRow("目标分组", group)
        fields.addRow("类型", self.kind)
        fields.addRow("名称", self.name)
        buttons = dialog_buttons(self)
        confirm = buttons.button(QDialogButtonBox.StandardButton.Ok)
        confirm.setEnabled(False)
        self.name.textChanged.connect(lambda value: confirm.setEnabled(bool(value.strip())))
        layout = QVBoxLayout(self)
        layout.addLayout(fields)
        layout.addWidget(buttons)
        self.name.setFocus()


@dataclass(slots=True)
class AnnotationDraft:
    """Edits to one asset, checked against the revision loaded into the editor."""

    revision: int
    annotations: dict[int, str]
    original_rating: str
    rating: str
    changes: dict[int, str | None] = field(default_factory=dict)
    model_tags: frozenset[int] = frozenset()

    @property
    def changed(self) -> bool:
        """Check whether the draft would change stored labels or rating."""
        return bool(self.changes or self.rating != self.original_rating)

    def set_labels(self, tag_ids: tuple[int, ...], value: str | None) -> None:
        """Store only differences from the baseline, including explicit clears."""
        for tag_id in tag_ids:
            if self.annotations.get(tag_id) == value and tag_id not in self.model_tags:
                self.changes.pop(tag_id, None)
            else:
                self.changes[tag_id] = value

    def label(self, tag_id: int) -> str | None:
        """Show draft edits in preference to the stored observation."""
        return self.changes.get(tag_id, self.annotations.get(tag_id))


class EditorTagList(QListWidget):
    """Display tri-state observations while making each write action explicit."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("libraryTagRows")
        self.setAccessibleName("图片标签及标注状态")
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setMinimumHeight(100)

    def selected_ids(self) -> tuple[int, ...]:
        """Return stable IDs for the currently selected label rows."""
        return tuple(int(item.data(Qt.ItemDataRole.UserRole)) for item in self.selectedItems())

    def show_tags(self, tags: list[Tag], draft: AnnotationDraft) -> None:
        """Refresh the labels, presenting known observations ahead of unknowns."""
        selected = set(self.selected_ids())
        position = self.verticalScrollBar().value()
        with QSignalBlocker(self):
            self.clear()
            for tag in sorted(
                tags, key=lambda tag: draft.label(tag.id) is None
            ):
                marker = LABEL_STATES.get(draft.label(tag.id), "未知")
                if tag.id in draft.model_tags and tag.id not in draft.changes:
                    marker = "模型标注"
                item = QListWidgetItem(f"{marker}    {tag_text(tag)}", self)
                item.setData(Qt.ItemDataRole.UserRole, tag.id)
                item.setSelected(tag.id in selected)
        self.verticalScrollBar().setValue(position)


def label_actions() -> tuple[QHBoxLayout, dict[str | None, QPushButton]]:
    """Build explicit positive, negative and reset actions for selected tags."""
    layout = QHBoxLayout()
    buttons = {
        "present": QPushButton("标为出现"),
        "absent": QPushButton("标为未出现"),
        None: QPushButton("重设未知"),
    }
    for button in buttons.values():
        layout.addWidget(button)
    return layout, buttons


@dataclass(frozen=True, slots=True)
class BulkEdit:
    """The single operation a user confirmed for the selected asset IDs."""

    present: tuple[int, ...] = ()
    clear: tuple[int, ...] = ()
    rating: str | None = None
    state: str | None = None
    group_id: str | None = None
    replace_present: bool = False


class BulkEditDialog(QDialog):
    """Preview the selection size and collect one reversible operation."""

    LABEL_OPERATIONS = ("add", "clear")

    def __init__(self, library: Library, count: int, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"批量编辑 · {count} 张图片")
        self.resize(460, 400)
        self.operation = QComboBox()
        self.operation.setAccessibleName("批量操作")
        for display, key in (
            ("添加标签为出现", "add"),
            ("移除标签并重设为未知", "clear"),
            ("修改内容分级", "rating"),
            ("设为已归档", "archived"),
            ("排除所选图片", "excluded"),
            ("分配到作品组", "group"),
            ("取消作品分组", "ungroup"),
        ):
            self.operation.addItem(display, key)
        self.selection = TagSelection(library)
        self.rating = QComboBox()
        self.rating.setAccessibleName("内容分级")
        for key, display in RATINGS.items():
            self.rating.addItem(display, key)
        self.group = line_edit("填写已有或新的作品组名称", "作品组名称")
        self.parameters = QStackedWidget()
        self.parameters.addWidget(self.selection)
        self.parameters.addWidget(self.rating)
        self.parameters.addWidget(self.group)
        empty = QLabel("此操作修改所选图片的图库记录。")
        empty.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.parameters.addWidget(empty)
        buttons = dialog_buttons(self)
        self.confirm = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.confirm.setText(f"应用到 {count} 张")

        layout = QVBoxLayout(self)
        layout.addWidget(self.operation)
        layout.addWidget(self.parameters, 1)
        layout.addWidget(buttons)
        self.operation.currentIndexChanged.connect(self._update)
        self.selection.items.itemChanged.connect(self._update)
        self.group.textChanged.connect(self._update)
        self._update()

    def _update(self) -> None:
        operation = self.operation.currentData()
        if operation in self.LABEL_OPERATIONS:
            self.parameters.setCurrentWidget(self.selection)
            self.confirm.setEnabled(bool(self.selection.selected_ids()))
        elif operation == "group":
            self.parameters.setCurrentWidget(self.group)
            self.confirm.setEnabled(bool(self.group.text().strip()))
        else:
            self.parameters.setCurrentIndex(1 if operation == "rating" else 3)
            self.confirm.setEnabled(True)

    def edit(self) -> BulkEdit:
        """Convert the confirmed form into library service arguments."""
        operation = self.operation.currentData()
        if operation == "add":
            return BulkEdit(present=self.selection.selected_ids())
        if operation == "clear":
            return BulkEdit(clear=self.selection.selected_ids())
        if operation == "rating":
            return BulkEdit(rating=self.rating.currentData())
        if operation in {"group", "ungroup"}:
            return BulkEdit(group_id=self.group.text().strip() if operation == "group" else "")
        return BulkEdit(state=operation)
