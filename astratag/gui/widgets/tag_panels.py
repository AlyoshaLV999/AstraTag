"""Group and tag selectors for manual archiving and training."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from unicodedata import normalize

from PySide6.QtCore import QMimeData, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QDrag, QKeySequence, QMouseEvent, QShortcut
from PySide6.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...library import Tag
from ...library.models import OUT_OF_TAG, PENDING_REVIEW_GROUP
from .common import get_first_letter
from .tag_widgets import (
    SELECTOR_STYLE,
    TAG_DRAG_FORMAT,
    BrowseTagButton,
    ButtonFlow,
    GroupDropButton,
    TargetTagButton,
    choice_button,
    heading,
)

_KIND_LABELS = {"character": "人物", "work": "作品", "collection": "集合"}


class RatingActions(QWidget):
    """Apply a rating using the target tag panel's double-click gesture."""

    activated = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.buttons: dict[str, QToolButton] = {}
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(heading("内容分级"))
        for rating in ("sfw", "nsfw"):
            label = rating.upper()
            button = choice_button(label, f"双击或按 Enter 将所选图片标为 {label}", target=True)
            assert isinstance(button, TargetTagButton)
            button.setCheckable(False)
            button.activated.connect(lambda value=rating: self.activated.emit(value))
            enter = QShortcut(QKeySequence("Return"), button)
            enter.setContext(Qt.ShortcutContext.WidgetShortcut)
            enter.activated.connect(button.activated)
            layout.addWidget(button)
            self.buttons[rating] = button
        layout.addStretch(1)
        self.setStyleSheet(SELECTOR_STYLE)


class TrainingGroups(QWidget):
    """Multi-select training namespaces using the archive's group buttons."""

    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.buttons: dict[str, QToolButton] = {}
        self.flow = ButtonFlow("暂无可选标签分组", max_rows=4)
        self.select_all = choice_button("全选")
        self.select_all.clicked.connect(self._toggle_all)
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(heading("训练分组"), 0, 0, Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self.select_all, 0, 1, Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self.flow, 0, 2)
        layout.setColumnStretch(2, 1)
        self.setStyleSheet(SELECTOR_STYLE)

    def selected(self) -> list[str]:
        return [group for group, button in self.buttons.items() if button.isChecked()]

    def set_groups(self, groups: Iterable[str]) -> None:
        choices = tuple(groups)
        if choices == tuple(self.buttons):
            return
        selected = self.selected()
        self.buttons = {}
        for group in choices:
            button = choice_button(group or "未分组")
            button.clicked.connect(self._selection_changed)
            self.buttons[group] = button
        self.flow.set_buttons(self.buttons.values())
        self.select(selected)

    def select(self, groups: Iterable[str]) -> None:
        selected = set(groups)
        for group, button in self.buttons.items():
            button.setChecked(group in selected)
        self._selection_changed()

    def _toggle_all(self, checked: bool) -> None:
        self.select(self.buttons if checked else ())

    def _selection_changed(self) -> None:
        self.select_all.setEnabled(bool(self.buttons))
        self.select_all.setChecked(bool(self.buttons) and len(self.selected()) == len(self.buttons))
        self.changed.emit()


def _search_key(text: str) -> str:
    return normalize("NFKC", text).casefold()


def _tag_group(tag: Tag) -> str:
    if tag.name.casefold() == OUT_OF_TAG.casefold() and not tag.namespace:
        return OUT_OF_TAG
    return tag.namespace


class TagPanel(QWidget):
    """Share one indexed catalog while retaining independent filter and tagging state."""

    filter_changed = Signal()
    target_changed = Signal()
    tag_activated = Signal()
    tag_appended = Signal()
    new_group_requested = Signal()
    tags_move_requested = Signal(object, str)
    tag_rename_requested = Signal(int)
    tag_delete_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._before_single: tuple[int, set[int]] | None = None
        self.tagging = False
        self.filter_group: str | None = None
        self.target_group: str | None = None
        self._filter_ids: set[int] = set()
        self._included_groups: set[str] = set()
        self._included_target_groups: set[str] = set()
        self._excluded_groups: set[str] = set()
        self._excluded_target_groups: set[str] = set()
        self.exact_tag_id: int | None = None
        self.output_view: str | int | None = None
        self._target_id: int | None = None
        self._groups: tuple[str, ...] = ()
        self._tags: dict[int, Tag] = {}
        self._search_keys: dict[int, str] = {}
        self._initials: dict[int, str] = {}
        self._counts: dict[int, int] | None = None
        self._output_counts: dict[int, int] = {}
        self._pending_folders: dict[int, int] | None = None
        self._searches = {False: "", True: ""}
        self._render_key: tuple[bool, bool, tuple[Tag, ...], str] | None = None
        self._group_names: tuple[str | None, ...] = ()
        self._dataset_buttons: dict[str | None, QToolButton] = {}
        self.tag_buttons: dict[int, QToolButton] = {}
        self._letter_buttons: dict[str, QToolButton] = {}
        self._tag_tooltips: dict[int, str] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        tabs = QHBoxLayout()
        tabs.setSpacing(4)
        tab_group = QButtonGroup(self)
        for tagging, text, tooltip in (
            (False, "筛选", "按标签分组和标签浏览图片"),
            (True, "打标", "为已选图片选择和应用标签"),
        ):
            button = choice_button(text, tooltip)
            button.setProperty("tagMode", True)
            button.setChecked(not tagging)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            button.clicked.connect(lambda _, mode=tagging: self.set_tagging(mode))
            tab_group.addButton(button, int(tagging))
            tabs.addWidget(button)
        self._tab_group = tab_group
        layout.addLayout(tabs)

        self._summary = QLabel()
        self._summary.setTextFormat(Qt.TextFormat.PlainText)
        self._summary.setObjectName("secondaryLabel")
        self._summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        layout.addWidget(self._summary)
        self.source_row = QWidget()
        source_layout = QHBoxLayout(self.source_row)
        source_layout.setContentsMargins(0, 0, 0, 0)
        source_layout.addWidget(heading("来源"))
        self.source_filter = QComboBox()
        self.source_filter.setAccessibleName("筛选来源")
        source_layout.addWidget(self.source_filter, 1)
        layout.addWidget(self.source_row)
        groups = QHBoxLayout()
        groups.addWidget(heading("标签分组"))
        groups.addStretch()
        self.new_group_button = choice_button("新建分组…")
        self.new_group_button.setProperty("tagGroup", True)
        self.new_group_button.setCheckable(False)
        self.new_group_button.clicked.connect(self.new_group_requested)
        groups.addWidget(self.new_group_button)
        layout.addLayout(groups)
        self._groups_flow = ButtonFlow("暂无标签分组", max_rows=4)
        self._groups_flow.setAccessibleName("标签分组")
        self._groups_flow.setProperty("tagScroll", True)
        layout.addWidget(self._groups_flow)

        search_row = QHBoxLayout()
        search_row.setSpacing(4)
        search_row.addWidget(heading("标签"))
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索标签或分组")
        self.search.setAccessibleName("在标签面板搜索")
        self.search.setClearButtonEnabled(True)
        self._search_timer = QTimer(self)
        self._search_timer.setInterval(100)
        self._search_timer.setSingleShot(True)
        self._search_timer.timeout.connect(self._render_tags)
        self.search.textChanged.connect(self._search_changed)
        search_row.addWidget(self.search, 1)
        self.clear_button = choice_button("清除筛选标签", "清除选中的筛选标签，保留分组和搜索")
        self.clear_button.setCheckable(False)
        self.clear_button.clicked.connect(self._clear_facets)
        search_row.addWidget(self.clear_button)
        layout.addLayout(search_row)

        indexed = QHBoxLayout()
        indexed.setSpacing(4)
        self._tags_flow = ButtonFlow("当前分组暂无标签")
        self._tags_flow.setAccessibleName("可选标签")
        self._tags_flow.setProperty("tagScroll", True)
        indexed.addWidget(self._tags_flow, 1)
        self._index = QScrollArea()
        self._index.setObjectName("archiveChoiceFlow")
        self._index.setAccessibleName("标签首字母索引")
        self._index.setWidgetResizable(True)
        self._index.setProperty("tagScroll", True)
        self._index.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._index.hide()
        indexed.addWidget(self._index)
        layout.addLayout(indexed, 1)
        self._tags_flow.blank_clicked.connect(self._clear_tag_selection)
        self._groups_flow.blank_clicked.connect(self._clear_tag_selection)
        self.setStyleSheet(SELECTOR_STYLE)
        self._render()

    @property
    def filter_ids(self) -> tuple[int, ...]:
        """Return explicitly selected confirmed or pending-folder facets."""
        return tuple(sorted(self._filter_ids))

    @property
    def included_groups(self) -> tuple[str, ...]:
        """Return tag groups currently included in multi-group gallery filtering."""
        return tuple(sorted(self._included_groups))

    @property
    def included_target_groups(self) -> tuple[str, ...]:
        """Return tag groups currently included in the multi-group tagging tag list."""
        return tuple(sorted(self._included_target_groups))

    @property
    def excluded_groups(self) -> tuple[str, ...]:
        """Return tag groups currently excluded from gallery filtering."""
        return tuple(sorted(self._excluded_groups))

    @property
    def excluded_target_groups(self) -> tuple[str, ...]:
        """Return tag groups currently excluded from the tagging tag list."""
        return tuple(sorted(self._excluded_target_groups))

    @property
    def active_renamable_group(self) -> str | None:
        """Return the single selected tag group if it can be renamed with F2."""
        group = self.target_group if self.tagging else self.filter_group
        if group in (None, OUT_OF_TAG, PENDING_REVIEW_GROUP):
            return None
        included = self._included_target_groups if self.tagging else self._included_groups
        excluded = self._excluded_target_groups if self.tagging else self._excluded_groups
        if included or excluded:
            return None
        return group

    @property
    def target_tag(self) -> Tag | None:
        """Return the pending destination for batch tagging."""
        return self._tags.get(self._target_id) if self._target_id is not None else None

    @property
    def _group(self) -> str | None:
        return self.target_group if self.tagging else self.filter_group

    def set_tagging(self, tagging: bool) -> None:
        """Switch the controls without refreshing the gallery or changing selections."""
        if tagging == self.tagging:
            return
        self.tagging = tagging
        self.source_row.setVisible(not tagging)
        self._tab_group.button(int(tagging)).setChecked(True)
        self.search.setText(self._searches[tagging])
        self._search_timer.stop()
        self._render()
        selected = next(
            (button for button in self.tag_buttons.values() if button.isChecked()), None
        )
        if selected is not None:
            self._tags_flow.reveal(selected)
        self.target_changed.emit()

    def set_catalog(self, groups: Iterable[str], tags: Iterable[Tag]) -> None:
        """Replace available tags and discard selections made unavailable by edits."""
        self._groups = tuple(groups)
        updated = {tag.id: tag for tag in tags if tag.active}
        if updated != self._tags:
            self._search_keys = {
                tag.id: _search_key(
                    f"{tag.name} {tag.namespace} {_KIND_LABELS.get(tag.kind, tag.kind)}"
                )
                for tag in updated.values()
            }
            self._initials = {
                tag.id: get_first_letter(self._display_name(tag))
                for tag in updated.values()
            }
            self._tags = updated
            self._render_key = None
        if self.filter_group is not None and self.filter_group not in self._groups:
            self.filter_group = None
            self._filter_ids.clear()
            self._counts = None
            self._output_counts = {}
        if self.target_group not in self._groups:
            self.target_group = None
        self._included_groups.intersection_update(self._groups)
        self._included_target_groups.intersection_update(self._groups)
        self._excluded_groups.intersection_update(self._groups)
        self._excluded_target_groups.intersection_update(self._groups)
        self._filter_ids.intersection_update(self._mode_eligible_ids(tagging=False))
        if self.exact_tag_id not in self._filter_ids:
            self.exact_tag_id = None
        if self._target_id not in self._mode_eligible_ids(tagging=True):
            self._target_id = None
        if isinstance(self.output_view, int) and self.output_view not in self._mode_eligible_ids(
            tagging=False
        ):
            self.output_view = "tagged"
        self._render()

    def invalidate_counts(self) -> None:
        """Hide old counts and their highlights while the gallery query runs."""
        if self._counts is not None:
            self._counts = None
            self._update_checks()

    def set_counts(
        self,
        counts: dict[int, int] | None,
        *,
        output_counts: dict[int, int] | None,
        pending_counts: dict[int, int] | None,
    ) -> bool:
        """Update counts and return whether an emptied Output facet reset the view."""
        self._counts = counts
        if output_counts is not None:
            self._output_counts = output_counts
        if pending_counts is not None:
            self._pending_folders = pending_counts
        reset = isinstance(self.output_view, int) and not self._output_counts.get(self.output_view)
        if reset:
            self.output_view = "tagged"
            self._counts = None
        self._render_tags()
        return reset

    def select_group(self, name: str | None) -> None:
        """Choose a group for the current mode."""
        if self.tagging:
            self.select_target_group(name)
        else:
            self.select_filter_group(name)

    def select_filter_group(self, name: str | None) -> None:
        """Change the gallery scope and clear the old scope's facets."""
        if name is not None and name not in self._groups:
            raise ValueError(f"Unknown filter group: {name}")
        removed_modifier = bool(self._included_groups)
        self._included_groups.clear()
        if name is not None and name in self._excluded_groups:
            self._excluded_groups.discard(name)
            removed_modifier = True
        if name == PENDING_REVIEW_GROUP and self._excluded_groups:
            self._excluded_groups.clear()
            removed_modifier = True
        if name == self.filter_group and not removed_modifier:
            self._render()
            return
        self.filter_group = name
        self._filter_ids.clear()
        self.exact_tag_id = None
        if self.output_view is not None:
            self.output_view = None if name == PENDING_REVIEW_GROUP else "tagged"
        self._output_counts = {}
        self._counts = None
        self._render()
        self.filter_changed.emit()

    def toggle_include_group(self, name: str) -> None:
        """Toggle including a tag group in multi-group filtering or tagging."""
        if name in (None, PENDING_REVIEW_GROUP) or name not in self._groups:
            return
        if self.tagging:
            self._excluded_target_groups.discard(name)
            if self.target_group is not None:
                if self.target_group == name:
                    self.target_group = None
                else:
                    if self.target_group != PENDING_REVIEW_GROUP:
                        self._included_target_groups.add(self.target_group)
                    self.target_group = None
                    self._included_target_groups.add(name)
            elif name in self._included_target_groups:
                self._included_target_groups.remove(name)
            else:
                self._included_target_groups.add(name)
            if self._target_id not in self._mode_eligible_ids(tagging=True):
                self._target_id = None
            self._render()
            self.target_changed.emit()
            return
        self._excluded_groups.discard(name)
        if self.filter_group is not None:
            if self.filter_group == name:
                self.filter_group = None
            elif self.filter_group == PENDING_REVIEW_GROUP:
                self.filter_group = None
                self._filter_ids.clear()
                self.exact_tag_id = None
                self.output_view = "tagged" if self.output_view is not None else None
                self._included_groups.add(name)
            else:
                self._included_groups.add(self.filter_group)
                self.filter_group = None
                self._included_groups.add(name)
        elif name in self._included_groups:
            self._included_groups.remove(name)
        else:
            self._included_groups.add(name)
        if self._included_groups:
            self._filter_ids.intersection_update(self._mode_eligible_ids(tagging=False))
            if self.exact_tag_id not in self._filter_ids:
                self.exact_tag_id = None
        if (
            isinstance(self.output_view, int)
            and self.output_view not in self._mode_eligible_ids(tagging=False)
        ):
            self.output_view = "tagged"
        self._counts = None
        self._render()
        self.filter_changed.emit()

    def toggle_exclude_group(self, name: str) -> None:
        """Toggle excluding a tag group in the active mode (filtering or tagging)."""
        if name in (None, PENDING_REVIEW_GROUP) or name not in self._groups:
            return
        if self.tagging:
            if name in self._excluded_target_groups:
                self._excluded_target_groups.remove(name)
            else:
                self._included_target_groups.discard(name)
                self._excluded_target_groups.add(name)
                if self.target_group == name:
                    self.target_group = None
                    self._target_id = None
                elif (
                    self._target_id is not None
                    and self._target_id in self._tags
                    and _tag_group(self._tags[self._target_id]) == name
                ):
                    self._target_id = None
            self._render()
            self.target_changed.emit()
            return
        if name in self._excluded_groups:
            self._excluded_groups.remove(name)
        else:
            self._included_groups.discard(name)
            self._excluded_groups.add(name)
            if self.filter_group == name:
                self.filter_group = None
                self._filter_ids.clear()
                self.exact_tag_id = None
            elif self._filter_ids:
                self._filter_ids = {
                    tag_id
                    for tag_id in self._filter_ids
                    if tag_id in self._tags and _tag_group(self._tags[tag_id]) != name
                }
                if self.exact_tag_id not in self._filter_ids:
                    self.exact_tag_id = None
            if (
                isinstance(self.output_view, int)
                and self.output_view in self._tags
                and _tag_group(self._tags[self.output_view]) == name
            ):
                self.output_view = "tagged"
        self._counts = None
        self._render()
        self.filter_changed.emit()

    def clear_excluded_groups(self) -> None:
        """Remove all tag-group exclusions without emitting a signal."""
        self._excluded_groups.clear()
        self._update_checks()

    def replace_group_name(self, old_name: str, new_name: str) -> None:
        """Follow a renamed group in filter, target, and exclusion states."""
        if self.filter_group == old_name:
            self.filter_group = new_name
        if self.target_group == old_name:
            self.target_group = new_name
        if old_name in self._included_groups:
            self._included_groups.discard(old_name)
            self._included_groups.add(new_name)
        if old_name in self._included_target_groups:
            self._included_target_groups.discard(old_name)
            self._included_target_groups.add(new_name)
        if old_name in self._excluded_groups:
            self._excluded_groups.discard(old_name)
            self._excluded_groups.add(new_name)
        if old_name in self._excluded_target_groups:
            self._excluded_target_groups.discard(old_name)
            self._excluded_target_groups.add(new_name)

    def select_target_group(self, name: str | None) -> None:
        """Change the labeling scope without affecting the gallery filter."""
        if name is not None and (name not in self._groups or name == PENDING_REVIEW_GROUP):
            raise ValueError(f"Unknown target group: {name}")
        removed_modifier = bool(self._included_target_groups)
        self._included_target_groups.clear()
        if name is not None and name in self._excluded_target_groups:
            self._excluded_target_groups.discard(name)
            removed_modifier = True
        if name != self.target_group or removed_modifier:
            self.target_group = name
            self._target_id = None
            self._render()
            self.target_changed.emit()
        elif self.tagging:
            self._update_checks()

    def select_filter_tags(self, tag_ids: Iterable[int], *, exact: int | None = None) -> None:
        """Apply catalog tag filters regardless of the tag-list search text."""
        self._before_single = None
        ids = set(tag_ids) & self._mode_eligible_ids(tagging=False)
        exact = exact if ids == {exact} else None
        changed = (ids, exact, None) != (self._filter_ids, self.exact_tag_id, self.output_view)
        self._filter_ids = ids
        self.exact_tag_id = exact
        self.output_view = None
        if changed:
            self._counts = None
        self._render_tags()
        if changed:
            self.filter_changed.emit()

    def select_output(self, view: str | int | None) -> None:
        """Select the tagged Output view, a single Output facet or the confirmed catalog."""
        if view is None and self.output_view is None:
            return
        previous = (self.output_view, self.filter_group)
        if view is not None and self.filter_group == PENDING_REVIEW_GROUP:
            self.filter_group = None
            self._output_counts = {}
        self.output_view = view
        self._filter_ids.clear()
        self.exact_tag_id = None
        changed = previous != (view, self.filter_group)
        if changed:
            self._counts = None
        self._render()
        if changed:
            self.filter_changed.emit()

    def select_target_tag(self, tag_id: int) -> None:
        """Select an eligible label for the next operation without applying it."""
        if tag_id not in self._mode_eligible_ids(tagging=True):
            return
        changed = tag_id != self._target_id
        self._target_id = tag_id
        self._update_checks()
        if changed:
            self.target_changed.emit()

    def clear_filters(self) -> None:
        """Clear the current gallery scope and facets, retaining its view."""
        self.filter_group = None
        self._filter_ids.clear()
        self._included_groups.clear()
        self._excluded_groups.clear()
        self.exact_tag_id = None
        self._counts = None
        self._output_counts = {}
        if self.output_view is not None:
            self.output_view = "tagged"
        self._render()
        self.filter_changed.emit()

    def step_filter(self, offset: int) -> None:
        """Select the adjacent facet without changing tagging state."""
        choices = self._matching_facets(tagging=False)
        if not choices:
            return
        current = self.output_view if isinstance(self.output_view, int) else None
        if self.output_view is None and self.filter_ids:
            current = next((key for key in reversed(choices) if key in self._filter_ids), None)
        if current in choices:
            tag_id = choices[(choices.index(current) + offset) % len(choices)]
        else:
            tag_id = choices[0 if offset >= 0 else -1]
        if self.output_view is None:
            self.select_filter_tags(
                (tag_id,), exact=None if self.filter_group == PENDING_REVIEW_GROUP else tag_id
            )
        else:
            self.select_output(tag_id)
        if not self.tagging and tag_id in self.tag_buttons:
            self._tags_flow.reveal(self.tag_buttons[tag_id])

    def _clear_tag_selection(self) -> None:
        """Clear selected tag filters while keeping the active tag group and exclusions."""
        if self.tagging:
            return
        if self.output_view is None:
            if self._filter_ids:
                self._before_single = None
                self.select_filter_tags(())
        elif isinstance(self.output_view, int):
            self.select_output("tagged")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            child = self.childAt(event.position().toPoint())
            if not isinstance(child, (QAbstractButton, QLineEdit, QComboBox)):
                self._clear_tag_selection()
        super().mousePressEvent(event)

    def _clear_facets(self) -> None:
        had_modifiers = bool(self._excluded_groups or self._included_groups)
        self._excluded_groups.clear()
        self._included_groups.clear()
        if self.output_view is None:
            if self._filter_ids:
                self.select_filter_tags(())
            elif had_modifiers:
                self._counts = None
                self._render()
                self.filter_changed.emit()
        else:
            if isinstance(self.output_view, int):
                self.select_output("tagged")
            elif had_modifiers:
                self._counts = None
                self._render()
                self.filter_changed.emit()

    def _search_changed(self, text: str) -> None:
        self._searches[self.tagging] = text
        self._search_timer.start()

    def _eligible_ids(self, group: str | None) -> set[int]:
        if group == PENDING_REVIEW_GROUP:
            return {key for key, tag in self._tags.items() if tag.namespace == PENDING_REVIEW_GROUP}
        return {
            key
            for key, tag in self._tags.items()
            if tag.namespace != PENDING_REVIEW_GROUP and (group is None or _tag_group(tag) == group)
        }

    def _mode_eligible_ids(self, *, tagging: bool) -> set[int]:
        group = self.target_group if tagging else self.filter_group
        ids = self._eligible_ids(group)
        if group is None:
            included = self._included_target_groups if tagging else self._included_groups
            excluded = self._excluded_target_groups if tagging else self._excluded_groups
            if included:
                ids = {key for key in ids if _tag_group(self._tags[key]) in included}
            if excluded:
                ids = {key for key in ids if _tag_group(self._tags[key]) not in excluded}
        return ids

    def _facet_ids(self, *, tagging: bool) -> tuple[int, ...]:
        group = self.target_group if tagging else self.filter_group
        ids = self._mode_eligible_ids(tagging=tagging)
        if not tagging:
            if self.output_view is not None:
                ids.intersection_update(self._output_counts)
            elif group == PENDING_REVIEW_GROUP and self._pending_folders is not None:
                ids.intersection_update(self._pending_folders.keys() | self._filter_ids)
        return tuple(sorted(ids, key=self._sort_key))

    def _sort_key(self, tag_id: int) -> tuple[bool, str, str, int]:
        initial = self._initials[tag_id]
        return initial == "#", initial, self._search_keys[tag_id], tag_id

    @staticmethod
    def _display_name(tag: Tag) -> str:
        if tag.namespace != PENDING_REVIEW_GROUP:
            return tag.name
        return "根目录" if tag.name == "." else tag.name.rsplit("/", 1)[-1]

    def _render(self) -> None:
        groups = (
            None,
            *(name for name in self._groups if not self.tagging or name != PENDING_REVIEW_GROUP),
        )
        if groups != self._group_names:
            self._group_names = groups
            self._dataset_buttons = {}
            for name in groups:
                drop_group = name not in (None, OUT_OF_TAG, PENDING_REVIEW_GROUP)
                group_button = name not in (None, PENDING_REVIEW_GROUP)
                label = "全部分组" if name is None else name
                button = choice_button(label, drop_group=drop_group, group=group_button)
                button.setProperty("tagGroup", True)
                button.clicked.connect(lambda _, group=name: self.select_group(group))
                if group_button:
                    button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                    button.customContextMenuRequested.connect(
                        lambda _point, group=name: self.toggle_exclude_group(group)
                    )
                    if hasattr(button, "middle_clicked"):
                        button.middle_clicked.connect(
                            lambda group=name: self.toggle_include_group(group)
                        )
                if isinstance(button, GroupDropButton):
                    button.setToolTip(
                        f"{label} · 拖放标签可转移分组；中键增加筛选；右键排除此分组；选中后按 F2 重命名"
                    )
                    button.tags_dropped.connect(
                        lambda ids, group=name: self.tags_move_requested.emit(ids, group)
                    )
                elif name == OUT_OF_TAG:
                    button.setToolTip(f"{label} · 中键增加筛选；右键排除此分组")
                self._dataset_buttons[name] = button
            self._groups_flow.set_buttons(self._dataset_buttons.values())
        self._render_tags()

    def _matching_facets(self, *, tagging: bool) -> tuple[int, ...]:
        terms = _search_key(self._searches[tagging]).split()
        return tuple(
            key
            for key in self._facet_ids(tagging=tagging)
            if all(
                term in self._search_keys[key] or term == self._initials[key].casefold()
                for term in terms
            )
        )

    def _render_tags(self) -> None:
        visible = self._matching_facets(tagging=self.tagging)
        in_output = not self.tagging and self.output_view is not None
        if self._searches[self.tagging].strip():
            empty = "没有匹配的标签"
        else:
            empty = "本组暂无 Output 标签" if in_output else "当前分组暂无标签"
        render_key = (self.tagging, in_output, tuple(self._tags[key] for key in visible), empty)
        if render_key != self._render_key:
            self._render_key = render_key
            self._replace_buttons(visible, empty)
        self._update_checks()

    def _replace_buttons(self, visible: tuple[int, ...], empty: str) -> None:
        self._before_single = None
        self.tag_buttons = {}
        self._tag_tooltips = {}
        sections: dict[str, QToolButton] = {}
        for key in visible:
            tag = self._tags[key]
            name = self._display_name(tag)
            pending = tag.namespace == PENDING_REVIEW_GROUP
            description = (
                f"{tag.name} · {tag.namespace or '未分组'} · {_KIND_LABELS.get(tag.kind, tag.kind)}"
            )
            if self.tagging:
                hint = "单击选择；中键追加；双击替换。"
            elif pending or self.output_view is not None:
                hint = "单击筛选，再次单击取消。"
            else:
                hint = "单击只看唯一标签的图片。双击按包含关系筛选，可追加其他标签。"
            tooltip = f"{description}\n{hint}"
            button = choice_button(name, tooltip, target=self.tagging, source=not self.tagging)
            button.setAccessibleName(description)
            button.setProperty("tagChoice", "target" if self.tagging else "true")
            button.clicked.connect(lambda _, tag_id=key: self._click_tag(tag_id))
            if isinstance(button, TargetTagButton):
                button.activated.connect(lambda tag_id=key: self._activate_tag(tag_id))
                button.append_requested.connect(lambda tag_id=key: self._append_tag(tag_id))
            elif isinstance(button, BrowseTagButton) and not pending:
                button.inclusive_filter = self.output_view is None
                button.include_requested.connect(lambda tag_id=key: self._include_tag(tag_id))
                button.drag_requested.connect(
                    lambda tag_id=key, source=button: self._drag_tags(source, tag_id)
                )
            if not pending and tag.name.casefold() != OUT_OF_TAG.casefold():
                button.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
                button.customContextMenuRequested.connect(
                    lambda point, source=button, tag_id=key: self._tag_menu(
                        source, point, tag_id
                    )
                )
            self._tag_tooltips[key] = tooltip
            self.tag_buttons[key] = button
            sections.setdefault(self._initials[key], button)
        self._tags_flow.set_buttons(self.tag_buttons.values(), sections=sections, empty_text=empty)
        self._set_letter_index(sections)

    def _set_letter_index(self, sections: Mapping[str, QToolButton]) -> None:
        index = QWidget()
        layout = QVBoxLayout(index)
        layout.setContentsMargins(2, 0, 0, 0)
        layout.setSpacing(2)
        self._index.setFixedWidth(38)
        self._letter_buttons = {}
        for letter in sections:
            button = choice_button(letter, f"跳到 {letter} 组")
            button.setAccessibleName(button.toolTip())
            button.setProperty("tagIndex", True)
            button.setFixedSize(28, 23)
            button.clicked.connect(lambda _, initial=letter: self._jump_to_letter(initial))
            layout.addWidget(button, alignment=Qt.AlignmentFlag.AlignLeft)
            self._letter_buttons[letter] = button
        layout.addStretch()
        self._index.setWidget(index)
        self._index.setVisible(bool(sections))

    def _jump_to_letter(self, letter: str) -> None:
        self._tags_flow.jump_to_section(letter)
        for initial, button in self._letter_buttons.items():
            button.setChecked(initial == letter)

    def _click_tag(self, tag_id: int) -> None:
        if self.tagging:
            self.select_target_tag(tag_id)
        elif self.output_view is not None:
            self.select_output("tagged" if self.output_view == tag_id else tag_id)
        elif self.filter_group != PENDING_REVIEW_GROUP:
            if self._filter_ids == {tag_id} and self.exact_tag_id == tag_id:
                self._before_single = None
                self.select_filter_tags(())
            else:
                previous = self._filter_ids.copy()
                self.select_filter_tags((tag_id,), exact=tag_id)
                self._before_single = (tag_id, previous)
        else:
            self.select_filter_tags(self._filter_ids ^ {tag_id})

    def _include_tag(self, tag_id: int) -> None:
        # Qt delivers the first click before recognizing a double-click.
        previous = self._before_single
        ids = previous[1] if previous and previous[0] == tag_id else self._filter_ids
        self.select_filter_tags(ids | {tag_id})

    def _append_tag(self, tag_id: int) -> None:
        self.select_target_tag(tag_id)
        self.tag_appended.emit()

    def _activate_tag(self, tag_id: int) -> None:
        self.select_target_tag(tag_id)
        self.tag_activated.emit()

    def _tag_menu(self, button: QToolButton, point: QPoint, tag_id: int) -> None:
        menu = QMenu(self)
        menu.addAction("重命名标签…").triggered.connect(
            lambda: self.tag_rename_requested.emit(tag_id)
        )
        menu.addSeparator()
        menu.addAction("删除标签…").triggered.connect(
            lambda: self.tag_delete_requested.emit(tag_id)
        )
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(button.mapToGlobal(point))

    def _drag_tags(self, source: QToolButton, tag_id: int) -> None:
        ids = self.filter_ids if tag_id in self._filter_ids else (tag_id,)
        mime = QMimeData()
        mime.setData(TAG_DRAG_FORMAT, " ".join(map(str, ids)).encode("ascii"))
        drag = QDrag(source)
        drag.setMimeData(mime)
        drag.setPixmap(source.grab())
        drag.exec(Qt.DropAction.MoveAction)

    def _update_checks(self) -> None:
        included_groups = self._included_target_groups if self.tagging else self._included_groups
        excluded_groups = self._excluded_target_groups if self.tagging else self._excluded_groups
        for name, button in self._dataset_buttons.items():
            button.setChecked(name == self._group)
            included = name in included_groups
            excluded = name in excluded_groups
            restyled = False
            if included != bool(button.property("groupIncluded")):
                button.setProperty("groupIncluded", included)
                restyled = True
            if excluded != bool(button.property("groupExcluded")):
                button.setProperty("groupExcluded", excluded)
                restyled = True
            if restyled:
                style = button.style()
                style.unpolish(button)
                style.polish(button)
                button.update()
        active = {self.output_view} if isinstance(self.output_view, int) else self._filter_ids
        checked = {self._target_id} if self.tagging else active
        counts = self._counts
        resized = False
        for key, button in self.tag_buttons.items():
            button.setChecked(key in checked)
            count = counts.get(key, 0) if counts is not None else None
            name = self._display_name(self._tags[key])
            count_text = "…" if count is None else f"{count:,}"
            caption = f"{name} ({count_text})"
            if caption != button.text():
                button.setText(caption)
                resized = True
            related = bool(count and active and key not in active and key not in checked)
            if related != bool(button.property("tagRelated")):
                button.setProperty("tagRelated", related)
                style = button.style()
                style.unpolish(button)
                style.polish(button)
                button.update()
            tooltip = self._tag_tooltips[key]
            if count is not None:
                tooltip += f"\n当前图库中有 {count_text} 张图片"
            if not self.tagging and key == self.exact_tag_id:
                tooltip += " · 仅此标签"
            if tooltip != button.toolTip():
                button.setToolTip(tooltip)
        if resized:
            self._tags_flow.refresh_geometry()
        names = (
            (self._tags[self.output_view].name,)
            if isinstance(self.output_view, int)
            else tuple(self._tags[key].name for key in self.filter_ids)
        )
        scope_text = self.filter_group or (
            "、".join(sorted(self._included_groups)) if self._included_groups else "全部分组"
        )
        summary = f"图库范围 · {scope_text}"
        if self.exact_tag_id is not None:
            summary += f" · 仅 {names[0]}"
        elif len(names) == 1:
            summary += f" · {names[0]}"
        elif names:
            summary += f" · {len(names)} 个标签"
        if self._excluded_groups:
            summary += f" · 排除 {'、'.join(sorted(self._excluded_groups))}"
        self._summary.setText(summary)
        self._summary.setToolTip(summary + ("\n" + "、".join(names) if names else ""))
        self.clear_button.setVisible(not self.tagging)
        self.clear_button.setEnabled(
            bool(names or self._excluded_groups or self._included_groups)
        )
