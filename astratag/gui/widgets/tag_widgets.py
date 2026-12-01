"""Shared, compact tag controls and indexed list navigation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from PySide6.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QRect,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDropEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QWidget,
)

TAG_DRAG_FORMAT = "application/x-astratag-tag-ids"

SELECTOR_STYLE = """
    QScrollArea#archiveChoiceFlow { border: 0; }
    QScrollArea[tagScroll="true"] QScrollBar:vertical {
        width: 8px; margin: 0; background: #e9eef6; border: 0; border-radius: 4px;
    }
    QScrollArea[tagScroll="true"] QScrollBar::handle:vertical {
        min-height: 24px; background: #7791ad; border-radius: 4px;
    }
    QScrollArea[tagScroll="true"] QScrollBar::handle:vertical:hover { background: #375d85; }
    QScrollArea[tagScroll="true"] QScrollBar::add-line:vertical,
    QScrollArea[tagScroll="true"] QScrollBar::sub-line:vertical { height: 0; }
    QScrollArea[tagScroll="true"] QScrollBar::add-page:vertical,
    QScrollArea[tagScroll="true"] QScrollBar::sub-page:vertical { background: transparent; }
    QLabel[emptyChoices="true"] { color: #45556b; }
    QLabel[sectionTitle="true"] {
        color: #34465f; padding: 2px 0; font-weight: bold;
    }
    QToolButton {
        background: #f9fafc; color: #34465f; border: 1px solid #cdd6e2;
        border-radius: 10px; padding: 1px 7px; min-height: 17px;
        font-size: 9pt;
    }
    QToolButton:hover { background: #e9f1fc; border-color: #7d9fc6; }
    QToolButton:pressed { background: #dce9fb; }
    QToolButton:checked {
        background: #e3efff; border-color: #2c70b8; color: #164f92;
    }
    QToolButton:focus { border-color: #152d4d; }
    QToolButton:disabled { color: #536275; background: #e9edf3; border-color: #d4dce6; }
    QToolButton[tagGroup="true"] {
        background: #e8f0fd; color: #234970; border: 1px solid #708bab;
        border-radius: 4px; padding: 2px 7px;
    }
    QToolButton[tagGroup="true"]:hover { background: #d4e4fa; border-color: #325e8d; }
    QToolButton[tagGroup="true"]:pressed { background: #c0d7f4; }
    QToolButton[tagGroup="true"]:checked {
        background: #19497d; color: white; border-color: #19497d;
    }
    QToolButton[tagGroup="true"]:checked:hover { background: #215a95; color: white; }
    QToolButton[tagGroup="true"]:focus { border-color: #152d4d; }
    QToolButton[tagGroup="true"]:checked:focus { border-color: #99cdf8; }
    QToolButton[tagGroup="true"]:disabled {
        background: #e9edf3; color: #536275; border-color: #c3cbd6;
    }
    QToolButton[tagGroup="true"][groupExcluded="true"] {
        background: #fdecec; color: #9c2b2b; border: 1px solid #d47b7b;
        text-decoration: line-through;
    }
    QToolButton[tagGroup="true"][groupExcluded="true"]:hover {
        background: #fad9d9; border-color: #b54545;
    }
    QToolButton[tagGroup="true"][groupIncluded="true"] {
        background: #d9f3ee; color: #164941; border: 1px solid #08796e;
    }
    QToolButton[tagGroup="true"][groupIncluded="true"]:hover {
        background: #bee9e1; border-color: #066158;
    }
    QToolButton[tagMode="true"] {
        border-radius: 5px; min-height: 22px; font-weight: bold;
    }
    QToolButton[tagMode="true"]:checked { background: #163d68; color: white; }
    QToolButton[tagMode="true"]:checked:hover { background: #245884; }
    QToolButton[tagMode="true"]:checked:focus { border-color: #70b9ec; }
    QToolButton[tagRelated="true"]:!checked {
        background: #ffe7a3; border-color: #896116; color: #593c06;
    }
    QToolButton[tagRelated="true"]:!checked:hover { background: #f8d477; }
    QToolButton[tagRelated="true"]:!checked:focus { border-color: #193956; }
    QToolButton[tagChoice="true"]:checked {
        background: #d9f3ee; border-color: #08796e; color: #164941;
    }
    QToolButton[tagChoice="true"]:checked:hover { background: #bee9e1; }
    QToolButton[tagChoice="target"]:checked {
        background: #ede6fb; border-color: #7050a9; color: #48277c;
    }
    QToolButton[tagChoice="target"]:checked:hover { background: #e1d5f7; }
    QToolButton[tagChoice="true"]:focus, QToolButton[tagChoice="target"]:focus {
        border-color: #193956;
    }
    QToolButton[tagIndex="true"] {
        background: #edf3fc; color: #1e4871; border: 1px solid transparent;
        border-radius: 5px; padding: 0px; font-size: 9pt; font-weight: bold;
    }
    QToolButton[tagIndex="true"]:checked {
        background: #163d68; color: white; text-decoration: underline;
    }
    QToolButton[tagIndex="true"]:hover {
        background: #9a431b; color: white; border-color: #6c3014;
    }
    QToolButton[tagIndex="true"]:pressed { background: #6c3014; color: white; }
    QToolButton[tagIndex="true"]:focus { border: 2px solid #215787; }
    QToolButton[tagIndex="true"]:checked:focus { border-color: #78c5f6; }
    QToolButton[tagIndex="true"]:hover:focus { border-color: #ffe0b7; }
    QLabel[tagInitial="true"] { color: #264e73; font-size: 10pt; font-weight: bold; }
"""


_FLASH_HOLD_MS = 100
_FLASH_FADE_MS = 500


class _SectionFlash(QWidget):
    """Paint one transient, click-through highlight over the visible section."""

    def __init__(self, flow: ButtonFlow) -> None:
        super().__init__(flow.viewport())
        self._flow = flow
        self._letter: str | None = None
        self._strength = 0.0
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setStyleSheet("background: transparent;")
        self._animation = QVariantAnimation(self)
        duration = _FLASH_HOLD_MS + _FLASH_FADE_MS
        self._animation.setDuration(duration)
        self._animation.setStartValue(1.0)
        self._animation.setKeyValueAt(_FLASH_HOLD_MS / duration, 1.0)
        self._animation.setEndValue(0.0)
        self._animation.valueChanged.connect(self._paint_strength)
        self._animation.finished.connect(self.clear)
        flow.verticalScrollBar().valueChanged.connect(self.update)
        self.hide()

    def flash(self, letter: str) -> None:
        self._animation.stop()
        self._letter = letter
        self._strength = 1.0
        self.setGeometry(self._flow.viewport().rect())
        self.raise_()
        self.show()
        self.update()
        self._animation.start()

    def clear(self) -> None:
        self._animation.stop()
        self._letter = None
        self.hide()

    def _paint_strength(self, strength: float) -> None:
        self._strength = strength
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        if self._letter is None:
            return
        rect = self._flow.section_rect(self._letter)
        if rect.isEmpty():
            return
        rect.translate(0, -self._flow.verticalScrollBar().value())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        fill = QColor("#ffae61")
        fill.setAlpha(round(108 * self._strength))
        edge = QColor("#a64812")
        edge.setAlpha(round(255 * self._strength))
        painter.setBrush(fill)
        painter.setPen(QPen(edge, 2))
        painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 6, 6)


class ButtonFlow(QScrollArea):
    """Wrap buttons by their measured widths and scroll long tag collections."""

    blank_clicked = Signal()

    def __init__(self, empty_text: str, max_rows: int | None = None) -> None:
        super().__init__()
        self.setObjectName("archiveChoiceFlow")
        self._max_rows = max_rows
        self._buttons: list[QToolButton] = []
        self._headings: dict[QToolButton, QLabel] = {}
        self._sections: dict[str, QLabel] = {}
        self._section_rects: dict[str, QRect] = {}
        self._surface = QWidget()
        self._empty = QLabel(empty_text, self._surface)
        self._empty.setProperty("emptyChoices", True)
        self._empty.move(0, 3)
        self._empty.adjustSize()
        self._reflow = QTimer(self)
        self._reflow.setSingleShot(True)
        self._reflow.timeout.connect(self._arrange)
        self.setWidget(self._surface)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        if max_rows is None:
            self.setMinimumHeight(28)
        else:
            self.setFixedHeight(28)
        self._flash = _SectionFlash(self)
        self.viewport().installEventFilter(self)
        self._surface.installEventFilter(self)

    def set_buttons(
        self,
        buttons: Iterable[QToolButton],
        *,
        sections: Mapping[str, QToolButton] | None = None,
        empty_text: str | None = None,
    ) -> None:
        """Replace the entries and defer layout until the viewport size settles."""
        self._flash.clear()
        for button in self._buttons:
            button.hide()
            button.deleteLater()
        for heading in self._headings.values():
            heading.hide()
            heading.deleteLater()
        self._headings.clear()
        self._sections.clear()
        self._section_rects.clear()
        self._buttons = list(buttons)
        for button in self._buttons:
            button.setParent(self._surface)
            button.show()
        for letter, first_button in (sections or {}).items():
            heading = QLabel(letter, self._surface)
            heading.setProperty("tagInitial", True)
            heading.show()
            self._headings[first_button] = heading
            self._sections[letter] = heading
        if empty_text is not None:
            self._empty.setText(empty_text)
        self._empty.setVisible(not self._buttons)
        self._empty.adjustSize()
        self.verticalScrollBar().setValue(0)
        self._reflow.start()

    def eventFilter(self, target: QObject, event: QEvent) -> bool:
        if target is self.viewport() and event.type() == QEvent.Type.Resize:
            self._flash.setGeometry(self.viewport().rect())
            self._reflow.start()
        elif (
            target in (self.viewport(), self._surface)
            and event.type() == QEvent.Type.MouseButtonPress
            and isinstance(event, QMouseEvent)
            and event.button() == Qt.MouseButton.LeftButton
        ):
            pos = (
                event.position().toPoint()
                if target is self._surface
                else self._surface.mapFrom(self.viewport(), event.position().toPoint())
            )
            if not isinstance(self._surface.childAt(pos), QToolButton):
                self.blank_clicked.emit()
        return super().eventFilter(target, event)

    def refresh_geometry(self) -> None:
        """Reflow updated captions while keeping the existing tag controls."""
        self._reflow.start()

    def jump_to_section(self, letter: str) -> None:
        """Scroll to the indexed section and briefly highlight its labels."""
        heading = self._sections.get(letter)
        if heading is None:
            return
        self._finish_reflow()
        self.verticalScrollBar().setValue(heading.y())
        self._flash.flash(letter)

    def reveal(self, button: QToolButton) -> None:
        """Bring a selected button into view after a deferred layout."""
        self._finish_reflow()
        self.ensureWidgetVisible(button, 0, 4)

    def _finish_reflow(self) -> None:
        if self._reflow.isActive():
            self._reflow.stop()
            self._arrange()

    def section_rect(self, letter: str) -> QRect:
        return QRect(self._section_rects.get(letter, QRect()))

    def _arrange(self) -> None:
        width = max(1, self.viewport().width())
        x = y = row_height = 0
        gap = 3
        rows: list[int] = []
        for button in self._buttons:
            if heading := self._headings.get(button):
                if row_height:
                    rows.append(y + row_height)
                    y += row_height + gap
                x = row_height = 0
                heading_height = heading.sizeHint().height()
                heading.setGeometry(0, y, width, heading_height)
                y += heading_height + 2
            size = button.sizeHint()
            button_width = min(size.width(), width)
            if x and x + button_width > width:
                rows.append(y + row_height)
                x = 0
                y += row_height + gap
                row_height = 0
            button.setGeometry(x, y, button_width, size.height())
            x += button_width + gap
            row_height = max(row_height, size.height())
        height = max(22, y + row_height)
        headings = list(self._sections.items())
        self._section_rects = {
            letter: QRect(
                0,
                heading.y(),
                width,
                (headings[i + 1][1].y() - gap if i + 1 < len(headings) else height) - heading.y(),
            )
            for i, (letter, heading) in enumerate(headings)
        }
        self._surface.setMinimumHeight(height)
        self._flash.update()
        if self._max_rows is not None:
            rows.append(height)
            self.setFixedHeight(rows[min(self._max_rows, len(rows)) - 1])


class ModifierTagButton(QToolButton):
    """Read click modifiers from the mouse event without retaining keyboard state."""

    control_click = False

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self.control_click = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        try:
            super().mouseReleaseEvent(event)
        finally:
            self.control_click = False


class TargetTagButton(ModifierTagButton):
    """Apply the target action on double-click and append on middle-click."""

    activated = Signal()
    append_requested = Signal()
    _middle_pressed = False

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._middle_pressed = True
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            pressed = self._middle_pressed
            self._middle_pressed = False
            if pressed and self.rect().contains(event.position().toPoint()):
                self.append_requested.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.activated.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class BrowseTagButton(ModifierTagButton):
    include_requested = Signal()
    inclusive_filter = False

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self.inclusive_filter and event.button() == Qt.MouseButton.LeftButton:
            self.setDown(False)
            if not event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.include_requested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    drag_requested = Signal()
    _press: QPoint | None = None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._press = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._press = None
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if (
            self._press is not None
            and event.buttons() & Qt.MouseButton.LeftButton
            and (event.position().toPoint() - self._press).manhattanLength()
            >= QApplication.startDragDistance()
        ):
            self._press = None
            self.setDown(False)
            self.drag_requested.emit()
            event.accept()
            return
        super().mouseMoveEvent(event)


class GroupFilterButton(QToolButton):
    """Support middle-click inclusion toggling on tag-group buttons."""

    middle_clicked = Signal()
    _middle_pressed = False

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            self._middle_pressed = True
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:
            pressed = self._middle_pressed
            self._middle_pressed = False
            if pressed and self.rect().contains(event.position().toPoint()):
                self.middle_clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class GroupDropButton(GroupFilterButton):
    tags_dropped = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasFormat(TAG_DRAG_FORMAT):
            self.setDown(True)
            event.acceptProposedAction()

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self.setDown(False)
        event.accept()

    def dropEvent(self, event: QDropEvent) -> None:
        self.setDown(False)
        if not event.mimeData().hasFormat(TAG_DRAG_FORMAT):
            return
        try:
            ids = tuple(map(int, bytes(event.mimeData().data(TAG_DRAG_FORMAT)).split()))
        except ValueError:
            return
        if ids:
            event.acceptProposedAction()
            self.tags_dropped.emit(ids)


def heading(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("sectionTitle", True)
    label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    return label


def choice_button(
    text: str,
    tooltip: str | None = None,
    *,
    target: bool = False,
    source: bool = False,
    drop_group: bool = False,
    group: bool = False,
) -> QToolButton:
    if target:
        button = TargetTagButton()
    elif source:
        button = BrowseTagButton()
    elif drop_group:
        button = GroupDropButton()
    elif group:
        button = GroupFilterButton()
    else:
        button = QToolButton()
    button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
    button.setText(text)
    button.setToolTip(tooltip or text)
    button.setAccessibleName(text)
    button.setCheckable(True)
    return button
