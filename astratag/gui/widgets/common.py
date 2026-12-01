"""Shared GUI worker threads, custom image list interactions, and image/pinyin helpers."""

from __future__ import annotations

import logging
from typing import Any

from PIL import Image
from PySide6.QtCore import QObject, QRunnable, Qt, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QListWidget, QWidget

LOGGER = logging.getLogger("astratag.gui")


def pil_to_qimage(image: Image.Image) -> QImage:
    """Convert a Pillow image into a QImage with an independent pixel buffer.

    ``QImage`` constructed from an external bytes buffer does not take ownership,
    so :meth:`QImage.copy` is required to prevent dangling memory when the buffer
    is garbage-collected.
    """
    rgba = image.convert("RGBA")
    width, height = rgba.size
    buffer = rgba.tobytes("raw", "RGBA")
    return QImage(buffer, width, height, width * 4, QImage.Format.Format_RGBA8888).copy()


def get_first_letter(text: str) -> str:
    """Return the uppercase A-Z initial for Latin or Chinese (pinyin) text, else '#'."""
    if not text:
        return "#"
    first = text[0].upper()
    if "A" <= first <= "Z":
        return first
    if first.isdigit():
        return "#"
    try:
        import pypinyin

        result = pypinyin.pinyin(first, style=pypinyin.NORMAL)
        if result and result[0]:
            letter = result[0][0][0].upper()
            if "A" <= letter <= "Z":
                return letter
    except (ImportError, IndexError, TypeError):
        pass
    return "#"


class _WorkerSignals(QObject):
    """Thread-safe result and error signals emitted by background QRunnables."""

    finished = Signal(object)
    failed = Signal(str)


class _FunctionWorker(QRunnable):
    """Run a pure computation or file I/O callable on a Qt thread pool."""

    def __init__(self, function: Any, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.function = function
        self.args = args
        self.kwargs = kwargs
        self.signals = _WorkerSignals()

    def run(self) -> None:
        try:
            result = self.function(*self.args, **self.kwargs)
        except Exception as error:  # Reported on the GUI thread so worker errors never vanish
            LOGGER.exception("后台任务失败")
            self.signals.failed.emit(str(error))
            return
        self.signals.finished.emit(result)


class _ImageListWidget(QListWidget):
    """Gallery list with single-click select, middle/Ctrl multi-select, and Shift range-select."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._anchor_index: int | None = None

    def clear_anchor(self) -> None:
        """Reset the Shift range-selection anchor after rebuilding items."""
        self._anchor_index = None

    def mousePressEvent(self, event: Any) -> None:
        item = self.itemAt(event.position().toPoint())
        if item is not None and event.button() == Qt.MouseButton.MiddleButton:
            # Middle-click toggles selection for multi-select and updates the anchor.
            item.setSelected(not item.isSelected())
            self._anchor_index = self.row(item)
            event.accept()
            return
        if item is not None and event.button() == Qt.MouseButton.LeftButton:
            modifiers = event.modifiers()
            current_row = self.row(item)
            if modifiers & Qt.KeyboardModifier.ShiftModifier and self._anchor_index is not None:
                start = min(self._anchor_index, current_row)
                end = max(self._anchor_index, current_row)
                for index in range(start, end + 1):
                    target = self.item(index)
                    if target is not None:
                        target.setSelected(True)
                event.accept()
                return
            if modifiers & Qt.KeyboardModifier.ControlModifier:
                item.setSelected(not item.isSelected())
                self._anchor_index = current_row
                event.accept()
                return
            # Plain left-click selects only the clicked item.
            self.clearSelection()
            item.setSelected(True)
            self._anchor_index = current_row
            event.accept()
            return
        self._anchor_index = None
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:
        # Disable rubber-band drag selection to avoid accidental multi-selects.
        event.ignore()

    def mouseDoubleClickEvent(self, event: Any) -> None:
        item = self.itemAt(event.position().toPoint())
        if item is not None and event.button() == Qt.MouseButton.LeftButton:
            self.itemDoubleClicked.emit(item)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: Any) -> None:
        """Reduce vertical wheel scrolling step to 1/3 of the default."""
        scrollbar = self.verticalScrollBar()
        before = scrollbar.value()
        super().wheelEvent(event)
        after = scrollbar.value()
        delta = after - before
        if delta:
            new_delta = int(delta / 3)
            if new_delta == 0:
                new_delta = 1 if delta > 0 else -1
            scrollbar.setValue(before + new_delta)
