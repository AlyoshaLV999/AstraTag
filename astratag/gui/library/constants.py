"""Shared constants and small UI helpers for the manual library workspace."""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QLabel

from ...library import Asset, AssetSource
from .media import TileTag

LOGGER = logging.getLogger("astratag.gui.library")
THUMBNAIL_SIDE = 164
THUMBNAIL_DECODE_SIDE = THUMBNAIL_SIDE * 3 // 2
THUMBNAIL_BATCH = 20
SOURCE_NAMES = {
    "file": "手动导入",
    "inference": "分类建议",
    "workflow_input": "Input",
    "original_dataset": "原始数据集",
    "archive_cleanup_pending": "待清理的源目录副本",
    "legacy_dataset": "旧数据集",
    "legacy_output": "旧输出",
    "legacy_cache": "旧缓存",
    "legacy_screening": "旧筛选记录",
}
# Stored source kinds are strings. Output selects an inference queue, not a source kind.
OUTPUT_SOURCE = -1
SUGGESTION_STATUS = {
    "pending": "建议",
    "accepted": "已接受",
    "rejected": "已驳回",
    "ready": "建议已就绪",
    "empty": "无建议",
    "review": "未通过阈值的候选",
    "error": "处理失败",
}
type GalleryQuery = tuple[
    list[Asset],
    dict[str, AssetSource],
    dict[str, tuple[TileTag, ...]],
    dict[int, int],
    dict[int, int] | None,
    dict[int, int] | None,
]


def _text_label(text: str = "", *, secondary: bool = False) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    if secondary:
        label.setObjectName("secondaryLabel")
    return label


def _trash_icon() -> QIcon:
    """Render a crisp HiDPI red trash-can vector icon with a muted disabled state."""
    icon = QIcon()
    for mode, color_hex in (
        (QIcon.Mode.Normal, "#c62828"),
        (QIcon.Mode.Active, "#b71c1c"),
        (QIcon.Mode.Disabled, "#8b95a5"),
    ):
        pixmap = QPixmap(32, 32)
        pixmap.setDevicePixelRatio(2.0)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(
            QColor(color_hex),
            1.45,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(pen)
        painter.drawLine(3, 5, 13, 5)
        painter.drawLine(6, 3, 10, 3)
        painter.drawLine(4, 5, 5, 13)
        painter.drawLine(12, 5, 11, 13)
        painter.drawLine(5, 13, 11, 13)
        painter.drawLine(6.8, 7.5, 7.1, 11)
        painter.drawLine(9.2, 7.5, 8.9, 11)
        painter.end()
        icon.addPixmap(pixmap, mode, QIcon.State.Off)
    return icon
