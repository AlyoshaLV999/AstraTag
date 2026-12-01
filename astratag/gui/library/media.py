"""Bounded, asynchronous thumbnail and preview decoding for the manual library."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from PIL import Image, ImageOps
from PySide6.QtCore import (
    QEvent,
    QItemSelectionModel,
    QModelIndex,
    QObject,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSignalBlocker,
    QSize,
    Qt,
    QThreadPool,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QFont,
    QFontMetrics,
    QIcon,
    QImage,
    QImageReader,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QLabel,
    QSizePolicy,
    QStackedLayout,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QWidget,
)

from ..widgets.common import _FunctionWorker, _ImageListWidget, pil_to_qimage

THUMBNAIL_CACHE_SIZE = 144
THUMBNAIL_ZOOM_STEP = 10
WHEEL_ANGLE_PER_STEP = 120
WHEEL_PIXELS_PER_STEP = 40
MAX_DECODE_PIXELS = 250_000_000
QT_ALLOCATION_LIMIT_MB = 1024
TILE_TAGS_ROLE = int(Qt.ItemDataRole.UserRole) + 1
MAX_TILE_TAGS = 3

if Image.MAX_IMAGE_PIXELS is not None and Image.MAX_IMAGE_PIXELS < MAX_DECODE_PIXELS:
    Image.MAX_IMAGE_PIXELS = MAX_DECODE_PIXELS
if QImageReader.allocationLimit() and QImageReader.allocationLimit() < QT_ALLOCATION_LIMIT_MB:
    QImageReader.setAllocationLimit(QT_ALLOCATION_LIMIT_MB)

try:
    from pillow_heif import register_heif_opener
except ImportError:
    register_heif_opener = None

if register_heif_opener is not None:
    register_heif_opener()


class LatestTask[T](QObject):
    """Run one task with one replaceable successor and drop stale results."""

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._active: _FunctionWorker | None = None
        self._pending: tuple[Callable[[], T], Callable[[T], None], Callable[[str], None]] | None = (
            None
        )
        self._generation = 0

    @property
    def busy(self) -> bool:
        """Report outstanding work, including delivery of the final result."""
        return self._active is not None or self._pool.activeThreadCount() > 0

    def submit(
        self, task: Callable[[], T], finished: Callable[[T], None], failed: Callable[[str], None]
    ) -> None:
        """Replace queued work with the latest request."""
        self._generation += 1
        self._pending = task, finished, failed
        self._start_pending()

    def invalidate(self) -> None:
        """Drop queued work and suppress a late result from the running worker."""
        self._generation += 1
        self._pending = None

    def _start_pending(self) -> None:
        if self._active is not None or self._pending is None:
            return
        task, finished, failed = self._pending
        generation = self._generation
        self._pending = None
        worker = _FunctionWorker(task)
        self._active = worker

        def deliver(result: object) -> None:
            self._active = None
            try:
                if generation == self._generation:
                    finished(cast(T, result))
            finally:
                self._start_pending()

        def report_error(error: str) -> None:
            self._active = None
            try:
                if generation == self._generation:
                    failed(error)
            finally:
                self._start_pending()

        worker.signals.finished.connect(deliver, Qt.ConnectionType.QueuedConnection)
        worker.signals.failed.connect(report_error, Qt.ConnectionType.QueuedConnection)
        self._pool.start(worker)


@dataclass(frozen=True, slots=True)
class DecodedImage:
    """A bounded decoded image or a message the UI can show for one object."""

    image: QImage
    error: str = ""


@dataclass(frozen=True, slots=True)
class TileTag:
    tag_id: int
    name: str
    is_model: bool = False


@dataclass(frozen=True, slots=True)
class _TagPillLayout:
    tag: TileTag
    rect: QRect
    text_rect: QRect
    close_rect: QRect
    text: str


@dataclass(frozen=True, slots=True)
class _TileTagLayout:
    pills: tuple[_TagPillLayout, ...]
    ellipsis_rect: QRect | None


def _tile_tag_area_height(side: int) -> int:
    if side < 115:
        return 42
    if side < 190:
        return 48
    return 52


def _tile_tag_font(base: QFont, side: int) -> QFont:
    font = QFont(base)
    font.setBold(False)
    if side < 115:
        font.setPointSizeF(7.5)
    elif side < 190:
        font.setPointSizeF(8.5)
    else:
        font.setPointSizeF(9.0)
    return font


def _tile_rects(rect: QRect, side: int) -> tuple[QRect, QRect, QRect]:
    tag_h = _tile_tag_area_height(side)
    tile = rect.adjusted(3, 3, -3, -3)
    image_area = tile.adjusted(5, 5, -5, -(tag_h + 7))
    caption = QRect(tile.left() + 5, image_area.bottom() + 4, max(0, tile.width() - 10), tag_h)
    return tile, image_area, caption


def _fit_row_widths(desired: list[int], budget: int, min_width: int) -> list[int]:
    if not desired or sum(desired) <= budget:
        return list(desired)
    remaining_budget = budget
    widths = [0] * len(desired)
    pending = list(range(len(desired)))
    while pending:
        share = max(min_width, remaining_budget // len(pending))
        settled = [idx for idx in pending if desired[idx] <= share]
        if not settled:
            base = max(1, remaining_budget // len(pending))
            extra = max(0, remaining_budget - base * len(pending))
            for pos, idx in enumerate(pending):
                widths[idx] = base + (1 if pos < extra else 0)
            break
        for idx in settled:
            widths[idx] = desired[idx]
            remaining_budget -= desired[idx]
        pending = [idx for idx in pending if idx not in settled]
    return widths


def _layout_tile_tags(
    caption: QRect,
    tags: tuple[TileTag, ...],
    metrics: QFontMetrics,
    *,
    max_tags: int = MAX_TILE_TAGS,
) -> _TileTagLayout:
    if not tags or caption.width() <= 0 or caption.height() <= 0:
        return _TileTagLayout((), None)

    visible = tags[:max_tags]
    has_overflow = len(tags) > max_tags
    row_gap = 3
    col_gap = 4
    pill_h = min(max(16, metrics.height() + 4), max(15, (caption.height() - row_gap) // 2))
    pad_left = 5
    pad_right = 3
    text_close_gap = 2
    close_w = max(12, pill_h - 4)
    min_pill_w = pad_left + text_close_gap + close_w + pad_right + 6
    ellipsis_w = max(18, metrics.horizontalAdvance("…") + 10) if has_overflow else 0
    avail_w = caption.width()

    def natural_width(item: TileTag | None) -> int:
        if item is None:
            return ellipsis_w
        return min(
            avail_w,
            pad_left + metrics.horizontalAdvance(item.name) + text_close_gap + close_w + pad_right,
        )

    sequence: list[TileTag | None] = list(visible)
    if has_overflow:
        sequence.append(None)

    # First try natural 2-row flow-wrap so full tag names stay untruncated whenever they fit.
    row0: list[TileTag | None] = []
    row1: list[TileTag | None] = []
    w0 = 0
    w1 = 0
    fits_naturally = True
    for item in sequence:
        item_w = natural_width(item)
        if not row1 and (not row0 or w0 + col_gap + item_w <= avail_w):
            w0 = item_w if not row0 else w0 + col_gap + item_w
            row0.append(item)
        else:
            next_w1 = item_w if not row1 else w1 + col_gap + item_w
            if next_w1 > avail_w:
                fits_naturally = False
            w1 = next_w1
            row1.append(item)

    if fits_naturally:
        rows = [row0] + ([row1] if row1 else [])
    elif len(visible) == 1:
        rows = [sequence]
    elif len(visible) == 2:
        if natural_width(visible[0]) + col_gap + natural_width(visible[1]) <= avail_w:
            rows = [[visible[0], visible[1]], [None]] if has_overflow else [[visible[0], visible[1]]]
        else:
            rows = [[visible[0]], [visible[1], None] if has_overflow else [visible[1]]]
    else:
        rows = [
            [visible[0], visible[1]],
            [visible[2], None] if has_overflow else [visible[2]],
        ]

    pills: list[_TagPillLayout] = []
    ellipsis_rect: QRect | None = None
    for row_index, row_items in enumerate(rows[:2]):
        y = caption.top() + 1 + row_index * (pill_h + row_gap)
        row_tags = [item for item in row_items if item is not None]
        row_has_ellipsis = any(item is None for item in row_items)
        gaps = col_gap * max(0, len(row_items) - 1)
        reserved = ellipsis_w if row_has_ellipsis else 0
        budget = max(1, avail_w - gaps - reserved)
        desired = [natural_width(tag) for tag in row_tags]
        tag_widths = _fit_row_widths(desired, budget, min_pill_w)

        x = caption.left()
        tag_cursor = 0
        for item in row_items:
            if item is None:
                ellipsis_rect = QRect(x, y, ellipsis_w, pill_h)
                x += ellipsis_w + col_gap
                continue
            w = tag_widths[tag_cursor]
            tag_cursor += 1
            pill_rect = QRect(x, y, w, pill_h)
            actual_close_w = min(close_w, max(10, w - pad_left - pad_right))
            close_rect = QRect(
                pill_rect.right() - pad_right - actual_close_w + 1,
                y + 1,
                actual_close_w,
                max(1, pill_h - 2),
            )
            text_w = max(0, close_rect.left() - pill_rect.left() - pad_left - text_close_gap)
            text_rect = QRect(pill_rect.left() + pad_left, y, text_w, pill_h)
            elided = metrics.elidedText(item.name, Qt.TextElideMode.ElideRight, text_w)
            pills.append(_TagPillLayout(item, pill_rect, text_rect, close_rect, elided))
            x += w + col_gap

    return _TileTagLayout(tuple(pills), ellipsis_rect)


class _ThumbnailDelegate(QStyledItemDelegate):
    """Paint one square thumbnail and up to three removable tag pills underneath."""

    def __init__(self, grid: GalleryGrid) -> None:
        super().__init__(grid)
        self._grid = grid

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return self._grid.gridSize()

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        option = QStyleOptionViewItem(option)
        self.initStyleOption(option, index)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        focused = bool(option.state & QStyle.StateFlag.State_HasFocus)
        side = self._grid.iconSize().width()
        tile, image_area, caption = _tile_rects(option.rect, side)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if selected or focused:
            painter.setBrush(QColor("#e8f1fc") if selected else Qt.BrushStyle.NoBrush)
            painter.setPen(QColor("#075fcc"))
            painter.drawRoundedRect(tile, 6, 6)
        painter.fillRect(image_area, QColor("#edf1f6"))
        digest = index.data(Qt.ItemDataRole.UserRole)
        self._grid.thumbnail_icon(digest).paint(painter, image_area, Qt.AlignmentFlag.AlignCenter)

        tag_font = _tile_tag_font(option.font, side)
        painter.setFont(tag_font)
        metrics = QFontMetrics(tag_font)
        tags: tuple[TileTag, ...] = index.data(TILE_TAGS_ROLE) or ()
        if not tags:
            painter.setPen(QColor("#8896a8"))
            painter.drawText(
                QRect(caption.left(), caption.top() + 1, caption.width(), max(16, metrics.height() + 4)),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                "无标签",
            )
            painter.restore()
            return

        layout = _layout_tile_tags(caption, tags, metrics)
        hovered = self._grid.hovered_remove_target
        for pill in layout.pills:
            if pill.tag.is_model:
                bg = QColor("#e8f3ef")
                border = QColor("#9cbdb2")
                fg = QColor("#3d5c54")
            else:
                bg = QColor("#d7eee5")
                border = QColor("#7fb3a0")
                fg = QColor("#1d473c")
            painter.setBrush(bg)
            painter.setPen(QPen(border, 1))
            painter.drawRoundedRect(QRectF(pill.rect).adjusted(0.5, 0.5, -0.5, -0.5), 5.0, 5.0)
            painter.setPen(fg)
            painter.drawText(
                pill.text_rect,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                pill.text,
            )
            is_hovered = hovered == (digest, pill.tag.tag_id)
            if is_hovered:
                painter.setBrush(QColor("#b9dfd2"))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(QRectF(pill.close_rect), 3.0, 3.0)
            painter.setPen(QColor("#0f3d35") if is_hovered else QColor("#2c6256"))
            painter.drawText(pill.close_rect, Qt.AlignmentFlag.AlignCenter, "×")

        if layout.ellipsis_rect is not None:
            painter.setBrush(QColor("#edf2f7"))
            painter.setPen(QPen(QColor("#b8c4d4"), 1))
            painter.drawRoundedRect(
                QRectF(layout.ellipsis_rect).adjusted(0.5, 0.5, -0.5, -0.5), 5.0, 5.0
            )
            painter.setPen(QColor("#4b5d73"))
            painter.drawText(layout.ellipsis_rect, Qt.AlignmentFlag.AlignCenter, "…")
        painter.restore()


class GalleryDropArea(QStackedWidget):
    """Accept Explorer file copies over either the grid or its empty state."""

    paths_dropped = Signal(tuple)
    import_available = True

    def _accept_copy(self, event: QDropEvent) -> bool:
        if (
            self.import_available
            and event.possibleActions() & Qt.DropAction.CopyAction
            and event.mimeData().hasUrls()
        ):
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            return True
        event.ignore()
        return False

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        self._accept_copy(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        self._accept_copy(event)

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if not urls or not all(url.isLocalFile() for url in urls):
            event.ignore()
            return
        if self._accept_copy(event):
            self.paths_dropped.emit(tuple(Path(url.toLocalFile()) for url in urls))


class GalleryGrid(_ImageListWidget):
    """Keep the original selection gestures and scale the thumbnail grid."""

    thumbnail_needed = Signal(str)
    zoom_changed = Signal(int)
    tag_remove_requested = Signal(str, int)

    def __init__(self, thumbnail_side: int) -> None:
        super().__init__()
        self._icons: OrderedDict[str, QIcon] = OrderedDict()
        self._placeholder = self.style().standardIcon(QStyle.StandardPixmap.SP_FileIcon)
        self._failed_icon = self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxWarning)
        self.thumbnail_side = thumbnail_side
        self.zoom_percent = 100
        self._wheel_remainder = 0
        self._hovered_remove: tuple[str, int] | None = None
        self.setMouseTracking(True)
        self.set_zoom(100)
        self.setItemDelegate(_ThumbnailDelegate(self))

    @property
    def hovered_remove_target(self) -> tuple[str, int] | None:
        return self._hovered_remove

    def _hit_test_remove(self, pos: QPoint) -> tuple[str, int] | None:
        item = self.itemAt(pos)
        if item is None:
            return None
        digest = item.data(Qt.ItemDataRole.UserRole)
        tags: tuple[TileTag, ...] = item.data(TILE_TAGS_ROLE) or ()
        if not digest or not tags:
            return None
        side = self.iconSize().width()
        _, _, caption = _tile_rects(self.visualItemRect(item), side)
        if not caption.contains(pos):
            return None
        metrics = QFontMetrics(_tile_tag_font(self.font(), side))
        layout = _layout_tile_tags(caption, tags, metrics)
        for pill in layout.pills:
            if pill.close_rect.adjusted(-2, -1, 2, 1).contains(pos):
                return (digest, pill.tag.tag_id)
        return None

    def _set_hovered_remove(self, target: tuple[str, int] | None) -> None:
        if target == self._hovered_remove:
            return
        self._hovered_remove = target
        if target is not None:
            self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.viewport().unsetCursor()
        self.viewport().update()

    def thumbnail_icon(self, digest: str | None) -> QIcon:
        """Request thumbnail bytes only when the view tries to paint a tile."""
        if not digest:
            return self._placeholder
        if digest in self._icons:
            self._icons.move_to_end(digest)
            return self._icons[digest]
        self.thumbnail_needed.emit(digest)
        return self._placeholder

    def cache_thumbnails(self, decoded: dict[str, DecodedImage]) -> None:
        for sha, result in decoded.items():
            self._icons[sha] = (
                self._failed_icon if result.error else QIcon(QPixmap.fromImage(result.image))
            )
        while len(self._icons) > THUMBNAIL_CACHE_SIZE:
            self._icons.popitem(last=False)
        self.viewport().update()

    def clear_thumbnail_cache(self) -> None:
        self._icons.clear()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._resize_thumbnails()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        self._set_hovered_remove(self._hit_test_remove(event.position().toPoint()))
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self._set_hovered_remove(None)
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = event.position().toPoint()
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._hit_test_remove(pos)
            if hit is not None:
                event.accept()
                self._set_hovered_remove(None)
                self.tag_remove_requested.emit(hit[0], hit[1])
                return
        item = self.itemAt(pos)
        if item is not None and event.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.MiddleButton,
        ):
            with QSignalBlocker(self):
                self.setCurrentItem(item, QItemSelectionModel.SelectionFlag.NoUpdate)
                super().mousePressEvent(event)
            self.itemSelectionChanged.emit()
        else:
            super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._hit_test_remove(event.position().toPoint()) is not None
        ):
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._wheel_remainder = 0
            super().wheelEvent(event)
            return

        delta = event.angleDelta().y()
        if not delta:
            delta = event.pixelDelta().y() * (WHEEL_ANGLE_PER_STEP // WHEEL_PIXELS_PER_STEP)
        if not delta:
            super().wheelEvent(event)
            return
        event.accept()
        # Accumulate high-resolution wheel events, discarding leftover motion on reversal.
        if self._wheel_remainder * delta < 0:
            self._wheel_remainder = 0
        total = self._wheel_remainder + delta
        steps, remainder = divmod(abs(total), WHEEL_ANGLE_PER_STEP)
        direction = 1 if total >= 0 else -1
        self._wheel_remainder = direction * remainder
        if steps:
            anchor = self.itemAt(event.position().toPoint())
            previous_size = self.gridSize()
            self.step_zoom(direction * steps)
            if anchor is not None and self.gridSize() != previous_size:
                self.scrollToItem(anchor)

    def step_zoom(self, steps: int) -> None:
        """Use the same zoom increments for the wheel and the toolbar."""
        self.set_zoom(self.zoom_percent + THUMBNAIL_ZOOM_STEP * steps)

    def set_zoom(self, percent: int) -> None:
        """Set the requested thumbnail scale (minimum 50%, unbounded upper zoom)."""
        previous = self.zoom_percent
        self.zoom_percent = max(50, percent)
        self._resize_thumbnails()
        if self.zoom_percent != previous:
            self.zoom_changed.emit(self.zoom_percent)

    def _resize_thumbnails(self) -> None:
        side = min(
            round(self.thumbnail_side * self.zoom_percent / 100),
            max(48, self.viewport().width() - 24),
        )
        tag_h = _tile_tag_area_height(side)
        target_grid = QSize(side + 16, side + tag_h + 18)
        if self.iconSize().width() != side or self.gridSize() != target_grid:
            self.setIconSize(QSize(side, side))
            self.setGridSize(target_grid)


def decode_image(path: Path, max_side: int, *, expected_sha: str | None = None) -> DecodedImage:
    """Decode by content, applying orientation and scaling before Qt delivery."""
    if expected_sha is not None:
        try:
            with path.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != expected_sha:
                    return DecodedImage(QImage(), "原图内容已变更，请重新登记目录。")
                handle.seek(0)
                with Image.open(handle) as source:
                    oriented = ImageOps.exif_transpose(source)
                    oriented.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                    return DecodedImage(pil_to_qimage(oriented))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            return DecodedImage(QImage(), str(error))
    reader = QImageReader(str(path))
    reader.setDecideFormatFromContent(True)
    reader.setAutoTransform(True)
    original = reader.size()
    if original.isValid() and max(original.width(), original.height()) > max_side:
        reader.setScaledSize(
            original.scaled(QSize(max_side, max_side), Qt.AspectRatioMode.KeepAspectRatio)
        )
    image = reader.read()
    if not image.isNull():
        return DecodedImage(image)
    try:
        # Managed files have no extension; Qt also rejects HEIC or oversized buffers.
        with Image.open(path) as source:
            oriented = ImageOps.exif_transpose(source)
            oriented.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            return DecodedImage(pil_to_qimage(oriented))
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        return DecodedImage(image, reader.errorString() if reader.errorString() != "Unknown error" else str(error))


PREVIEW_DECODE_SIDE = 3200
PREVIEW_MAX_ZOOM = 8.0
PREVIEW_WHEEL_STEP = 1.2
PREVIEW_PAN_MIN_VISIBLE = 48


class LibraryPreview(QWidget):
    """Decode one preview in the background and zoom around the pointer."""

    zoom_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("libraryPreview")
        self.setAccessibleName("图片预览")
        self.setToolTip("Ctrl + 滚轮缩放，放大后按住左键拖动")
        self.setMinimumHeight(160)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self._task = LatestTask[DecodedImage](self)
        self._pixmap = QPixmap()
        self._zoom = 1.0
        self._offset = QPointF()
        self._drag_position: QPointF | None = None
        self._message = QLabel(self)
        self._message.setObjectName("libraryPreviewMessage")
        self._message.setTextFormat(Qt.TextFormat.PlainText)
        self._message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._message.setWordWrap(True)
        self._message.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout = QStackedLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.addWidget(self._message)
        self.show_path(None)

    @property
    def busy(self) -> bool:
        """Report an outstanding preview decode."""
        return self._task.busy

    def invalidate(self) -> None:
        """Ignore queued preview updates during application shutdown."""
        self._task.invalidate()

    def show_path(self, path: Path | None, *, expected_sha: str | None = None) -> None:
        """Load a bounded preview and reset the view for each new image."""
        self._pixmap = QPixmap()
        self.fit_image()
        self._message.show()
        if path is None:
            self._task.invalidate()
            self._message.setText("选择图片查看预览")
            return
        self._message.setText("正在读取预览…")
        self._task.submit(
            lambda: decode_image(path, PREVIEW_DECODE_SIDE, expected_sha=expected_sha),
            self._decoded,
            self._failed,
        )

    def fit_image(self) -> None:
        """Restore the initial image position and fit scale."""
        self._zoom = 1.0
        self._offset = QPointF()
        self._drag_position = None
        self.unsetCursor()
        self.zoom_changed.emit(100)
        self.update()

    def _decoded(self, result: DecodedImage) -> None:
        if result.error or result.image.isNull():
            self._failed(result.error or "文件中没有可预览的图片。")
            return
        self._pixmap = QPixmap.fromImage(result.image)
        self._message.hide()
        self.update()

    def _failed(self, message: str) -> None:
        self._message.setText(f"无法读取预览。{message}")
        self._message.show()

    def _center(self) -> QPointF:
        return QPointF(self.width() / 2, self.height() / 2)

    def _image_rect(self) -> QRectF:
        scale = min(self.width() / self._pixmap.width(), self.height() / self._pixmap.height())
        width = self._pixmap.width() * scale * self._zoom
        height = self._pixmap.height() * scale * self._zoom
        center = self._center() + self._offset
        return QRectF(center.x() - width / 2, center.y() - height / 2, width, height)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(event.rect(), QColor("#101e31"))
        if not self._pixmap.isNull():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawPixmap(self._image_rect(), self._pixmap, QRectF(self._pixmap.rect()))

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pixmap.isNull() or not event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            super().wheelEvent(event)
            return
        event.accept()
        vertical = event.angleDelta().y() or event.pixelDelta().y()
        if not vertical:
            return
        # Mouse wheels often report 120 units per detent. Trackpads may report fractions.
        steps = max(-12.0, min(12.0, vertical / 120))
        zoom = max(1.0, min(PREVIEW_MAX_ZOOM, self._zoom * PREVIEW_WHEEL_STEP ** steps))
        if zoom == self._zoom:
            return
        if zoom == 1.0:
            self.fit_image()
            return
        pointer = event.position() - self._center()
        self._offset = pointer + (self._offset - pointer) * (zoom / self._zoom)
        self._zoom = zoom
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.zoom_changed.emit(round(zoom * 100))
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._zoom > 1.0:
            self._drag_position = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_position is None or not event.buttons() & Qt.MouseButton.LeftButton:
            super().mouseMoveEvent(event)
            return
        delta = event.position() - self._drag_position
        self._drag_position = event.position()
        image = self._image_rect()
        limit_x = (self.width() + image.width()) / 2 - min(PREVIEW_PAN_MIN_VISIBLE, image.width())
        limit_y = (self.height() + image.height()) / 2 - min(PREVIEW_PAN_MIN_VISIBLE, image.height())
        self._offset = QPointF(
            max(-limit_x, min(limit_x, self._offset.x() + delta.x())),
            max(-limit_y, min(limit_y, self._offset.y() + delta.y())),
        )
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_position is not None:
            self._drag_position = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)
