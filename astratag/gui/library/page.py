"""SQLite-backed manual review workspace coordinator and PySide6 layout assembly."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from threading import Event

from PySide6.QtCore import QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QScreen, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ...library import Asset, AssetSource, Library, OutOfTagCompactResult, Tag, TrashAssetsResult
from ...library.output_archive import OutputArchiveResult
from ..widgets.tag_panels import RatingActions, TagPanel
from .archiving import _ArchivingMixin
from .constants import (
    LOGGER,
    OUTPUT_SOURCE,
    SOURCE_NAMES,
    SUGGESTION_STATUS,
    THUMBNAIL_BATCH,
    THUMBNAIL_DECODE_SIDE,
    THUMBNAIL_SIDE,
    GalleryQuery,
    _text_label,
    _trash_icon,
)
from .editor import (
    RATINGS,
    AnnotationDraft,
    CurrentImageTags,
    EditorTagList,
    label_actions,
    line_edit,
)
from .gallery import _GalleryMixin
from .importer import ImportSummary
from .media import DecodedImage, GalleryDropArea, GalleryGrid, LatestTask, LibraryPreview
from .tagging import _TaggingMixin

__all__ = [
    "OUTPUT_SOURCE",
    "SOURCE_NAMES",
    "SUGGESTION_STATUS",
    "THUMBNAIL_BATCH",
    "THUMBNAIL_DECODE_SIDE",
    "THUMBNAIL_SIDE",
    "GalleryQuery",
    "LibraryPage",
]


class LibraryPage(_GalleryMixin, _TaggingMixin, _ArchivingMixin, QWidget):
    """Browse imported images, review suggestions and commit manual observations."""

    activity_changed = Signal(str)
    _import_progress = Signal(int)

    def __init__(
        self,
        library: Library,
        parent: QWidget | None = None,
        *,
        project_root: Path | None = None,
        archive_root: Path | None = None,
        input_root: Path | None = None,
        out_of_tag_root: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self.library = library
        project = project_root or Path(__file__).resolve().parents[3]
        self._project_root = project
        self._input_root = input_root if input_root is not None else project / "input"
        self._archive_root = (
            archive_root
            if archive_root is not None
            else (library.original_dataset_root() or (project / "datasets" / "archived"))
        )
        self._out_of_tag_root = (
            out_of_tag_root if out_of_tag_root is not None else project / "datasets"
        )
        self._archiving = False
        self._assets: dict[str, Asset] = {}
        self._sources: dict[str, AssetSource] = {}
        self._items: dict[str, QListWidgetItem] = {}
        self._current_sha: str | None = None
        self._selection_order: list[str] = []
        self._editor_draft: AnnotationDraft | None = None
        self._drafts: dict[str, AnnotationDraft] = {}
        self._tags: dict[int, Tag] = {}
        self._group_filter: str | None = None
        self._closing = False
        self._loading = False
        self._import_cancel: Event | None = None
        self._import_errors: tuple[str, ...] = ()
        self._thumbnail_queue: OrderedDict[str, None] = OrderedDict()
        self._thumbnail_batch: tuple[str, ...] = ()
        self._thumbnail_decode_side = THUMBNAIL_DECODE_SIDE
        self._thumbnail_timer = QTimer(self)
        self._thumbnail_timer.setSingleShot(True)
        self._thumbnail_timer.setInterval(24)
        self._thumbnail_timer.timeout.connect(self._load_thumbnails)
        self._editing_tags = False
        self._deleting_assets = False
        self._syncing = False
        self._compacting_out_of_tag = False
        self._has_reversible_batch = False
        self._move_task = LatestTask[dict[int, int]](self)
        self._delete_task = LatestTask[int](self)
        self._trash_assets_task = LatestTask[TrashAssetsResult](self)
        self._compact_out_of_tag_task = LatestTask[OutOfTagCompactResult](self)
        self._query = LatestTask[GalleryQuery](self)
        self._thumbnail_task = LatestTask[dict[str, DecodedImage]](self)
        self._import_task = LatestTask[ImportSummary](self)
        self._archive_task = LatestTask[OutputArchiveResult](self)
        self._sync_task = LatestTask[dict[str, int]](self)
        self._import_progress.connect(self._progress, Qt.ConnectionType.QueuedConnection)
        self._build_ui()
        self._connect_actions()
        self._load_tags()
        self._load_source_kinds()
        self._load_history_status()
        total, untagged, counts = self.library.output_counts()
        with QSignalBlocker(self.tags_panel):
            if total > untagged:
                self.tags_panel.select_output("tagged")
                self.tags_panel.set_counts(None, output_counts=counts, pending_counts=None)
        self.refresh()

    @property
    def _mutating(self) -> bool:
        """Report whether a background catalog or filesystem mutation is currently running."""
        return (
            self._archiving
            or self._editing_tags
            or self._deleting_assets
            or self._syncing
            or self._compacting_out_of_tag
        )

    @property
    def operation_running(self) -> bool:
        """Report whether a filesystem mutation or import is currently active."""
        return self._mutating or self._import_cancel is not None

    def apply_workspace_paths(
        self,
        *,
        archive_root: Path,
        input_root: Path,
        out_of_tag_root: Path,
    ) -> None:
        """Update configurable archive, Input, and OUTOFTAG roots in place."""
        self._archive_root = archive_root
        self._input_root = input_root
        self._out_of_tag_root = out_of_tag_root
        self._update_gallery_controls()

    @property
    def busy(self) -> bool:
        """Report active workers so the shell can close without blocking Qt."""
        return (
            any(
                task.busy
                for task in (
                    self._query,
                    self._thumbnail_task,
                    self._import_task,
                    self._archive_task,
                    self._sync_task,
                    self._move_task,
                    self._delete_task,
                    self._trash_assets_task,
                    self._compact_out_of_tag_task,
                )
            )
            or self.preview.busy
            or self._thumbnail_timer.isActive()
        )

    @property
    def dirty_count(self) -> int:
        """Report how many images have unsaved annotation drafts."""
        return len(self._drafts)

    def prepare_close(self) -> None:
        """Stop queuing work and let any current image import finish safely."""
        self._closing = True
        self._filter_timer.stop()
        self._tag_timer.stop()
        self._query.invalidate()
        self._cancel_thumbnails()
        self.preview.invalidate()
        self.cancel_import()

    def _build_ui(self) -> None:
        self.tags_panel = TagPanel()
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._gallery_panel())
        splitter.addWidget(self._target_panel())
        splitter.setSizes([800, 328])
        splitter.setStretchFactor(0, 7)
        splitter.setStretchFactor(1, 2)

        self.detail_dialog = QDialog(self)
        self.detail_dialog.setWindowTitle("图片预览与标注")
        self.detail_dialog.setWindowModality(Qt.WindowModality.WindowModal)
        self._detail_screen: QScreen | None = None
        detail_layout = QVBoxLayout(self.detail_dialog)
        detail_layout.setContentsMargins(12, 12, 12, 12)
        self.detail_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.detail_splitter.setChildrenCollapsible(False)
        self.detail_splitter.addWidget(self._preview_panel())
        self.detail_splitter.addWidget(self._editor_panel())
        self.detail_splitter.setStretchFactor(0, 1)
        self.detail_splitter.setStretchFactor(1, 0)
        detail_layout.addWidget(self.detail_splitter, 1)
        self.detail_feedback = _text_label(secondary=True)
        self.detail_feedback.setWordWrap(True)
        self.detail_feedback.hide()
        detail_layout.addWidget(self.detail_feedback)

        self.status = _text_label("正在打开图库…", secondary=True)
        self.status.setWordWrap(True)
        self.status.setAccessibleName("图库操作状态")
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.import_details = QPushButton("查看导入错误")
        self.import_details.hide()
        footer = QHBoxLayout()
        footer.addWidget(self.status, 1)
        footer.addWidget(self.import_details)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 8)
        layout.setSpacing(8)
        header = QHBoxLayout()
        title = _text_label("手动分类归档")
        title.setObjectName("pageTitle")
        header.addWidget(title, 1)
        self.import_files_button = QPushButton("导入图片…")
        self.import_folder_button = QPushButton("导入目录…")
        import_tags_hint = "选中图库标签后，重复导入会将已有图片的标签替换为所选标签。"
        self.import_files_button.setToolTip(import_tags_hint)
        self.import_folder_button.setToolTip(f"包含子目录。{import_tags_hint}")
        self.cancel_import_button = QPushButton("停止导入")
        self.cancel_import_button.hide()
        self.sync_originals_button = QPushButton("同步原图")
        self.sync_originals_button.setToolTip(
            "扫描原图目录：按哈希同步移动或改名的图片，清理已删除的失效记录"
        )
        self.refresh_button = QPushButton("刷新")
        self.refresh_button.setToolTip("重新读取图库、外部导入和分类建议")
        for button in (
            self.import_files_button,
            self.import_folder_button,
            self.cancel_import_button,
            self.sync_originals_button,
            self.refresh_button,
        ):
            header.addWidget(button)
        layout.addLayout(header)
        layout.addWidget(self._filters_panel())
        layout.addWidget(splitter, 1)
        layout.addLayout(footer)

    def _filters_panel(self) -> QWidget:
        panel = QWidget()
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        self.match_mode = QComboBox()
        self.match_mode.setAccessibleName("标签匹配方式")
        self.match_mode.addItem("同时包含（交集）", True)
        self.match_mode.addItem("包含任意（并集）", False)
        self.rating_filter = QComboBox()
        self.rating_filter.addItem("全部分级", None)
        for key, display in RATINGS.items():
            self.rating_filter.addItem(display, key)
        self.rating_filter.setAccessibleName("内容分级筛选")
        self.source_filter = self.tags_panel.source_filter
        self.source_query = line_edit("搜索文件名或来源", "搜索来源")
        self.clear_filters_button = QPushButton("清空筛选")
        for widget in (self.match_mode, self.rating_filter):
            layout.addWidget(widget)
        layout.addWidget(self.source_query, 1)
        layout.addWidget(self.clear_filters_button)
        self.group_filter_button = QPushButton("作品组")
        self.group_filter_button.setCheckable(True)
        self.group_filter_button.setToolTip("按作品组名称筛选")
        layout.addWidget(self.group_filter_button)
        return panel

    def _gallery_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(258)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.grid = GalleryGrid(THUMBNAIL_SIDE)
        self.grid.setAccessibleName("图库缩略图，可多选")
        self.grid.setAccessibleDescription("在图片区按住 Ctrl 滚动滚轮可缩放缩略图")
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setMovement(QListView.Movement.Static)
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.grid.setWordWrap(False)
        self.grid.setUniformItemSizes(True)
        toolbar = QHBoxLayout()
        self.gallery_heading = _text_label("图片")
        self.gallery_heading.setObjectName("panelTitle")
        toolbar.addWidget(self.gallery_heading)
        toolbar.addStretch(1)
        self.page_status = _text_label(secondary=True)
        toolbar.addWidget(self.page_status)
        self.compact_out_of_tag_button = QPushButton("压缩 OUTOFTAG")
        self.compact_out_of_tag_button.setToolTip(
            "将现有 OUTOFTAG 原图转为 <=512px WebP 训练缓存并清理冗余副本"
        )
        self.compact_out_of_tag_button.hide()
        toolbar.addWidget(self.compact_out_of_tag_button)
        self.archive_output_button = QPushButton("归档 Output")
        self.archive_output_button.setObjectName("primaryButton")
        toolbar.addWidget(self.archive_output_button)
        layout.addLayout(toolbar)

        self.gallery_content = GalleryDropArea()
        self.gallery_content.setAcceptDrops(True)
        self.gallery_content.paths_dropped.connect(self.start_import)
        self.gallery_content.setToolTip("从资源管理器拖入图片或目录，按当前图库筛选标签导入。")
        self.gallery_content.addWidget(self.grid)
        self.empty_gallery = QFrame()
        self.empty_gallery.setObjectName("galleryEmpty")
        empty_layout = QVBoxLayout(self.empty_gallery)
        self.empty_heading = _text_label()
        self.empty_heading.setObjectName("panelTitle")
        self.empty_detail = _text_label(secondary=True)
        self.empty_detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_detail.setWordWrap(True)
        self.empty_button = QPushButton()
        self._empty_action: Callable[[], None] = self.refresh_catalog
        self.empty_button.clicked.connect(lambda: self._empty_action())
        empty_layout.addStretch()
        empty_layout.addWidget(self.empty_heading, alignment=Qt.AlignmentFlag.AlignHCenter)
        empty_layout.addWidget(self.empty_detail)
        empty_layout.addWidget(self.empty_button, alignment=Qt.AlignmentFlag.AlignHCenter)
        empty_layout.addStretch()
        self.gallery_content.addWidget(self.empty_gallery)
        layout.addWidget(self.gallery_content, 1)
        layout.addWidget(self._output_actions())
        layout.addLayout(self._gallery_actions())
        return panel

    def _target_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(256)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.tags_panel, 1)
        self.tagging_actions = QWidget()
        actions_layout = QVBoxLayout(self.tagging_actions)
        actions_layout.setContentsMargins(0, 0, 0, 0)
        actions_layout.setSpacing(4)
        self.target_hint = _text_label(secondary=True)
        self.target_hint.setWordWrap(True)
        actions_layout.addWidget(self.target_hint)
        actions = QHBoxLayout()
        self.new_target_button = QPushButton("新建标签…")
        self.new_target_button.setToolTip("先选择所属分组，再新建标签")
        self.apply_target_button = QPushButton("追加目标标签")
        self.apply_target_button.setToolTip("中键单击标签可追加，双击标签可替换当前标签")
        self.apply_target_button.setObjectName("appendTagButton")
        actions.addWidget(self.new_target_button)
        actions.addWidget(self.apply_target_button)
        actions_layout.addLayout(actions)
        layout.addWidget(self.tagging_actions)
        self.current_image_tags = CurrentImageTags()
        layout.addWidget(self.current_image_tags)
        self.rating_actions = RatingActions()
        layout.addWidget(self.rating_actions)
        return panel

    def _output_actions(self) -> QWidget:
        panel = QWidget()
        actions = QHBoxLayout(panel)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(4)
        self.out_of_tag_button = QPushButton("标为 OUTOFTAG")
        self.clear_output_tags_button = QPushButton("清除标签")
        self.clear_output_tags_button.setToolTip(
            "清除所选图的全部标签并从 Output 移除，保留 Input 原文件，下次推理可再次进入 Output。"
        )
        actions.addWidget(self.out_of_tag_button)
        actions.addWidget(self.clear_output_tags_button)
        actions.addStretch(1)
        self.output_actions = panel
        return panel

    def _gallery_actions(self) -> QHBoxLayout:
        controls = QHBoxLayout()
        controls.setSpacing(4)
        self.invert_button = QPushButton("反选")
        self.details_button = QPushButton("预览与标注…")
        self.bulk_button = QPushButton("批量编辑…")
        self.undo_button = QPushButton("撤销")
        for button in (self.invert_button, self.details_button, self.bulk_button, self.undo_button):
            controls.addWidget(button)
        controls.addStretch(1)
        self.zoom_out = QPushButton("−")
        self.zoom_reset = QPushButton("100%")
        self.zoom_in = QPushButton("+")
        for button, label in (
            (self.zoom_out, "缩小缩略图"),
            (self.zoom_reset, "重置缩略图比例"),
            (self.zoom_in, "放大缩略图"),
        ):
            button.setAccessibleName(label)
            button.setToolTip(f"{label} · 图片区 Ctrl+滚轮缩放")
            controls.addWidget(button)
        controls.addSpacing(6)
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.VLine)
        divider.setFrameShadow(QFrame.Shadow.Plain)
        divider.setStyleSheet("color: #c5ceda;")
        divider.setFixedHeight(18)
        controls.addWidget(divider)
        controls.addSpacing(2)
        self.delete_assets_button = QToolButton()
        self.delete_assets_button.setObjectName("dangerIconButton")
        self.delete_assets_button.setIcon(_trash_icon())
        self.delete_assets_button.setIconSize(QSize(16, 16))
        self.delete_assets_button.setFixedSize(28, 28)
        self.delete_assets_button.setAccessibleName("删除所选图片")
        self.delete_assets_button.setToolTip("删除所选图片（默认移入回收站）")
        controls.addWidget(self.delete_assets_button)
        return controls

    def _preview_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.image_title = _text_label("图片标注")
        self.image_title.setObjectName("panelTitle")
        self.image_info = _text_label(secondary=True)
        self.image_info.setWordWrap(True)
        self.image_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.preview = LibraryPreview()
        toolbar = QHBoxLayout()
        toolbar.addWidget(_text_label("Ctrl + 滚轮缩放 · 拖动查看", secondary=True))
        toolbar.addStretch(1)
        scale = _text_label("100%", secondary=True)
        scale.setAccessibleName("相对适应窗口的图片缩放比例")
        self.preview.zoom_changed.connect(lambda percent: scale.setText(f"{percent}%"))
        toolbar.addWidget(scale)
        fit = QPushButton("适应窗口")
        fit.setToolTip("重置图片缩放和位置")
        fit.clicked.connect(self.preview.fit_image)
        toolbar.addWidget(fit)
        layout.addWidget(self.image_title)
        layout.addLayout(toolbar)
        layout.addWidget(self.preview, 1)
        layout.addWidget(self.image_info)
        return panel

    def _editor_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(320)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 0, 0, 0)
        layout.setSpacing(4)

        self.editor = QWidget()
        wrapper = QVBoxLayout(self.editor)
        wrapper.setContentsMargins(0, 0, 0, 0)
        wrapper.setSpacing(6)
        self.editor_scroll = QScrollArea()
        self.editor_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.editor_scroll.setWidgetResizable(True)
        self.editor_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.editor_scroll.setMinimumHeight(160)
        editor_body = QWidget()
        self.editor_scroll.setWidget(editor_body)
        wrapper.addWidget(self.editor_scroll, 1)
        editor = QVBoxLayout(editor_body)
        editor.setContentsMargins(0, 0, 0, 0)
        editor.setSpacing(6)
        self.rating_editor = QComboBox()
        for key, display in RATINGS.items():
            self.rating_editor.addItem(display, key)
        self.rating_editor.setAccessibleName("这张图片的内容分级")
        fields = QFormLayout()
        fields.addRow("内容分级", self.rating_editor)
        editor.addLayout(fields)

        self.tag_search = line_edit("搜索名称或别名", "搜索可标注标签")
        editor.addWidget(self.tag_search)
        self.tag_list = EditorTagList()
        editor.addWidget(self.tag_list, 1)
        actions, self.tag_actions = label_actions()
        editor.addLayout(actions)

        self.suggestions_button = QPushButton("展开模型建议（0）")
        self.suggestions_button.setCheckable(True)
        self.suggestions_button.setAccessibleName("展开模型建议")
        editor.addWidget(self.suggestions_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.suggestions_panel = QWidget()
        self.suggestions_panel.hide()
        suggestions = QVBoxLayout(self.suggestions_panel)
        suggestions.setContentsMargins(0, 0, 0, 0)
        self.suggestions = QListWidget()
        self.suggestions.setObjectName("libraryTagRows")
        self.suggestions.setAccessibleName("模型建议与处理状态")
        self.suggestions.setMinimumHeight(72)
        self.suggestions.setMaximumHeight(124)
        suggestions.addWidget(self.suggestions)
        suggestion_actions = QHBoxLayout()
        self.accept_suggestion = QPushButton("接受选中建议")
        self.reject_suggestion = QPushButton("驳回选中建议")
        suggestion_actions.addWidget(self.accept_suggestion)
        suggestion_actions.addWidget(self.reject_suggestion)
        suggestion_actions.addStretch(1)
        suggestions.addLayout(suggestion_actions)
        editor.addWidget(self.suggestions_panel)

        save_controls = QHBoxLayout()
        self.discard_button = QPushButton("舍弃草稿")
        self.save_button = QPushButton("保存标注")
        self.archive_button = QPushButton("确认并下一张")
        self.archive_button.setObjectName("primaryButton")
        self.archive_button.setToolTip("归档当前图片并选择下一张 · Ctrl+Enter")
        save_controls.addWidget(self.discard_button)
        save_controls.addStretch(1)
        save_controls.addWidget(self.save_button)
        save_controls.addWidget(self.archive_button)
        wrapper.addLayout(save_controls)
        self.draft_status = _text_label(secondary=True)
        self.draft_status.hide()
        layout.addWidget(self.editor, 4)
        layout.addWidget(self.draft_status)
        return panel

    def _connect_actions(self) -> None:
        self.import_files_button.clicked.connect(self._choose_files)
        self.import_folder_button.clicked.connect(self._choose_directory)
        self.cancel_import_button.clicked.connect(self.cancel_import)
        self.import_details.clicked.connect(self._show_import_details)
        self.tags_panel.filter_changed.connect(self._filter_changed)
        self.tags_panel.new_group_requested.connect(self._create_tag_group)
        self.tags_panel.tags_move_requested.connect(
            self._move_tags, Qt.ConnectionType.QueuedConnection
        )
        self.tags_panel.tag_rename_requested.connect(
            self._rename_tag, Qt.ConnectionType.QueuedConnection
        )
        self.tags_panel.tag_delete_requested.connect(
            self._delete_tag, Qt.ConnectionType.QueuedConnection
        )
        self.source_filter.currentIndexChanged.connect(self._source_changed)
        self.clear_output_tags_button.clicked.connect(self._clear_output_tags)
        self.compact_out_of_tag_button.clicked.connect(self._compact_out_of_tag)
        self.archive_output_button.clicked.connect(self._archive_visible_output)
        self.out_of_tag_button.clicked.connect(self._mark_out_of_tag)
        self.tags_panel.target_changed.connect(self._update_gallery_controls)
        self.tags_panel.tag_activated.connect(lambda: self._apply_target(replace=True))
        self.tags_panel.tag_appended.connect(self._apply_target)
        self.rating_actions.activated.connect(self._apply_rating)
        self.current_image_tags.remove_requested.connect(self._remove_selected_tag)
        self.apply_target_button.clicked.connect(self._apply_target)
        self.new_target_button.clicked.connect(self._create_tag)
        self.clear_filters_button.clicked.connect(self._clear_filters)
        self.group_filter_button.clicked.connect(self._choose_group_filter)
        self._filter_timer = QTimer(self)
        self._filter_timer.setSingleShot(True)
        self._filter_timer.setInterval(160)
        self._filter_timer.timeout.connect(self._filter_changed)
        for combobox in (
            self.rating_filter,
            self.match_mode,
        ):
            combobox.currentIndexChanged.connect(self._filter_changed)
        self.source_query.textChanged.connect(self._filter_timer.start)
        self.grid.thumbnail_needed.connect(self._request_thumbnail)
        self.grid.tag_remove_requested.connect(self._remove_tile_tag)
        self.grid.itemSelectionChanged.connect(self._focus_selected)
        self.grid.currentItemChanged.connect(self._focus_selected)
        self.grid.itemDoubleClicked.connect(self._show_details)
        self.details_button.clicked.connect(lambda: self._show_details(self.grid.currentItem()))
        self.detail_dialog.finished.connect(lambda: self.preview.show_path(None))
        self.invert_button.clicked.connect(self._invert_selection)
        self.grid.zoom_changed.connect(self._on_grid_zoom_changed)
        self.zoom_out.clicked.connect(lambda: self.grid.step_zoom(-1))
        self.zoom_in.clicked.connect(lambda: self.grid.step_zoom(1))
        self.zoom_reset.clicked.connect(lambda: self.grid.set_zoom(100))
        self.bulk_button.clicked.connect(self._open_bulk_edit)
        self.delete_assets_button.clicked.connect(self._delete_selected_assets)
        self.undo_button.clicked.connect(self.undo_last)
        self.sync_originals_button.clicked.connect(self._sync_originals)
        self.refresh_button.clicked.connect(self.refresh_catalog)
        self.rating_editor.currentIndexChanged.connect(self._edit_rating)
        self._tag_timer = QTimer(self)
        self._tag_timer.setInterval(140)
        self._tag_timer.setSingleShot(True)
        self._tag_timer.timeout.connect(self._render_editor_tags)
        self.tag_search.textChanged.connect(self._tag_timer.start)
        self.tag_list.itemSelectionChanged.connect(self._update_editor_controls)
        for state, button in self.tag_actions.items():
            button.clicked.connect(lambda _checked=False, value=state: self._change_tags(value))
        self.suggestions_button.toggled.connect(self._toggle_suggestions)
        self.suggestions.itemSelectionChanged.connect(self._update_editor_controls)
        self.accept_suggestion.clicked.connect(lambda: self._decide_suggestion(True))
        self.reject_suggestion.clicked.connect(lambda: self._decide_suggestion(False))
        self.save_button.clicked.connect(self.save_current)
        self.archive_button.clicked.connect(lambda: self.save_current(archive=True))
        self.discard_button.clicked.connect(self._discard_current_draft)

        for key, owner, action in (
            ("Ctrl+S", self.detail_dialog, self.save_current),
            ("Ctrl+Return", self.detail_dialog, lambda: self.save_current(archive=True)),
            ("Ctrl+Tab", self, lambda: self._step_filter(1)),
            ("Ctrl+Shift+Tab", self, lambda: self._step_filter(-1)),
            ("F2", self, self._rename_selected_tag_group),
        ):
            shortcut = QShortcut(QKeySequence(key), owner)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(action)

    def _set_status(self, message: str) -> None:
        self.status.setText(message)
        if self.detail_dialog.isVisible():
            self.detail_feedback.setText(message)
            self.detail_feedback.setVisible(bool(message))

    def _report(self, action: str, error: str | Exception) -> None:
        LOGGER.warning("%s失败：%s", action, error)
        self._set_status(f"{action}失败。{error}")
