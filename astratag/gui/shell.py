"""Persistent desktop navigation around the manual library and settings."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QByteArray, Qt, QTimer, QUrl
from PySide6.QtGui import QCloseEvent, QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..library import Library
from .library import LibraryPage
from .model import ModelPage
from .runtime import export_session_log, load_preferences, save_preferences
from .settings_page import SettingsPage, WorkspaceSettings

LOGGER = logging.getLogger(__name__)

APP_STYLE = """
QWidget {
    background: #f3f5f8;
    color: #202939;
    font-size: 10pt;
    font-family: 'Microsoft YaHei UI', 'PingFang SC', 'Noto Sans CJK SC', 'Segoe UI', sans-serif;
}
QLabel { background: transparent; }
QPushButton, QToolButton {
    background: #ffffff; border: 1px solid #b7c3d2; border-radius: 5px;
    padding: 3px 9px; min-height: 21px;
}
QPushButton:hover, QToolButton:hover { background: #e8eef7; border-color: #526b8e; }
QPushButton:pressed, QToolButton:pressed { background: #d9e5f5; }
QPushButton:checked, QToolButton:checked {
    background: #075fcc; color: #ffffff; border-color: #075fcc;
}
QPushButton:focus, QToolButton:focus, QLineEdit:focus, QComboBox:focus {
    border: 2px solid #075fcc;
}
QPushButton:disabled, QToolButton:disabled {
    color: #657187; background: #e8ecf2; border-color: #c3cbd6;
}
QLineEdit, QSpinBox, QComboBox {
    background: #ffffff; border: 1px solid #a8b3c2; border-radius: 4px; padding: 5px;
}
QListWidget, QTableWidget, QTableView, QPlainTextEdit, QTextEdit, QScrollArea {
    background: #ffffff; border: 1px solid #c5ceda; border-radius: 4px;
    selection-background-color: #dceaff; selection-color: #172b4a;
}
QHeaderView::section { background: #e9eef5; color: #26364e; padding: 6px; border: 0; }
QProgressBar { border: 1px solid #a8b3c2; border-radius: 4px; text-align: center; }
QProgressBar::chunk { background: #97bced; }
QGroupBox { border: 1px solid #c5ceda; border-radius: 5px; margin-top: 10px; padding: 8px; }
QFrame#sidebar { background: #eaf0f6; border-right: 1px solid #c5ceda; }
QToolButton[nav="true"] {
    text-align: left; background: transparent; padding: 6px 10px;
    border: 1px solid transparent;
}
QToolButton[nav="true"]:hover { background: #dee8f4; }
QToolButton[nav="true"]:checked {
    color: #134a8b; background: #d9e8fb; border: 1px solid #b6cced; font-weight: bold;
}
QToolButton[nav="true"]:focus { border-color: #075fcc; }
QLabel#workspaceBrand { color: #172b4a; font-size: 15pt; font-weight: bold; }
QLabel#secondaryLabel { color: #45556b; }
QLabel#pageTitle { font-size: 17pt; font-weight: bold; color: #172b4a; }
QLabel#panelTitle { font-size: 11pt; font-weight: bold; color: #172b4a; }
QLabel#libraryPreviewMessage { color: #e7eef8; background: transparent; }
QPushButton#appendTagButton:enabled { background: #584199; color: white; border-color: #584199; }
QPushButton#appendTagButton:hover:enabled { background: #483283; }
QPushButton#appendTagButton:focus:enabled { border: 2px solid #151930; }
QFrame#galleryEmpty { background: white; border: 1px solid #c5ceda; border-radius: 5px; }
QLabel#currentImageTagTitle { color: #174940; font-weight: bold; }
QScrollArea#currentImageTagStrip { background: #edf7f3; border: 1px solid #6c9389; }
QWidget#currentImageTagSurface { background: #edf7f3; }
QWidget#assignedTag, QWidget#assignedTag QLabel {
    background: #d7eee5; color: #1d473c; border-radius: 8px;
}
QWidget#assignedTag QLabel#secondaryLabel { color: #3d5c54; }
QToolButton#removeAssignedTag {
    background: transparent; color: #174940; padding: 0px 3px; min-height: 20px;
    border-color: transparent;
}
QToolButton#removeAssignedTag:hover:enabled { background: #b9dfd2; }
QToolButton#removeAssignedTag:focus { border-color: #08796e; }
QTabWidget#modelTabs::pane { border: 1px solid #c5ceda; border-radius: 5px; }
QTabWidget#modelTabs QTabBar::tab {
    background: #e9eef5; color: #34465f; padding: 6px 14px;
    border: 1px solid transparent; border-top-left-radius: 5px; border-top-right-radius: 5px;
}
QTabWidget#modelTabs QTabBar::tab:selected { background: #dfeafb; color: #164f92; border-color: #a3bee0; }
QTabWidget#modelTabs QTabBar::tab:hover, QTabWidget#modelTabs QTabBar::tab:focus { border-color: #2c70b8; }
QPushButton#primaryButton:enabled { background: #075fcc; color: #ffffff; border-color: #075fcc; }
QPushButton#primaryButton:hover:enabled { background: #064da5; }
QPushButton#primaryButton:focus:enabled { border: 2px solid #123b64; }
QToolButton#dangerIconButton {
    background: #fff5f5; border: 1px solid #e3a8a8; border-radius: 5px;
    color: #c62828; padding: 3px; min-height: 21px;
}
QToolButton#dangerIconButton:hover:enabled { background: #fde8e8; border-color: #d32f2f; }
QToolButton#dangerIconButton:pressed:enabled { background: #fbd5d5; border-color: #b71c1c; }
QToolButton#dangerIconButton:focus:enabled { border: 2px solid #c62828; }
QToolButton#dangerIconButton:disabled {
    color: #657187; background: #e8ecf2; border-color: #c3cbd6;
}
QListWidget:focus { border: 2px solid #075fcc; }
QListWidget#libraryTagRows::item { min-height: 24px; padding-left: 4px; }
"""


class WorkspaceWindow(QMainWindow):
    """Host state-preserving pages and coordinate their background lifecycles."""

    def __init__(
        self, project_root: Path, data_dir: Path, log_path: Path, library: Library
    ) -> None:
        super().__init__()
        self.project_root = project_root
        self.data_dir = data_dir
        self.log_path = log_path
        self.library = library
        self._activities: dict[str, str] = {}
        self._exit_pending = False
        self.preferences = load_preferences(root=data_dir)
        self._workspace_settings = WorkspaceSettings.from_mapping(
            self.preferences.get("workspace_settings")
        )
        self.setWindowTitle("AstraTag · 图片收集与整理")
        self.resize(1460, 900)
        self.setMinimumSize(1000, 680)
        self.setStyleSheet(APP_STYLE)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(160)
        nav_layout = QVBoxLayout(sidebar)
        nav_layout.setContentsMargins(12, 20, 12, 12)
        nav_layout.setSpacing(4)
        brand = QLabel("AstraTag")
        brand.setObjectName("workspaceBrand")
        nav_layout.addWidget(brand)
        nav_layout.addSpacing(12)
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.archive_nav = self._nav_button("手动分类归档", 0)
        nav_layout.addWidget(self.archive_nav)
        self.model_nav = self._nav_button("训练与推理", 2)
        nav_layout.addWidget(self.model_nav)
        nav_layout.addStretch(1)
        self.task_label = QLabel()
        self.task_label.setWordWrap(True)
        self.task_label.setStyleSheet("color: #4c5d75; padding: 4px;")
        nav_layout.addWidget(self.task_label)
        nav_layout.addWidget(self._nav_button("设置与日志", 1))
        layout.addWidget(sidebar)

        self.pages = QStackedWidget()
        self.library_page = LibraryPage(
            library,
            project_root=project_root,
            archive_root=self._workspace_settings.resolved_archive_root(project_root, library),
            input_root=self._workspace_settings.resolved_input_root(project_root),
            out_of_tag_root=self._workspace_settings.resolved_out_of_tag_root(project_root),
        )
        self.library_page.activity_changed.connect(lambda text: self._set_activity("library", text))
        self.pages.addWidget(self.library_page)
        self.settings_page = SettingsPage(
            project_root, data_dir, log_path, library, self._workspace_settings
        )
        self.settings_status = self.settings_page.status_label
        self.settings_page.settings_applied.connect(self._apply_workspace_settings)
        self.settings_page.open_path_requested.connect(self._open_path)
        self.settings_page.export_log_requested.connect(self._export_log)
        self.pages.addWidget(self.settings_page)
        self.model_page = ModelPage(
            project_root,
            library,
            input_root=self._workspace_settings.resolved_input_root(project_root),
            cache_root=self._workspace_settings.resolved_cache_root(project_root),
            models_root=self._workspace_settings.resolved_models_root(project_root),
            encoder_model=self._workspace_settings.encoder_model,
            allow_download=self._workspace_settings.allow_download,
        )
        self.model_page.activity_changed.connect(lambda text: self._set_activity("models", text))
        self.model_page.catalog_changed.connect(self.library_page.open_output)
        self.model_page.view_output_requested.connect(self._show_output)
        self.model_page.state_changed.connect(self._sync_settings_availability)
        self.pages.addWidget(self.model_page)
        self._sync_settings_availability()
        model_settings = self.preferences.get("model_page")
        if isinstance(model_settings, dict):
            self.model_page.restore_settings(model_settings)
        layout.addWidget(self.pages, 1)
        self.setCentralWidget(central)
        self.nav_group.idClicked.connect(self._switch_page)

        geometry = self.preferences.get("window_geometry")
        if isinstance(geometry, str):
            self.restoreGeometry(QByteArray.fromBase64(geometry.encode("ascii", errors="ignore")))
        workspace = self.preferences.get("workspace_page")
        if workspace is None and self.preferences.get("navigation_page") == 2:
            workspace = "settings"
        page_index = (
            {"settings": 1, "models": 2}.get(workspace, 0) if isinstance(workspace, str) else 0
        )
        self._switch_page(page_index)

    def _set_activity(self, source: str, message: str) -> None:
        self._activities[source] = message
        if not self._exit_pending:
            self.task_label.setText("\n".join(text for text in self._activities.values() if text))
        self._sync_settings_availability()

    def _nav_button(self, text: str, page_index: int) -> QToolButton:
        button = QToolButton()
        button.setText(text)
        button.setAccessibleName(text)
        button.setToolTip(text)
        button.setProperty("nav", True)
        button.setCheckable(True)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.nav_group.addButton(button, page_index)
        return button

    def _switch_page(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        if index == 2:
            self.model_page.refresh_catalog()
        button = self.nav_group.button(index)
        if button is not None:
            button.setChecked(True)

    def _show_output(self) -> None:
        self.library_page.open_output()
        self._switch_page(0)

    def _sync_settings_availability(self) -> None:
        self.settings_page.set_config_enabled(
            not (self.library_page.operation_running or self.model_page.job_running)
        )

    def _apply_workspace_settings(self, settings: WorkspaceSettings) -> None:
        if self.library_page.operation_running or self.model_page.job_running:
            self.settings_page.set_settings(self._workspace_settings)
            self.settings_status.setText("请等待当前图库或模型任务结束后再修改路径配置。")
            return
        self._workspace_settings = settings
        archive_root = settings.resolved_archive_root(self.project_root, self.library)
        input_root = settings.resolved_input_root(self.project_root)
        out_of_tag_root = settings.resolved_out_of_tag_root(self.project_root)
        cache_root = settings.resolved_cache_root(self.project_root)
        models_root = settings.resolved_models_root(self.project_root)
        self.library_page.apply_workspace_paths(
            archive_root=archive_root,
            input_root=input_root,
            out_of_tag_root=out_of_tag_root,
        )
        self.model_page.apply_workspace_settings(
            input_root=input_root,
            cache_root=cache_root,
            models_root=models_root,
            encoder_model=settings.encoder_model,
            allow_download=settings.allow_download,
        )
        try:
            preferences = load_preferences(root=self.data_dir)
            preferences["workspace_settings"] = settings.to_dict()
            save_preferences(preferences, root=self.data_dir)
        except (OSError, ValueError) as error:
            LOGGER.exception("保存路径与模型配置失败")
            self.settings_status.setText(f"已即时应用，但保存配置失败：{error}")
            return
        self.settings_status.setText("路径与模型配置已应用并保存。")

    def _open_path(self, path: Path) -> None:
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.settings_status.setText(f"无法打开，请手动访问：{path}")

    def _export_log(self) -> None:
        try:
            exported = export_session_log(self.log_path)
        except OSError as error:
            LOGGER.exception("导出日志失败")
            self.settings_status.setText(f"导出日志失败：{error}")
            return
        self.settings_status.setText(f"本次日志已导出：{exported}")

    def closeEvent(self, event: QCloseEvent) -> None:
        """Let in-flight work finish safely before releasing the Qt workers."""
        if not self._exit_pending:
            count = self.library_page.dirty_count
            if (
                count
                and QMessageBox.question(
                    self,
                    "仍有标注草稿",
                    f"有 {count} 张图片的草稿尚未保存。舍弃草稿并退出？",
                    QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                != QMessageBox.StandardButton.Discard
            ):
                event.ignore()
                return
            if (
                self.model_page.job_running
                and QMessageBox.question(
                    self,
                    "模型任务正在运行",
                    "停止训练或推理任务并退出？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                != QMessageBox.StandardButton.Yes
            ):
                event.ignore()
                return
            self._exit_pending = True
            self.centralWidget().setEnabled(False)
            self.library_page.prepare_close()
            self.model_page.prepare_close()
        if self.library_page.busy or self.model_page.busy:
            event.ignore()
            self.task_label.setText("正在停止并保存…")
            QTimer.singleShot(120, self.close)
            return
        try:
            preferences = load_preferences(root=self.data_dir)
            preferences.pop("navigation_page", None)
            preferences.update(
                workspace_page=("library", "settings", "models")[self.pages.currentIndex()],
                workspace_settings=self._workspace_settings.to_dict(),
                model_page=self.model_page.settings_state(),
                window_geometry=bytes(self.saveGeometry().toBase64()).decode("ascii"),
            )
            save_preferences(preferences, root=self.data_dir)
        except (OSError, ValueError):
            LOGGER.exception("保存窗口状态失败")
        event.accept()
