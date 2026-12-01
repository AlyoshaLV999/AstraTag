"""Configurable workspace paths, DINOv3 backbone settings, and log utilities."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

if TYPE_CHECKING:
    from ..library import Library


def _resolve_dir(raw: str, default: Path, project_root: Path) -> Path:
    text = raw.strip()
    if not text:
        return default
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        return project_root / candidate
    return candidate


@dataclass(frozen=True, slots=True)
class WorkspaceSettings:
    """User-configurable paths and encoder loading preferences stored in preferences.json."""

    archive_root: str = ""
    out_of_tag_root: str = ""
    input_root: str = ""
    cache_root: str = ""
    models_root: str = ""
    encoder_model: str = ""
    allow_download: bool = True

    @classmethod
    def from_mapping(cls, raw: object) -> WorkspaceSettings:
        """Build validated settings from a stored mapping, falling back to defaults."""
        if not isinstance(raw, Mapping):
            return cls()

        def _text(key: str) -> str:
            value = raw.get(key)
            return value.strip() if isinstance(value, str) else ""

        allow_download = raw.get("allow_download")
        return cls(
            archive_root=_text("archive_root"),
            out_of_tag_root=_text("out_of_tag_root"),
            input_root=_text("input_root"),
            cache_root=_text("cache_root"),
            models_root=_text("models_root"),
            encoder_model=_text("encoder_model"),
            allow_download=allow_download if isinstance(allow_download, bool) else True,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize settings into a JSON-compatible dictionary."""
        return {
            "archive_root": self.archive_root,
            "out_of_tag_root": self.out_of_tag_root,
            "input_root": self.input_root,
            "cache_root": self.cache_root,
            "models_root": self.models_root,
            "encoder_model": self.encoder_model,
            "allow_download": self.allow_download,
        }

    def default_archive_root(self, project_root: Path, library: Library | None = None) -> Path:
        """Return the default Output archive directory when no custom override is configured."""
        registered = library.original_dataset_root() if library is not None else None
        return registered or (project_root / "datasets" / "archived")

    def resolved_archive_root(self, project_root: Path, library: Library | None = None) -> Path:
        """Resolve the Output archiving destination directory."""
        return _resolve_dir(
            self.archive_root, self.default_archive_root(project_root, library), project_root
        )

    def resolved_out_of_tag_root(self, project_root: Path) -> Path:
        """Resolve the parent directory containing OUTOFTAG/."""
        return _resolve_dir(self.out_of_tag_root, project_root / "datasets", project_root)

    def resolved_input_root(self, project_root: Path) -> Path:
        """Resolve the default Input directory used for inference, shuffling, and cleanup."""
        return _resolve_dir(self.input_root, project_root / "input", project_root)

    def resolved_cache_root(self, project_root: Path) -> Path:
        """Resolve the preprocessed image and feature cache root directory."""
        return _resolve_dir(self.cache_root, project_root / "cache" / "multilabel", project_root)

    def resolved_models_root(self, project_root: Path) -> Path:
        """Resolve the catalog model registry root directory."""
        return _resolve_dir(self.models_root, project_root / "models" / "multilabel", project_root)


class SettingsPage(QWidget):
    """Frontend configuration for workspace directories, DINOv3 backbone, and session logs."""

    settings_applied = Signal(object)
    open_path_requested = Signal(object)
    export_log_requested = Signal()

    def __init__(
        self,
        project_root: Path,
        data_dir: Path,
        log_path: Path,
        library: Library,
        settings: WorkspaceSettings,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.project_root = project_root
        self.data_dir = data_dir
        self.log_path = log_path
        self.library = library
        self._config_controls: list[QWidget] = []
        self._build_ui()
        self.set_settings(settings)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 16, 20, 16)
        outer.setSpacing(12)

        title = QLabel("设置与日志")
        title.setObjectName("pageTitle")
        outer.addWidget(title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        container = QWidget()
        body = QVBoxLayout(container)
        body.setContentsMargins(0, 0, 8, 0)
        body.setSpacing(12)

        body.addWidget(self._build_workspace_group())
        body.addWidget(self._build_environment_group())

        self.status_label = QLabel()
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        body.addWidget(self.status_label)
        body.addStretch(1)

        scroll.setWidget(container)
        outer.addWidget(scroll, 1)

    def _build_workspace_group(self) -> QGroupBox:
        group = QGroupBox("工作路径与模型配置")
        group.setMaximumWidth(980)
        group_layout = QVBoxLayout(group)
        group_layout.setSpacing(10)

        hint = QLabel(
            "所有自定义路径与模型设置均保存在本地用户配置中（preferences.json），不会写入代码仓库；留空即使用项目内默认路径。"
        )
        hint.setObjectName("secondaryLabel")
        hint.setTextFormat(Qt.TextFormat.PlainText)
        hint.setWordWrap(True)
        group_layout.addWidget(hint)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)
        grid.setColumnStretch(1, 1)

        default_archive = WorkspaceSettings().default_archive_root(self.project_root, self.library)
        default_out = self.project_root / "datasets"
        default_input = self.project_root / "input"
        default_cache = self.project_root / "cache" / "multilabel"
        default_models = self.project_root / "models" / "multilabel"

        self.archive_root_edit = self._add_dir_row(
            grid,
            0,
            "归档目标目录",
            f"默认：{default_archive}",
            "Output 归档时按标签分组移动原图的根目录（留空则优先使用已登记原图目录，否则使用项目内 datasets/archived）",
            default_archive,
            open_resolver=lambda: self.current_settings().resolved_archive_root(
                self.project_root, self.library
            ),
        )
        self.out_of_tag_root_edit = self._add_dir_row(
            grid,
            1,
            "OUTOFTAG 根目录",
            f"默认：{default_out}（子目录 OUTOFTAG/）",
            "存放 OUTOFTAG 压缩 WebP 文件的父目录（程序会在该目录下使用或创建 OUTOFTAG 子目录）",
            default_out,
            open_resolver=lambda: self.current_settings().resolved_out_of_tag_root(
                self.project_root
            ),
        )
        self.input_root_edit = self._add_dir_row(
            grid,
            2,
            "默认 Input 目录",
            f"默认：{default_input}",
            "推理、洗牌和归档清理默认使用的待处理图片目录",
            default_input,
            open_resolver=lambda: self.current_settings().resolved_input_root(self.project_root),
        )
        self.cache_root_edit = self._add_dir_row(
            grid,
            3,
            "训练缓存目录",
            f"默认：{default_cache}",
            "存放预处理图片与特征向量的缓存目录（体积较大时可改到其他磁盘）",
            default_cache,
        )
        self.models_root_edit = self._add_dir_row(
            grid,
            4,
            "模型注册目录",
            f"默认：{default_models}",
            "保存已训练与激活的多标签模型权重和快照目录",
            default_models,
        )
        self.encoder_model_edit = self._add_dir_row(
            grid,
            5,
            "预训练主干 (DINOv3)",
            "自动（优先本地缓存 ViT-L，回退 ViT-B；可填 HF 模型 ID 或选择本地模型目录）",
            "可填写 Hugging Face 模型 ID（如 facebook/dinov3-vitb16-pretrain-lvd1689m）或指向本地下载好的 DINOv3 模型目录",
            self.project_root,
            browse_label="选择本地目录…",
            dialog_title="选择本地 DINOv3 模型目录",
        )

        group_layout.addLayout(grid)

        self.allow_download_check = QCheckBox(
            "本地缺少预训练模型缓存时允许从 Hugging Face 在线下载（关闭则为纯离线模式）"
        )
        self.allow_download_check.clicked.connect(lambda _checked: self._emit_settings())
        self._config_controls.append(self.allow_download_check)
        group_layout.addWidget(self.allow_download_check)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.apply_button = QPushButton("应用并保存")
        self.apply_button.setObjectName("primaryButton")
        self.apply_button.clicked.connect(self._emit_settings)
        self.reset_all_button = QPushButton("全部恢复默认")
        self.reset_all_button.clicked.connect(self._reset_all)
        self._config_controls.extend((self.apply_button, self.reset_all_button))
        footer.addWidget(self.apply_button)
        footer.addWidget(self.reset_all_button)
        footer.addStretch(1)
        group_layout.addLayout(footer)
        return group

    def _add_dir_row(
        self,
        grid: QGridLayout,
        row: int,
        label_text: str,
        placeholder: str,
        tooltip: str,
        fallback_start: Path,
        *,
        browse_label: str = "选择目录…",
        dialog_title: str | None = None,
        open_resolver: Callable[[], Path] | None = None,
    ) -> QLineEdit:
        label = QLabel(label_text)
        field = QLineEdit()
        field.setAccessibleName(label_text)
        field.setPlaceholderText(placeholder)
        field.setToolTip(tooltip)
        field.returnPressed.connect(self._emit_settings)
        label.setBuddy(field)

        browse = QPushButton(browse_label)
        browse.setAccessibleName(f"{label_text} - {browse_label}")
        reset = QPushButton("恢复默认")
        reset.setAccessibleName(f"{label_text} - 恢复默认")

        def _choose() -> None:
            raw = field.text().strip()
            candidate = Path(raw).expanduser() if raw else fallback_start
            if not candidate.is_dir():
                candidate = candidate.parent if candidate.parent.is_dir() else self.project_root
            chosen = QFileDialog.getExistingDirectory(
                self, dialog_title or f"选择{label_text}", str(candidate)
            )
            if chosen:
                field.setText(chosen)
                self._emit_settings()

        def _reset() -> None:
            if field.text().strip():
                field.clear()
                self._emit_settings()
            else:
                field.clear()

        browse.clicked.connect(_choose)
        reset.clicked.connect(_reset)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(4)
        actions.addWidget(browse)
        actions.addWidget(reset)
        if open_resolver is not None:
            open_button = QPushButton("打开")
            open_button.setAccessibleName(f"打开{label_text}")
            open_button.clicked.connect(lambda: self.open_path_requested.emit(open_resolver()))
            actions.addWidget(open_button)

        self._config_controls.extend((field, browse, reset))
        grid.addWidget(label, row, 0)
        grid.addWidget(field, row, 1)
        grid.addLayout(actions, row, 2)
        return field

    def _build_environment_group(self) -> QGroupBox:
        group = QGroupBox("运行环境与日志")
        group.setMaximumWidth(980)
        rows = QGridLayout(group)
        rows.setSpacing(8)
        rows.setColumnStretch(1, 1)
        entries = (
            (
                "图库目录",
                self.library.root,
                f"{self.library.root}\n可通过 --library PATH 或 ASTRATAG_LIBRARY 环境变量指定",
            ),
            ("项目目录", self.project_root, str(self.project_root)),
            ("用户数据目录", self.data_dir, str(self.data_dir)),
            ("本次运行日志", self.log_path, str(self.log_path)),
        )
        for index, (label_text, path, tooltip) in enumerate(entries):
            name = QLabel(label_text)
            field = QLineEdit(str(path))
            field.setReadOnly(True)
            field.setAccessibleName(label_text)
            field.setCursorPosition(0)
            field.setToolTip(tooltip)
            name.setBuddy(field)
            rows.addWidget(name, index, 0)
            rows.addWidget(field, index, 1)

        open_library = QPushButton("打开图库目录")
        open_library.clicked.connect(lambda: self.open_path_requested.emit(self.library.root))
        open_data = QPushButton("打开用户目录")
        open_data.clicked.connect(lambda: self.open_path_requested.emit(self.data_dir))
        open_log = QPushButton("打开运行日志")
        open_log.clicked.connect(lambda: self.open_path_requested.emit(self.log_path))
        export_log = QPushButton("导出本次日志")
        export_log.clicked.connect(self.export_log_requested.emit)

        rows.addWidget(open_library, 0, 2, Qt.AlignmentFlag.AlignLeft)
        rows.addWidget(open_data, 2, 2, Qt.AlignmentFlag.AlignLeft)
        log_actions = QHBoxLayout()
        log_actions.setSpacing(4)
        log_actions.addWidget(open_log)
        log_actions.addWidget(export_log)
        rows.addLayout(log_actions, 3, 2)
        return group

    def current_settings(self) -> WorkspaceSettings:
        """Read the current values from the settings form."""
        return WorkspaceSettings(
            archive_root=self.archive_root_edit.text().strip(),
            out_of_tag_root=self.out_of_tag_root_edit.text().strip(),
            input_root=self.input_root_edit.text().strip(),
            cache_root=self.cache_root_edit.text().strip(),
            models_root=self.models_root_edit.text().strip(),
            encoder_model=self.encoder_model_edit.text().strip(),
            allow_download=self.allow_download_check.isChecked(),
        )

    def set_settings(self, settings: WorkspaceSettings) -> None:
        """Populate form fields without emitting change signals."""
        self.archive_root_edit.setText(settings.archive_root)
        self.out_of_tag_root_edit.setText(settings.out_of_tag_root)
        self.input_root_edit.setText(settings.input_root)
        self.cache_root_edit.setText(settings.cache_root)
        self.models_root_edit.setText(settings.models_root)
        self.encoder_model_edit.setText(settings.encoder_model)
        self.allow_download_check.setChecked(settings.allow_download)

    def set_config_enabled(self, enabled: bool) -> None:
        """Enable or disable editing workspace configuration during active background jobs."""
        for widget in self._config_controls:
            widget.setEnabled(enabled)

    def set_status(self, message: str) -> None:
        """Display non-blocking status feedback on the settings page."""
        self.status_label.setText(message)

    def _emit_settings(self) -> None:
        self.settings_applied.emit(self.current_settings())

    def _reset_all(self) -> None:
        self.set_settings(WorkspaceSettings())
        self._emit_settings()
