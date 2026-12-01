"""Form builders and settings persistence mixin for ModelPage."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ...ml.workflow import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CANDIDATES,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_PREDICT_BATCH_SIZE,
    DEFAULT_RESOLUTION,
    DEFAULT_SHUFFLE_COUNT,
)
from ..widgets.tag_panels import TrainingGroups
from .widgets import (
    BATCH_SIZES,
    DEFERRED_CALIBRATION_CHOICES,
    DEVICES,
    EARLY_STOPPING_CHOICES,
    KEEP_MODEL_CHOICES,
    LOG_LINE_LIMIT,
    READY_REPLAY_MAXS,
    READY_REPLAY_MINS,
    READY_REPLAY_RATIOS,
    REALTIME_REGISTER_CHOICES,
    RESOLUTIONS,
    TRAIN_STRENGTHS,
    TRAINING_GUIDE_MARKDOWN,
    _choice,
    _field,
    _hint,
    _numbers,
    _row,
    _TaskTabs,
)


class _ModelFormsMixin:
    """Layout assembly, task forms, and persisted widget settings for ModelPage."""

    def _settings_widgets(self) -> dict[str, QComboBox]:
        return {
            "train_mode": self.train_mode,
            "train_strength": self.train_strength,
            "train_model": self.train_model,
            "epochs": self.epochs,
            "batch": self.train_batch,
            "resolution": self.train_resolution,
            "learning_rate": self.learning_rate,
            "train_device": self.train_device,
            "ready_replay_ratio": self.ready_replay_ratio,
            "ready_replay_min": self.ready_replay_min,
            "ready_replay_max": self.ready_replay_max,
            "early_stopping": self.early_stopping,
            "deferred_calibration": self.deferred_calibration,
            "realtime_register": self.realtime_register,
            "keep_models": self.keep_models,
            "predict_model": self.predict_model,
            "predict_device": self.predict_device,
            "predict_batch": self.predict_batch,
            "fallback": self.fallback,
            "cache_group": self.cache_group,
            "cache_resolution": self.cache_resolution,
        }

    def settings_state(self) -> dict[str, object]:
        """Store model IDs and choices from the compact forms."""
        return {
            "tab": self.tabs.currentIndex(),
            "train_groups": self.train_groups.selected(),
            "predict_input_dir": self.predict_input_dir.text().strip(),
            "shuffle_pool_dirs": self.shuffle_pool_dirs(),
            "shuffle_count": self.shuffle_count.value(),
            **{key: widget.currentData() for key, widget in self._settings_widgets().items()},
        }

    def restore_settings(self, values: dict[str, object]) -> None:
        """Restore choices that are still available in this catalog."""
        groups = values.get("train_groups")
        if isinstance(groups, list):
            self.train_groups.select(group for group in groups if isinstance(group, str))
        predict_input_dir = values.get("predict_input_dir")
        if isinstance(predict_input_dir, str):
            self.predict_input_dir.setText(predict_input_dir.strip())
        pool_dirs = values.get("shuffle_pool_dirs")
        if isinstance(pool_dirs, list):
            self.set_shuffle_pool_dirs(path for path in pool_dirs if isinstance(path, str))
        else:
            pool_dir = values.get("shuffle_pool_dir")
            if isinstance(pool_dir, str) and pool_dir.strip():
                self.set_shuffle_pool_dirs([pool_dir.strip()])
        shuffle_count = values.get("shuffle_count")
        if type(shuffle_count) is int and 1 <= shuffle_count <= self.shuffle_count.maximum():
            self.shuffle_count.setValue(shuffle_count)
        for key, widget in self._settings_widgets().items():
            value = values.get(key)
            if key == "train_mode" and value == "continue" and self._unified is not None:
                value = "unified"
            if isinstance(value, (str, int, float)) and (index := widget.findData(value)) >= 0:
                widget.setCurrentIndex(index)
        tab = values.get("tab")
        if type(tab) is int and 0 <= tab < self.tabs.count():
            self.tabs.setCurrentIndex(tab)
        self._update_controls()

    def _build_ui(self) -> None:
        page = QVBoxLayout(self)
        page.setContentsMargins(16, 12, 16, 12)
        page.setSpacing(12)
        title = QLabel("训练与推理")
        title.setObjectName("pageTitle")
        page.addWidget(title)
        self.tabs = _TaskTabs()
        self.tabs.setObjectName("modelTabs")
        self.tabs.addTab(self._training_form(), "训练")
        self.tabs.addTab(self._inference_form(), "推理")
        self.tabs.addTab(self._cache_form(), "生成缓存")
        self.tabs.addTab(self._guide_form(), "训练说明")
        page.addWidget(self.tabs)

        log_section = QVBoxLayout()
        log_section.setSpacing(4)
        log_header = QHBoxLayout()
        log_header.setSpacing(8)
        log_title = QLabel("任务日志")
        log_title.setObjectName("panelTitle")
        log_header.addWidget(log_title)
        log_header.addStretch()
        self.open_summary_button = QPushButton("打开总结")
        self.open_summary_button.setToolTip("用系统默认程序打开本次训练生成的 Markdown 总结文件")
        self.open_summary_button.clicked.connect(self._open_summary)
        log_header.addWidget(self.open_summary_button)
        self.open_log_button = QPushButton("打开日志")
        self.open_log_button.clicked.connect(self._open_log)
        log_header.addWidget(self.open_log_button)
        self.stop_button = QPushButton("停止任务")
        self.stop_button.clicked.connect(self.stop)
        log_header.addWidget(self.stop_button)
        log_section.addLayout(log_header)
        self.status = _hint("尚未运行任务")
        self.status.setAccessibleName("任务状态")
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        log_section.addWidget(self.status)
        self.log = QPlainTextEdit()
        self.log.setAccessibleName("任务日志")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(LOG_LINE_LIMIT)
        fixed_font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        fixed_font.setPointSize(9)
        self.log.setFont(fixed_font)
        self.summary_view = QTextBrowser()
        self.summary_view.setAccessibleName("训练总结")
        self.summary_view.setReadOnly(True)
        self.summary_view.setOpenExternalLinks(False)
        self.summary_view.document().setDefaultStyleSheet(
            "body { color: #24354b; font-size: 10pt; line-height: 1.5; }"
            "h1 { font-size: 14pt; color: #164f92; margin: 4px 0 8px 0; }"
            "h2 { font-size: 11.5pt; color: #1d473c; margin: 12px 0 6px 0; }"
            "h3 { font-size: 10.5pt; color: #164f92; margin: 10px 0 4px 0; }"
            "blockquote { background: #f4f7fb; border-left: 3px solid #3574c4; "
            "margin: 6px 0 10px 0; padding: 6px 10px; color: #2d4059; }"
            "table { border-collapse: collapse; margin: 4px 0 10px 0; width: 100%; }"
            "th { background: #edf3fa; color: #164f92; font-weight: bold; padding: 4px 8px; "
            "border: 1px solid #c5ceda; }"
            "td { padding: 4px 8px; border: 1px solid #d7dfe9; }"
            "code { background: #f1f4f8; padding: 1px 4px; }"
        )
        self.summary_view.setMarkdown("*完成一次训练后，这里会展示渲染后的 Markdown 训练总结。*")
        self.output_tabs = QTabWidget()
        self.output_tabs.setObjectName("modelTabs")
        self.output_tabs.addTab(self.log, "运行日志")
        self.output_tabs.addTab(self.summary_view, "训练总结")
        log_section.addWidget(self.output_tabs, 1)
        page.addLayout(log_section, 1)
        self.tabs.currentChanged.connect(self._fit_tabs)
        self._fit_tabs(self.tabs.currentIndex())

    def _fit_tabs(self, index: int) -> None:
        # The active task controls the form height so unused rows don't push logs down.
        for tab in range(self.tabs.count()):
            height = QSizePolicy.Policy.Preferred if tab == index else QSizePolicy.Policy.Ignored
            self.tabs.widget(tab).setSizePolicy(QSizePolicy.Policy.Preferred, height)
        self.tabs.updateGeometry()

    @staticmethod
    def _form() -> tuple[QWidget, QVBoxLayout]:
        form = QWidget()
        layout = QVBoxLayout(form)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        return form, layout

    def _training_form(self) -> QWidget:
        form, layout = self._form()
        self.train_groups = TrainingGroups()
        layout.addWidget(self.train_groups)
        self.train_groups.changed.connect(self._update_controls)
        self.train_mode = _choice(
            "训练方式",
            (
                ("更新统一模型", "unified"),
                ("用已打标图片试训", "reviewed"),
                ("从已有模型接入", "continue"),
                ("独立训练", "standalone"),
            ),
            "unified",
            width=164,
        )
        self.train_model = _choice("已有模型", (), None, width=360)
        self.train_strength = _choice("训练强度", TRAIN_STRENGTHS, "auto", width=240)
        self.epochs = _numbers("轮数", (1, 5, 10, 15, 20, 30, 50, 80, 100), DEFAULT_EPOCHS)
        self.train_batch = _numbers("批量", BATCH_SIZES, DEFAULT_BATCH_SIZE)
        self.train_resolution = _numbers("分辨率", RESOLUTIONS, DEFAULT_RESOLUTION)
        self.train_device = _choice("训练设备", DEVICES, "auto")
        self.learning_rate = _numbers(
            "学习率", (0.0001, 0.0003, 0.0005, 0.0006, 0.001, 0.002, 0.003), DEFAULT_LEARNING_RATE
        )
        self.ready_replay_ratio = _choice("达标标签回放", READY_REPLAY_RATIOS, 1.0, width=164)
        self.ready_replay_min = _numbers("回放保底", READY_REPLAY_MINS, 20)
        self.ready_replay_max = _choice("回放封顶", READY_REPLAY_MAXS, 120, width=96)
        self.early_stopping = _choice("自动早停", EARLY_STOPPING_CHOICES, 0, width=108)
        self.deferred_calibration = _choice(
            "校准时机", DEFERRED_CALIBRATION_CHOICES, False, width=186
        )
        self.realtime_register = _choice(
            "实时上线", REALTIME_REGISTER_CHOICES, True, width=176
        )
        self.keep_models = _choice("保留模型", KEEP_MODEL_CHOICES, 3, width=124)
        self.train_model_row = _field("续训底模", self.train_model)
        _row(
            layout,
            _field("训练方式", self.train_mode),
            _field("训练强度", self.train_strength),
            self.train_model_row,
        )
        self.train_resolution_field = _field("分辨率 · px", self.train_resolution)
        _row(
            layout,
            _field("轮数", self.epochs),
            _field("批量", self.train_batch),
            _field("学习率", self.learning_rate),
            _field("设备", self.train_device),
            self.train_resolution_field,
        )
        self.ready_replay_min_field = _field("回放保底 · 张", self.ready_replay_min)
        self.ready_replay_max_field = _field("回放封顶", self.ready_replay_max)
        self.deferred_cal_field = _field("校准时机", self.deferred_calibration)
        self.realtime_reg_field = _field("实时上线", self.realtime_register)
        _row(
            layout,
            _field("达标标签(≥95%)回放", self.ready_replay_ratio),
            self.ready_replay_min_field,
            self.ready_replay_max_field,
            _field("自动早停", self.early_stopping),
            self.deferred_cal_field,
            self.realtime_reg_field,
            _field("保留模型", self.keep_models),
        )
        self.train_hint = _hint("")
        layout.addWidget(self.train_hint)
        self.train_button = QPushButton("开始训练")
        self.train_button.setObjectName("primaryButton")
        self.train_button.clicked.connect(self.start_training)
        self.review_button = QPushButton("检查训练样本")
        self.review_button.setToolTip("按人物统计已打标图片在训练集和验证集中的正、负作品组数")
        self.review_button.clicked.connect(self._check_reviews)
        _row(layout, self.train_button, self.review_button)
        self.train_mode.currentIndexChanged.connect(self._update_controls)
        self.train_strength.currentIndexChanged.connect(self._update_controls)
        self.ready_replay_ratio.currentIndexChanged.connect(self._update_controls)
        self.train_model.currentIndexChanged.connect(self._update_controls)
        layout.addStretch(1)
        return form

    def _inference_form(self) -> QWidget:
        form, layout = self._form()
        self.predict_model = _choice("推理模型", (), None, width=360)
        self.predict_device = _choice("推理设备", DEVICES, "auto")
        self.predict_batch = _numbers("推理批量", BATCH_SIZES, DEFAULT_PREDICT_BATCH_SIZE)
        self.fallback = _choice(
            "阈值未命中时的候选数量",
            (("关闭", 0), ("1 个", 1), ("3 个", 3), ("5 个", 5)),
            DEFAULT_CANDIDATES,
        )
        _row(layout, _field("推理模型", self.predict_model))
        _row(
            layout,
            _field("设备", self.predict_device),
            _field("批量", self.predict_batch),
            _field("补充候选", self.fallback),
        )
        fallback_info = "弱候选只在图片预览中供复核。自动标签采用通过校准阈值的匹配。"
        self.fallback.setToolTip(fallback_info)
        self.fallback.setAccessibleDescription(fallback_info)

        self.predict_input_dir = QLineEdit()
        self.predict_input_dir.setAccessibleName("推理输入目录")
        self.predict_input_dir.setMinimumWidth(320)
        self.predict_input_dir.setPlaceholderText(f"默认：{self._input_root}")
        self.predict_input_dir.setToolTip(
            "留空则默认推理项目 input 目录；可临时选择其他目录（仅读取并写入 Output，归档时不会删除原目录文件）"
        )
        self.predict_input_browse_button = QPushButton("选择目录…")
        self.predict_input_browse_button.clicked.connect(self._browse_predict_input)
        self.predict_input_reset_button = QPushButton("恢复默认")
        self.predict_input_reset_button.clicked.connect(self.predict_input_dir.clear)
        input_dir_row = QWidget()
        input_dir_layout = QHBoxLayout(input_dir_row)
        input_dir_layout.setContentsMargins(0, 0, 0, 0)
        input_dir_layout.setSpacing(8)
        input_dir_layout.addWidget(self.predict_input_dir, 1)
        input_dir_layout.addWidget(self.predict_input_browse_button)
        input_dir_layout.addWidget(self.predict_input_reset_button)
        layout.addWidget(_field("推理输入目录", input_dir_row))

        self.predict_hint = _hint("")
        layout.addWidget(self.predict_hint)
        self.predict_button = QPushButton("推理 Input")
        self.predict_button.setObjectName("primaryButton")
        self.predict_button.clicked.connect(self.start_prediction)
        self.view_output_button = QPushButton("查看 Output")
        self.view_output_button.clicked.connect(lambda: self.view_output_requested.emit())
        _row(layout, self.predict_button, self.view_output_button)

        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)
        layout.addWidget(separator)

        self.shuffle_pool_list = QListWidget()
        self.shuffle_pool_list.setAccessibleName("洗牌池目录列表")
        self.shuffle_pool_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.shuffle_pool_list.setMinimumHeight(58)
        self.shuffle_pool_list.setMaximumHeight(88)
        self.shuffle_pool_list.setToolTip(
            "参与洗牌的外部目录列表（洗牌时始终包含默认 Input 目录；仅扫描各目录顶层 jpg/png，不包含子目录）"
        )
        self.shuffle_add_button = QPushButton("添加目录…")
        self.shuffle_add_button.clicked.connect(self._browse_add_shuffle_pool)
        self.shuffle_remove_button = QPushButton("移除所选")
        self.shuffle_remove_button.clicked.connect(self.remove_selected_shuffle_pool_dirs)
        QShortcut(
            QKeySequence(Qt.Key.Key_Delete),
            self.shuffle_pool_list,
            context=Qt.ShortcutContext.WidgetShortcut,
        ).activated.connect(self.remove_selected_shuffle_pool_dirs)

        self.shuffle_count = QSpinBox()
        self.shuffle_count.setRange(1, 100000)
        self.shuffle_count.setSingleStep(100)
        self.shuffle_count.setValue(DEFAULT_SHUFFLE_COUNT)
        self.shuffle_count.setSuffix(" 张")
        self.shuffle_count.setMinimumWidth(104)
        self.shuffle_button = QPushButton("洗牌 Input")
        self.shuffle_button.setToolTip(
            "将项目 Input 与列表中所有洗牌池目录的顶层 jpg/png 洗牌，并放入指定数量到 Input"
        )
        self.shuffle_button.clicked.connect(self.start_shuffle)

        shuffle_header = QHBoxLayout()
        shuffle_header.setSpacing(10)
        shuffle_label = QLabel("洗牌池目录（默认含项目 input 目录）")
        shuffle_label.setBuddy(self.shuffle_pool_list)
        shuffle_header.addWidget(shuffle_label, 1)
        count_label = QLabel("放入 Input")
        count_label.setBuddy(self.shuffle_count)
        shuffle_header.addWidget(count_label)
        shuffle_header.addWidget(self.shuffle_count)
        shuffle_header.addWidget(self.shuffle_button)
        layout.addLayout(shuffle_header)

        pool_row = QHBoxLayout()
        pool_row.setSpacing(8)
        pool_row.addWidget(self.shuffle_pool_list, 1)
        pool_actions = QVBoxLayout()
        pool_actions.setContentsMargins(0, 0, 0, 0)
        pool_actions.setSpacing(6)
        pool_actions.addWidget(self.shuffle_add_button)
        pool_actions.addWidget(self.shuffle_remove_button)
        pool_actions.addStretch()
        pool_row.addLayout(pool_actions)
        layout.addLayout(pool_row)

        self.shuffle_hint = _hint("")
        layout.addWidget(self.shuffle_hint)
        layout.addStretch(1)
        self.predict_model.currentIndexChanged.connect(self._update_controls)
        self.predict_input_dir.textChanged.connect(self._update_controls)
        self.shuffle_pool_list.itemSelectionChanged.connect(self._update_controls)
        return form

    def _cache_form(self) -> QWidget:
        form, layout = self._form()
        self.cache_group = _choice("缓存分组", (), None, width=206)
        self.cache_resolution = _numbers("缓存分辨率", RESOLUTIONS, DEFAULT_RESOLUTION)
        _row(
            layout,
            _field("数据分组", self.cache_group),
            _field("分辨率 · px", self.cache_resolution),
        )
        self.cache_hint = _hint("")
        layout.addWidget(self.cache_hint)
        self.cache_button = QPushButton("生成所选分组缓存")
        self.cache_button.setObjectName("primaryButton")
        self.cache_button.clicked.connect(self.start_cache)
        layout.addWidget(self.cache_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addStretch(1)
        self.cache_group.currentIndexChanged.connect(self._update_controls)
        return form

    def _guide_form(self) -> QWidget:
        form, layout = self._form()
        self.guide_view = QTextBrowser()
        self.guide_view.setAccessibleName("训练说明文档")
        self.guide_view.setOpenExternalLinks(False)
        self.guide_view.setMinimumHeight(260)
        self.guide_view.setMaximumHeight(420)
        self.guide_view.document().setDocumentMargin(12)
        self.guide_view.document().setDefaultStyleSheet(
            "body { line-height: 1.55; } "
            "h1 { font-size: 16px; margin-bottom: 8px; } "
            "h2 { font-size: 13.5px; margin-top: 12px; margin-bottom: 6px; } "
            "table { border-collapse: collapse; margin: 6px 0; } "
            "th, td { border: 1px solid #d0d7de; padding: 5px 8px; text-align: left; } "
            "code { padding: 1px 4px; }"
        )
        self.guide_view.setMarkdown(TRAINING_GUIDE_MARKDOWN)
        layout.addWidget(self.guide_view)
        return form
