"""Submit and monitor desktop training, inference, shuffling, and cache operations."""

from __future__ import annotations

import codecs
import json
import logging
import os
import sqlite3
import sys
from collections.abc import Iterable
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import TextIO
from uuid import uuid4

from PySide6.QtCore import QProcess, QProcessEnvironment, QSignalBlocker, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QTextCursor
from PySide6.QtWidgets import QFileDialog, QWidget

from ...library import Library
from ...library.models import OUT_OF_TAG
from ...library.objects import resolved_within
from ...ml.registry import (
    UNIFIED_MODEL,
    RegisteredModel,
    get_unified_model,
    list_models,
    registry_path,
)
from ...ml.workflow import training_tag_groups
from .forms import _ModelFormsMixin
from .widgets import _ANSI_CONTROL, REPORT_BYTE_LIMIT, STOP_GRACE_MS

LOGGER = logging.getLogger("astratag.gui.model")


def _norm_dir_key(path: Path) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


class ModelPage(_ModelFormsMixin, QWidget):
    """Run one job at a time and keep files and model versions out of the forms."""

    activity_changed = Signal(str)
    catalog_changed = Signal()
    view_output_requested = Signal()
    state_changed = Signal()

    def __init__(
        self,
        project_root: Path,
        library: Library,
        parent: QWidget | None = None,
        *,
        input_root: Path | None = None,
        cache_root: Path | None = None,
        models_root: Path | None = None,
        encoder_model: str = "",
        allow_download: bool = True,
    ) -> None:
        super().__init__(parent)
        self.project_root = project_root.resolve()
        self.library = library
        self._input_root = (
            input_root.expanduser() if input_root is not None else self.project_root / "input"
        )
        self._cache_root = (
            cache_root.expanduser()
            if cache_root is not None
            else self.project_root / "cache" / "multilabel"
        )
        self._models_root = (
            models_root.expanduser()
            if models_root is not None
            else self.project_root / "models" / "multilabel"
        )
        self._encoder_model = encoder_model.strip()
        self._allow_download = allow_download
        self._script_path = self.project_root / "astratag" / "cli" / "workflow.py"
        self._trial_root = self.project_root / "logs" / "character-trials" / library.catalog_id
        self._review_groups: dict[str, set[int]] = {}
        self._registry = registry_path(
            self.project_root, library.catalog_id, models_root=self._models_root
        )
        self._models: dict[str, RegisteredModel] = {}
        self._unified: RegisteredModel | None = None
        self._closing = False
        self._running = False
        self._cancel_requested = False
        self._job = ""
        self._log_file: TextIO | None = None
        self._log_path: Path | None = None
        self._summary_path: Path | None = None
        self._log_failed = False
        self._stdout = ""
        self._stderr_pending = ""
        self._pending_cr = False
        self._stdout_decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._stderr_decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        self.process.readyReadStandardOutput.connect(self._read_stdout)
        self.process.readyReadStandardError.connect(self._read_stderr)
        self.process.errorOccurred.connect(self._process_error)
        self.process.finished.connect(self._finished)
        self.process.started.connect(self._started)
        self._stop_timer = QTimer(self)
        self._stop_timer.setSingleShot(True)
        self._stop_timer.setInterval(STOP_GRACE_MS)
        self._stop_timer.timeout.connect(self._force_stop)
        self._build_ui()
        self.refresh_catalog()

    @property
    def busy(self) -> bool:
        """Report whether the job subprocess has yet to exit."""
        return self._running

    @property
    def job_running(self) -> bool:
        """Include startup and shutdown in the active job state."""
        return self._running

    def _is_custom_input_root(self) -> bool:
        return _norm_dir_key(self._input_root) != _norm_dir_key(self.project_root / "input")

    def _is_custom_cache_root(self) -> bool:
        return _norm_dir_key(self._cache_root) != _norm_dir_key(
            self.project_root / "cache" / "multilabel"
        )

    def _is_custom_models_root(self) -> bool:
        return _norm_dir_key(self._models_root) != _norm_dir_key(
            self.project_root / "models" / "multilabel"
        )

    def apply_workspace_settings(
        self,
        *,
        input_root: Path,
        cache_root: Path,
        models_root: Path,
        encoder_model: str,
        allow_download: bool,
    ) -> None:
        """Apply updated workspace roots and backbone settings without restarting."""
        models_changed = _norm_dir_key(models_root) != _norm_dir_key(self._models_root)
        self._input_root = input_root
        self._cache_root = cache_root
        self._models_root = models_root
        self._encoder_model = encoder_model.strip()
        self._allow_download = allow_download
        self._registry = registry_path(
            self.project_root, self.library.catalog_id, models_root=self._models_root
        )
        self.predict_input_dir.setPlaceholderText(f"默认：{self._input_root}")
        if models_changed and not self._running and not self._closing:
            self.refresh_catalog()
        else:
            self._update_controls()

    def prepare_close(self) -> None:
        """Stop accepting jobs and let the shell wait for the active job's exit."""
        self._closing = True
        self.stop()
        self._update_controls()

    def refresh_catalog(self) -> None:
        """Refresh the registered models and available cache groups."""
        if self._closing:
            return
        try:
            models = list_models(self._registry)
            groups = self.library.training_datasets()
            train_groups = training_tag_groups(self.library, self.project_root)
            markers = {
                tag.id
                for tag in self.library.list_tags(kind="character", namespace="")
                if tag.name.casefold() == OUT_OF_TAG.casefold()
            }
        except (OSError, sqlite3.Error, ValueError) as error:
            self._set_status(f"无法读取模型与数据分组。{error}")
            return
        try:
            self._unified = get_unified_model(self._registry)
        except (OSError, ValueError) as error:
            self._unified = None
            self._set_status(f"无法读取统一模型。{error}")
        self._models = {model.id: model for model in models}
        for widget, require_history in ((self.predict_model, False), (self.train_model, True)):
            selected = widget.currentData()
            with QSignalBlocker(widget):
                widget.clear()
                if require_history:
                    if self._unified is not None:
                        widget.addItem("自动（当前统一模型）", UNIFIED_MODEL)
                    widget.addItem("从零开始（不使用底模）", "scratch")
                elif self._unified is not None:
                    widget.addItem("统一模型（当前版本）", UNIFIED_MODEL)
                for model in models:
                    if require_history and model.snapshot is None:
                        continue
                    title = f"{model.name} · {model.trained_tags} 标签"
                    widget.addItem(title, model.id)
                    tooltip = f"{title}\n{model.input_size} px · {model.ready_tags} 个标签已校准"
                    widget.setItemData(widget.count() - 1, tooltip, Qt.ItemDataRole.ToolTipRole)
                if widget.count() == 0:
                    widget.addItem("暂无注册模型", None)
                widget.setCurrentIndex(max(widget.findData(selected), 0))
        selected_group = self.cache_group.currentData()
        with QSignalBlocker(self.cache_group):
            self.cache_group.clear()
            self.cache_group.addItem("选择一个分组" if groups else "暂无已归档分组", None)
            for group in groups:
                self.cache_group.addItem(group, group)
            self.cache_group.setCurrentIndex(max(self.cache_group.findData(selected_group), 0))
        self._review_groups = {group: set(ids) - markers for group, ids in train_groups.items()}
        self.train_groups.set_groups(train_groups)
        train_focus = (
            self.train_groups.select_all,
            *self.train_groups.buttons.values(),
            self.train_mode,
        )
        for previous, following in pairwise(train_focus):
            QWidget.setTabOrder(previous, following)
        self._update_controls()

    def _set_status(self, message: str) -> None:
        self.status.setText(message)

    def _review_args(self) -> list[str]:
        """Use the chosen groups' active character IDs for both pilot commands."""
        ids = sorted({tag for g in self.train_groups.selected() for tag in self._review_groups[g]})
        return [arg for tag_id in ids for arg in ("--tag-id", str(tag_id))]

    def _start_review_job(self, *, train: bool) -> None:
        args = self._review_args()
        if not args:
            self._set_status("请先选择包含人物的分组。")
            return
        if train:
            run = self._trial_root / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
            args.extend(("--run-dir", str(run), *self._train_options("--input-size")))
            if self._encoder_model:
                args.extend(("--model-name", self._encoder_model))
            if self._is_custom_cache_root():
                args.extend(("--cache-root", str(self._cache_root)))
            if self._allow_download:
                args.append("--allow-download")
        self._launch("trial-train" if train else "review-status", args)

    def _check_reviews(self) -> None:
        self._start_review_job(train=False)

    def _train_options(self, size_option: str) -> list[str]:
        return [
            size_option,
            str(self.train_resolution.currentData()),
            "--epochs",
            str(self.epochs.currentData()),
            "--batch-size",
            str(self.train_batch.currentData()),
            "--learning-rate",
            str(self.learning_rate.currentData()),
            "--device",
            str(self.train_device.currentData()),
        ]

    def start_training(self) -> None:
        """Start the selected training mode with the visible catalog and options."""
        groups = self.train_groups.selected()
        if not groups:
            return
        if self.train_mode.currentData() == "reviewed":
            self._start_review_job(train=True)
            return
        args = self._train_options("--resolution")
        strength = self.train_strength.currentData()
        if strength == "reuse_lora":
            args.append("--reuse-lora")
        elif isinstance(strength, int):
            args.extend(("--lora-blocks", str(strength)))
        replay_ratio = float(self.ready_replay_ratio.currentData())
        if replay_ratio < 1.0:
            args.extend(
                (
                    "--ready-replay-ratio",
                    str(replay_ratio),
                    "--ready-replay-min",
                    str(self.ready_replay_min.currentData()),
                    "--ready-replay-max",
                    str(self.ready_replay_max.currentData()),
                )
            )
        early_stop = int(self.early_stopping.currentData())
        if early_stop > 0:
            args.extend(("--early-stopping", str(early_stop)))
        if self.deferred_calibration.currentData() is False:
            args.append("--no-deferred-calibration")
        if self.realtime_register.currentData() is False:
            args.append("--no-realtime-register")
        keep_count = int(self.keep_models.currentData())
        if keep_count > 0:
            args.extend(("--keep-models", str(keep_count)))
        for group in groups:
            args.extend(("--group", group))
        mode = self.train_mode.currentData()
        selected_base = self.train_model.currentData()
        if mode == "continue":
            if selected_base in (None, "scratch"):
                return
            args.extend(("--from-model", selected_base))
        elif mode == "standalone":
            args.append("--standalone")
            if selected_base not in (None, "scratch"):
                args.extend(("--from-model", selected_base))
        elif selected_base == "scratch":
            if self._unified is not None:
                args.extend(("--from-model", "scratch"))
        elif selected_base not in (None, UNIFIED_MODEL):
            args.extend(("--from-model", selected_base))
        if self._encoder_model:
            args.extend(("--model-name", self._encoder_model))
        if not self._allow_download:
            args.append("--offline")
        if self._is_custom_cache_root():
            args.extend(("--cache-root", str(self._cache_root)))
        if self._is_custom_models_root():
            args.extend(("--models-root", str(self._models_root)))
        self._launch("train", args)

    def _default_input_dir(self) -> Path:
        return self._input_root

    def _custom_predict_input_dir(self) -> str:
        raw = self.predict_input_dir.text().strip()
        if not raw:
            return ""
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = self.project_root / candidate
        if _norm_dir_key(candidate) == _norm_dir_key(self._default_input_dir()):
            return ""
        return raw

    def _browse_predict_input(self) -> None:
        start = self.predict_input_dir.text().strip() or str(self._default_input_dir())
        chosen = QFileDialog.getExistingDirectory(self, "选择推理输入目录", start)
        if not chosen:
            return
        if _norm_dir_key(Path(chosen)) == _norm_dir_key(self._default_input_dir()):
            self.predict_input_dir.clear()
            self._set_status("已恢复为默认推理输入目录（input）。")
            return
        self.predict_input_dir.setText(chosen)

    def start_prediction(self) -> None:
        """Run the selected registered model over the configured input directory."""
        model = self.predict_model.currentData()
        if model is None:
            return
        args = [
            "--model",
            model,
            "--device",
            self.predict_device.currentData(),
            "--batch-size",
            str(self.predict_batch.currentData()),
            "--fallback-candidates",
            str(self.fallback.currentData()),
        ]
        if custom_input := self._custom_predict_input_dir():
            args.extend(("--input-dir", custom_input))
        elif self._is_custom_input_root():
            args.extend(("--input-dir", str(self._input_root)))
        if not self._allow_download:
            args.append("--offline")
        if self._is_custom_cache_root():
            args.extend(("--cache-root", str(self._cache_root)))
        if self._is_custom_models_root():
            args.extend(("--models-root", str(self._models_root)))
        self._launch("predict", args)

    def shuffle_pool_dirs(self) -> list[str]:
        """Return all configured shuffle pool directories in list order."""
        return [
            text
            for row in range(self.shuffle_pool_list.count())
            if (item := self.shuffle_pool_list.item(row)) is not None
            and (text := item.text().strip())
        ]

    def _populate_shuffle_pool_list(self, paths: Iterable[str | Path]) -> None:
        self.shuffle_pool_list.clear()
        seen: set[str] = set()
        for raw in paths:
            cleaned = str(raw).strip()
            if not cleaned:
                continue
            key = _norm_dir_key(Path(cleaned))
            if key in seen:
                continue
            seen.add(key)
            self.shuffle_pool_list.addItem(cleaned)

    def set_shuffle_pool_dirs(self, paths: Iterable[str | Path]) -> None:
        """Replace the shuffle pool list with deduplicated directory entries."""
        self._populate_shuffle_pool_list(paths)
        self._update_controls()

    def add_shuffle_pool_dir(self, path: str | Path) -> bool:
        """Append a shuffle pool directory if not already present or overlapping input/."""
        cleaned = str(path).strip()
        if not cleaned:
            return False
        candidate = Path(cleaned)
        default_input = self._default_input_dir()
        if resolved_within(default_input, candidate) or resolved_within(candidate, default_input):
            self._set_status("项目 input 目录已默认参与洗牌，不能作为洗牌池目录重复添加或互相包含。")
            return False
        candidate_key = _norm_dir_key(candidate)
        for row in range(self.shuffle_pool_list.count()):
            item = self.shuffle_pool_list.item(row)
            if item is not None and _norm_dir_key(Path(item.text().strip())) == candidate_key:
                self.shuffle_pool_list.setCurrentRow(row)
                self._set_status("该洗牌池目录已在列表中。")
                return False
        self.shuffle_pool_list.addItem(cleaned)
        self._update_controls()
        return True

    def remove_selected_shuffle_pool_dirs(self) -> None:
        """Remove selected directories from the shuffle pool list."""
        selected_rows = sorted(
            {index.row() for index in self.shuffle_pool_list.selectedIndexes()}, reverse=True
        )
        for row in selected_rows:
            self.shuffle_pool_list.takeItem(row)
        self._update_controls()

    def _browse_add_shuffle_pool(self) -> None:
        current = self.shuffle_pool_dirs()
        if current:
            last = Path(current[-1])
            start = str(last.parent if last.parent.is_dir() else last)
        else:
            start = str(self.project_root if self.project_root.is_dir() else Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "添加洗牌池目录", start)
        if chosen:
            self.add_shuffle_pool_dir(chosen)

    def start_shuffle(self) -> None:
        """Shuffle top-level jpg/png images between input/ and all configured pool directories."""
        pool_dirs = self.shuffle_pool_dirs()
        if not pool_dirs:
            self._set_status("请先添加至少一个洗牌池目录。")
            return
        args: list[str] = []
        for pool_dir in pool_dirs:
            args.extend(("--pool-dir", pool_dir))
        args.extend(("--count", str(self.shuffle_count.value())))
        if self._is_custom_input_root():
            args.extend(("--input-dir", str(self._input_root)))
        self._launch("shuffle-input", args)

    def start_cache(self) -> None:
        """Convert the selected dataset group at the requested resolution."""
        group = self.cache_group.currentData()
        if group is not None:
            args = ["--dataset", group, "--resolution", str(self.cache_resolution.currentData())]
            if self._is_custom_cache_root():
                args.extend(("--cache-root", str(self._cache_root)))
            self._launch("cache", args)

    def _launch(self, command: str, args: list[str]) -> None:
        if self._running or self._closing:
            return
        script = self._script_path
        if command in {"review-status", "trial-train"}:
            script = script.with_name("multilabel.py")
        try:
            if not script.is_file():
                raise FileNotFoundError(script)
            log_dir = self.library.root / "logs" / "model-jobs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"{command}-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}.log"
            self._log_file = log_path.open("x", encoding="utf-8")
        except OSError as error:
            self._set_status(f"无法启动任务。{error}")
            return
        self._log_path = log_path
        self._job = command
        self._running, self._cancel_requested, self._log_failed = True, False, False
        self._stdout = ""
        self._stderr_pending = ""
        self._pending_cr = False
        self._stdout_decoder.reset()
        self._stderr_decoder.reset()
        self.log.clear()
        self.output_tabs.setCurrentWidget(self.log)
        self._append_log(f"{self._job_name()}\n日志 {log_path}\n")
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONIOENCODING", "utf-8")
        environment.insert("PYTHONUNBUFFERED", "1")
        self.process.setProcessEnvironment(environment)
        self.process.setWorkingDirectory(str(self.project_root))
        self.process.setProgram(sys.executable)
        self.process.setArguments(
            ["-u", str(script), "--library", str(self.library.root), command, *args]
        )
        self._set_status(f"正在启动{self._job_name()}…")
        self.activity_changed.emit(f"{self._job_name()}处理中")
        self._update_controls()
        self.state_changed.emit()
        self.process.start()

    def _job_name(self) -> str:
        return {
            "train": "训练",
            "predict": "推理",
            "shuffle-input": "洗牌补图",
            "cache": "缓存转换",
            "review-status": "训练样本检查",
            "trial-train": "已打标图片试训",
        }.get(self._job, "任务")

    def _started(self) -> None:
        if self._cancel_requested:
            self.process.terminate()
        else:
            self._set_status(f"{self._job_name()}正在运行…")

    def _read_stdout(self) -> None:
        text = self._stdout_decoder.decode(bytes(self.process.readAllStandardOutput()))
        self._stdout = (self._stdout + text)[-REPORT_BYTE_LIMIT:]
        if self._job != "review-status":
            self._append_log(text)

    def _read_stderr(self) -> None:
        chunk = self._stderr_decoder.decode(bytes(self.process.readAllStandardError()))
        text = self._stderr_pending + chunk
        if "\r" in text:
            self._stderr_pending = ""
            self._append_log(text)
            return
        end = text.rfind("\n") + 1
        self._stderr_pending = text[end:]
        if end:
            self._append_log(text[:end])

    def _append_log(self, text: str) -> None:
        if not text:
            return
        scroll = self.log.verticalScrollBar()
        position = scroll.value()
        selection = self.log.textCursor()
        follow = not selection.hasSelection() and scroll.maximum() - position <= 1
        anchor = None
        if selection.hasSelection():
            # Keep both ends of a highlight fixed when text is appended at the selection boundary.
            selection.setKeepPositionOnInsert(True)
            anchor = QTextCursor(self.log.document())
            anchor.setPosition(selection.anchor())
            anchor.setKeepPositionOnInsert(True)
        normalized = text.replace("\r\n", "\n")
        if self._pending_cr and normalized.startswith("\n"):
            self._pending_cr = False
        next_pending_cr = normalized.endswith("\r")
        if next_pending_cr:
            normalized = normalized[:-1]
        cursor = QTextCursor(self.log.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if normalized:
            parts = normalized.split("\r")
            first = parts[0]
            if first:
                if self._pending_cr:
                    cursor.movePosition(
                        QTextCursor.MoveOperation.StartOfBlock, QTextCursor.MoveMode.KeepAnchor
                    )
                    cursor.removeSelectedText()
                    self._pending_cr = False
                cursor.insertText(first)
            for part in parts[1:]:
                cursor.movePosition(QTextCursor.MoveOperation.End)
                cursor.movePosition(
                    QTextCursor.MoveOperation.StartOfBlock, QTextCursor.MoveMode.KeepAnchor
                )
                cursor.removeSelectedText()
                self._pending_cr = False
                if part and not (next_pending_cr and not part.strip()):
                    cursor.insertText(part)
        if next_pending_cr:
            self._pending_cr = True
        if follow:
            self.log.setTextCursor(cursor)
            self.log.ensureCursorVisible()
        elif anchor is not None:
            end = selection.position()
            selection.setPosition(anchor.position())
            selection.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
            self.log.setTextCursor(selection)
            scroll.setValue(position)
        if self._log_file is not None:
            try:
                self._log_file.write(text)
                self._log_file.flush()
            except OSError as error:
                LOGGER.warning("写入模型任务日志失败：%s", error)
                self._log_failed = True
                self._close_log()

    def _close_log(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError as error:
                LOGGER.warning("关闭模型任务日志失败：%s", error)
                self._log_failed = True
            self._log_file = None

    def _process_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._append_log(f"\n无法启动进程。{self.process.errorString()}\n")
            self._finish_state(f"{self._job_name()}启动失败。{self.process.errorString()}")
        elif error != QProcess.ProcessError.Crashed or not self._cancel_requested:
            self._append_log(f"\n进程错误。{self.process.errorString()}\n")

    def _finished(self, exit_code: int, exit_status: QProcess.ExitStatus) -> None:
        self._stop_timer.stop()
        self._read_stdout()
        self._read_stderr()
        tail = self._stdout_decoder.decode(b"", final=True)
        self._stdout += tail
        self._append_log(tail)
        self._append_log(self._stderr_pending + self._stderr_decoder.decode(b"", final=True))
        self._stderr_pending = ""
        normal = exit_status == QProcess.ExitStatus.NormalExit
        if self._job == "train":
            self.refresh_catalog()
        if self._cancel_requested:
            message = f"{self._job_name()}已停止。已保存的结果可继续查看。"
        elif normal and exit_code == 0:
            message = self._success_message()
        else:
            message = f"{self._job_name()}未完成（退出码 {exit_code}），请查看任务输出。"
        if self._job == "predict":
            self.catalog_changed.emit()
        self._append_log(f"\n{message}\n")
        self._finish_state(message)

    def _success_message(self) -> str:
        report = self._report() or {}
        if self._job == "review-status":
            tags = report.get("tags")
            if not isinstance(tags, list) or not tags:
                return "未收到有效的逐人物训练样本报告。"
            ready = 0
            rows = []
            try:
                for tag in tags:
                    train, val = tag["train"], tag["val"]
                    ready += int(tag["can_trial_train"])
                    rows.append(
                        f"{tag['name']}（{tag['namespace']}）  "
                        f"训练 正 {train['positive_groups']} / 负 {train['negative_groups']}  ·  "
                        f"验证 正 {val['positive_groups']} / 负 {val['negative_groups']}"
                    )
            except (KeyError, TypeError, ValueError):
                return "逐人物训练样本报告无法解析，请检查任务脚本版本。"
            self._append_log("\n".join(rows) + "\n")
            return (
                f"{ready}/{len(tags)} 个人物达到试训的最低样本条件。"
                "正、负例均按独立作品组计。某栏为零时，查看该人物在对应划分中的样本。"
            )
        if self._job == "trial-train":
            self._load_training_summary(report)
            if not report.get("run_dir"):
                return "未收到试训结果路径，请查看任务日志。"
            return f"独立试训完成。结果保存在 {report['run_dir']}。"
        if self._job == "train":
            self._load_training_summary(report)
            model_id = report.get("model")
            if isinstance(model_id, str):
                model_choice = report.get("model_alias", model_id)
                index = self.predict_model.findData(model_choice)
                if index >= 0 and (model := self._models.get(model_id)) is not None:
                    self.predict_model.setCurrentIndex(index)
                    if model_choice == UNIFIED_MODEL:
                        self.train_mode.setCurrentIndex(self.train_mode.findData("unified"))
                        updated = report.get("updated_tags", 0)
                        deferred = report.get("deferred_tags", 0)
                        return (
                            f"统一模型已就绪。本轮更新 {updated} 个标签，暂缓 {deferred} 个，"
                            f"共 {model.ready_tags} 个可自动打标。"
                        )
                    return (
                        f"独立模型已登记。有效训练标签 {model.trained_tags} 个，"
                        f"其中 {model.ready_tags} 个可自动打标。"
                    )
                return "训练完成，已登记模型。当前下拉列表无法读取该模型，请查看日志。"
            return "训练进程已退出，请查看日志中的注册结果。"
        if self._job == "cache":
            return (
                f"缓存转换完成。新生成 {report.get('generated', 0)}，"
                f"复用 {report.get('reused', 0)}，失败 {report.get('errors', 0)}。"
            )
        if self._job == "shuffle-input":
            pool_dirs_count = report.get("pool_dirs")
            pool_label = (
                f"待打标池（{pool_dirs_count} 个目录）共"
                if isinstance(pool_dirs_count, int) and pool_dirs_count > 1
                else "待打标池"
            )
            return (
                f"洗牌完成。共 {report.get('total', 0)} 张，当前 Input {report.get('input', 0)} 张、"
                f"{pool_label} {report.get('pool', 0)} 张"
                f"（去重 {report.get('deduped', 0)}，重命名 {report.get('renamed', 0)}）。"
            )
        return (
            f"推理完成。写入 Output {report.get('output', 0)} 张"
            f"（其中待补标签 {report.get('no_tags', 0)} 张），"
            f"跳过图库中已归档或排除的重复图 {report.get('archived', 0)} 张，"
            f"读取失败 {report.get('errors', 0)} 张。"
        )

    def _report(self) -> dict[str, object] | None:
        # The CLI emits a JSON line, but dependencies can also write progress or terminal resets.
        output = _ANSI_CONTROL.sub("", self._stdout).strip()
        for candidate in (output, *reversed(output.splitlines())):
            if candidate.lstrip().startswith("{"):
                try:
                    value = json.loads(candidate)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict):
                    return value
        return None

    def _finish_state(self, message: str) -> None:
        self._stop_timer.stop()
        self._running = False
        self._close_log()
        if self._log_failed:
            message += " 任务日志写入失败，当前窗口仍保留最近输出。"
        self._set_status(message)
        self.activity_changed.emit("")
        self._update_controls()
        self.state_changed.emit()

    def _update_controls(self) -> None:
        available = not self._running and not self._closing
        mode = self.train_mode.currentData()
        adopting = mode == "continue" and self._unified is None
        selected_base = self.train_model.currentData()
        base = None
        if mode != "reviewed":
            if selected_base == UNIFIED_MODEL:
                base = self._unified
            elif selected_base not in (None, "scratch"):
                base = self._models.get(selected_base)
        groups = self.train_groups.selected()
        self.train_model_row.setVisible(mode != "reviewed")
        self.train_resolution_field.setVisible(base is None and mode != "continue")
        replay_ratio = float(self.ready_replay_ratio.currentData())
        show_bounds = 0.0 < replay_ratio < 1.0
        self.ready_replay_min_field.setVisible(show_bounds)
        self.ready_replay_max_field.setVisible(show_bounds)
        strength = self.train_strength.currentData()
        self.deferred_cal_field.setVisible(strength not in (0, "reuse_lora"))
        self.realtime_reg_field.setVisible(mode not in ("standalone", "reviewed"))
        if not groups:
            self.train_hint.setText("至少选择一个训练分组。")
        elif mode == "reviewed":
            self.train_hint.setText("使用所选分组的已打标图片，从头试训，结果保存到独立目录。")
        elif base is not None:
            self.train_hint.setText(
                f"已选 {len(groups)} 个分组 · 沿用 {base.input_size} px · 保留其他已训练标签"
            )
        elif mode == "continue":
            self.train_hint.setText(
                "统一模型已建立，请选择「更新统一模型」。"
                if self._unified is not None
                else "选择一个已注册模型作为统一模型的起点。"
            )
        else:
            self.train_hint.setText(f"已选 {len(groups)} 个分组 · 从零开始使用已打标图片")
        model_choice = self.predict_model.currentData()
        model = self._unified if model_choice == UNIFIED_MODEL else self._models.get(model_choice)
        custom_input = self._custom_predict_input_dir()
        self.predict_button.setText("推理所选目录" if custom_input else "推理 Input")
        if model:
            hint_text = f"可自动打标 {model.ready_tags} 个标签（有效训练 {model.trained_tags} 个）"
            if custom_input:
                hint_text += " · 当前使用临时输入目录（归档时不会自动删除该目录原文件）"
            self.predict_hint.setText(hint_text)
        else:
            self.predict_hint.setText("暂无注册模型。完成训练或登记模型后即可推理。")
        cache_desc = str(self._cache_root) if self._is_custom_cache_root() else "cache/multilabel/"
        self.cache_hint.setText(
            f"所选分组写入 {cache_desc}，同分辨率的已有缓存会复用。"
            if self.cache_group.count() > 1
            else "归档标注图片后，可为该分组生成缓存。"
        )
        for control in (self.train_model, self.predict_model, self.cache_group):
            control.setToolTip(
                control.currentData(Qt.ItemDataRole.ToolTipRole) or control.currentText()
            )
        self.tabs.setEnabled(available)
        self.train_button.setEnabled(
            available and bool(groups) and (not adopting or base is not None)
        )
        has_characters = any(self._review_groups.get(group) for group in groups)
        self.review_button.setEnabled(available and has_characters)
        if mode == "reviewed":
            self.train_button.setEnabled(available and has_characters)
        self.predict_button.setEnabled(available and self.predict_model.currentData() is not None)
        self.predict_input_reset_button.setEnabled(
            available and bool(self.predict_input_dir.text().strip())
        )
        pool_count = self.shuffle_pool_list.count()
        input_desc = str(self._input_root) if self._is_custom_input_root() else "项目 input 目录"
        self.shuffle_hint.setText(
            f"洗牌始终包含{input_desc}；当前已添加 {pool_count} 个池目录（仅扫描顶层 jpg/png，不含子目录）。"
            if pool_count
            else f"洗牌始终包含{input_desc}；请至少添加一个洗牌池目录。"
        )
        self.shuffle_remove_button.setEnabled(
            available and bool(self.shuffle_pool_list.selectedItems())
        )
        self.shuffle_button.setEnabled(available and pool_count > 0)
        self.cache_button.setEnabled(available and self.cache_group.currentData() is not None)
        self.stop_button.setEnabled(self._running and not self._cancel_requested)
        self.open_log_button.setEnabled(self._log_path is not None)
        self.open_summary_button.setEnabled(
            self._summary_path is not None and self._summary_path.is_file()
        )

    def stop(self) -> None:
        """Request process termination and show stopped only after its exit is observed."""
        if not self._running or self._cancel_requested:
            return
        self._cancel_requested = True
        self._set_status(f"正在停止{self._job_name()}…")
        self._append_log("\n用户请求停止任务。\n")
        self._update_controls()
        self.process.terminate()
        self._stop_timer.start()

    def _force_stop(self) -> None:
        if self._running and self.process.state() != QProcess.ProcessState.NotRunning:
            self._append_log("进程尚未退出，正在结束进程。\n")
            self.process.kill()

    def _load_training_summary(self, report: dict[str, object]) -> None:
        raw_path = report.get("summary_path")
        candidate: Path | None = Path(raw_path) if isinstance(raw_path, str) and raw_path else None
        if candidate is None:
            run_dir = report.get("run_dir")
            if isinstance(run_dir, str) and run_dir:
                candidate = Path(run_dir) / "summary.md"
        if candidate is None or not candidate.is_file():
            return
        try:
            markdown_text = candidate.read_text(encoding="utf-8")
        except OSError:
            return
        self._summary_path = candidate
        self.summary_view.setMarkdown(markdown_text)
        self.output_tabs.setCurrentWidget(self.summary_view)

    def _open_summary(self) -> None:
        if self._summary_path is not None and not QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(self._summary_path))
        ):
            self._set_status(f"无法打开训练总结，可手动访问 {self._summary_path}")

    def _open_log(self) -> None:
        if self._log_path is not None and not QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(self._log_path))
        ):
            self._set_status(f"无法打开任务日志，可手动访问 {self._log_path}")
