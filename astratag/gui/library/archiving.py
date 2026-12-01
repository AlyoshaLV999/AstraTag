"""Output archiving, Recycle Bin soft-deletion, file import, and original dataset sync."""

from __future__ import annotations

from pathlib import Path
from threading import Event

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QFileDialog, QMessageBox

from ...library import (
    OutOfTagCompactResult,
    TrashAssetsResult,
    compact_out_of_tag_library,
    recycle_bin_available,
)
from ...library.models import OUT_OF_TAG, PENDING_REVIEW_GROUP
from ...library.original_import import sync_original_dataset
from ...library.output_archive import OutputArchiveResult, archive_output_to_dataset
from .constants import LOGGER
from .importer import ImportSummary, image_filter, import_images


class _ArchivingMixin:
    """Background archiving, reversible soft-deletion, import jobs, and original sync."""

    def _archive_output(
        self, shas: tuple[str, ...] | None = None, *, preferred: str | None = None
    ) -> None:
        if self._loading or self._mutating or self._closing:
            return
        if self._import_cancel is not None:
            self._set_status("请等当前导入结束后再归档。")
            return
        if self._drafts and (shas is None or self._drafts.keys() & set(shas)):
            self._set_status("请先保存或舍弃标注草稿，再归档 Output。")
            return
        self._archiving = True
        self._update_gallery_controls()
        self._set_status("正在归档 Output 原图…")
        self.activity_changed.emit("正在归档 Output")
        self._archive_task.submit(
            lambda: archive_output_to_dataset(
                self.library,
                input_root=self._input_root,
                dataset_root=self._archive_root,
                out_of_tag_root=self._out_of_tag_root,
                shas=shas,
            ),
            lambda result: self._archive_finished(result, preferred=preferred),
            self._archive_failed,
        )

    def _archive_visible_output(self) -> None:
        if self.tags_panel.output_view is not None:
            shas = self._selected_shas() or tuple(self._assets)
            if shas:
                self._archive_output(shas)

    def _archive_finished(self, result: OutputArchiveResult, *, preferred: str | None) -> None:
        self._archiving = False
        self.activity_changed.emit("")
        for error in result.errors:
            LOGGER.warning("Output 归档：%s", error)
        if self._closing:
            return
        self.refresh_catalog(preferred=preferred)
        message = (
            f"已归档 {result.archived} 张，清理源目录同文件 {result.removed_inputs} 份，"
            f"Output 还剩 {result.remaining} 张。"
        )
        if result.errors:
            message += f"有 {len(result.errors)} 项未完成，可重试。{result.errors[0]}"
        self._set_status(message)

    def _archive_failed(self, message: str) -> None:
        self._archiving = False
        self.activity_changed.emit("")
        self.refresh_catalog()
        self._report("归档 Output", message)

    def _delete_selected_assets(self) -> None:
        selected = self._selected_shas()
        if not selected or self._closing or self._loading or self._mutating:
            return
        if self._import_cancel is not None:
            self._set_status("请等当前导入结束后再删除图片。")
            return

        has_trash = recycle_bin_available()
        dialog = QMessageBox(self)
        dialog.setWindowTitle("删除图片")
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        count = len(selected)
        if has_trash:
            dialog.setText(f"将所选的 {count} 张图片移入系统回收站？")
            dialog.setInformativeText(
                "图片将从图库、标签计数与训练集中排除，并保留原标注与记录（不支持直接通过「撤销」回退）。\n"
                "如需恢复误删图片，请在系统回收站右键「还原」文件后，点击图库「刷新」或「同步原图」即可自动复原。"
            )
            action_label = f"移入回收站（{count}）"
            permanent_checkbox = QCheckBox("跳过回收站并永久删除（不可恢复）")
            permanent_checkbox.setChecked(False)
            dialog.setCheckBox(permanent_checkbox)
            confirm_button = dialog.addButton(action_label, QMessageBox.ButtonRole.DestructiveRole)
            permanent_checkbox.toggled.connect(
                lambda checked: confirm_button.setText(
                    f"永久删除（{count}）" if checked else action_label
                )
            )
        else:
            permanent_checkbox = None
            dialog.setText(f"永久删除所选的 {count} 张图片？（系统回收站不可用）")
            dialog.setInformativeText(
                "当前环境未启用系统回收站（send2trash 不可用），继续将直接从磁盘永久删除所选图片且无法从回收站还原。"
            )
            confirm_button = dialog.addButton(
                f"永久删除（{count}）", QMessageBox.ButtonRole.DestructiveRole
            )

        cancel_button = dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(cancel_button)
        dialog.setEscapeButton(cancel_button)
        dialog.exec()
        confirmed = dialog.clickedButton() is confirm_button
        use_trash = has_trash and not (
            permanent_checkbox is not None and permanent_checkbox.isChecked()
        )
        dialog.deleteLater()
        if not confirmed:
            return

        if self._current_sha in set(selected):
            self.preview.show_path(None)
        self._deleting_assets = True
        self._update_gallery_controls()
        self._set_status(f"正在将 {count} 张图片{'移入回收站' if use_trash else '永久删除'}…")
        self.activity_changed.emit("正在删除图片")
        self._trash_assets_task.submit(
            lambda: self.library.trash_assets(selected, use_trash=use_trash),
            self._assets_trashed,
            self._assets_trash_failed,
        )

    def _assets_trashed(self, result: TrashAssetsResult) -> None:
        self._deleting_assets = False
        self.activity_changed.emit("")
        if self._closing:
            return
        succeeded = set(result.succeeded)
        for sha in succeeded:
            self._drafts.pop(sha, None)
        self._selection_order = [sha for sha in self._selection_order if sha not in succeeded]
        if self._current_sha in succeeded:
            self._current_sha = None
            self._editor_draft = None
        self.refresh_catalog()
        parts: list[str] = []
        if result.deleted:
            parts.append(f"已删除 {len(result.deleted)} 张（{result.trashed_files} 个文件）")
        if result.already_missing:
            parts.append(f"清理缺失记录 {len(result.already_missing)} 张")
        if result.failed:
            parts.append(f"失败 {len(result.failed)} 张")
        self._set_status("删除完成：" + "，".join(parts) + "。" if parts else "未删除任何图片。")
        if result.failed:
            dialog = QMessageBox(self)
            dialog.setWindowTitle("部分图片未能删除")
            dialog.setIcon(QMessageBox.Icon.Warning)
            dialog.setTextFormat(Qt.TextFormat.PlainText)
            dialog.setText(f"{len(result.failed)} 张图片未能删除，库状态已保持不变。")
            dialog.setDetailedText(
                "\n".join(f"{sha[:12]}: {reason}" for sha, reason in result.failed.items())
            )
            dialog.exec()
            dialog.deleteLater()

    def _assets_trash_failed(self, error: str) -> None:
        self._deleting_assets = False
        self.activity_changed.emit("")
        self._update_gallery_controls()
        self._report("删除图片", error)

    def _import_start_directory(self) -> str:
        return str(self._archive_root if self._archive_root.is_dir() else Path.home())

    def _choose_files(self) -> None:
        selected, _ = QFileDialog.getOpenFileNames(
            self, "导入图片", self._import_start_directory(), image_filter()
        )
        if selected:
            self.start_import(tuple(Path(name) for name in selected))

    def _choose_directory(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self, "导入目录及子目录", self._import_start_directory()
        )
        if selected:
            self.start_import(directory=Path(selected))

    def _is_out_of_tag_import_target(self) -> bool:
        if self.tags_panel.output_view is not None or self.tags_panel.filter_group == PENDING_REVIEW_GROUP:
            return False
        out_id = next(
            (
                tag.id
                for tag in self._tags.values()
                if tag.kind == "character"
                and tag.namespace == ""
                and tag.name.casefold() == OUT_OF_TAG.casefold()
            ),
            None,
        )
        filter_ids = self.tags_panel.filter_ids
        if filter_ids:
            if out_id is None or out_id not in filter_ids:
                return False
            return not any(
                (tag := self._tags.get(tag_id)) is not None
                and tag.kind == "character"
                and tag_id != out_id
                for tag_id in filter_ids
            )
        return self.tags_panel.filter_group == OUT_OF_TAG

    def start_import(self, files: tuple[Path, ...] = (), *, directory: Path | None = None) -> None:
        """Run an import off the GUI thread and report per-path failures."""
        if (
            self._import_cancel is not None
            or self._closing
            or self._mutating
            or (not files and directory is None)
        ):
            return
        cancelled = Event()
        out_of_tag_target = self._is_out_of_tag_import_target()
        tag_ids = (
            ()
            if out_of_tag_target
            or self.tags_panel.output_view is not None
            or self.tags_panel.filter_group == PENDING_REVIEW_GROUP
            else self.tags_panel.filter_ids
        )
        self._import_cancel = cancelled
        self._update_gallery_controls()
        self._import_errors = ()
        self.import_details.hide()
        self.import_files_button.setEnabled(False)
        self.import_folder_button.setEnabled(False)
        self.cancel_import_button.setEnabled(True)
        self.cancel_import_button.show()
        self._set_status(
            "正在将外部图片移入并压缩至 OUTOFTAG…" if out_of_tag_target else "正在导入图片…"
        )
        self.activity_changed.emit("正在移入 OUTOFTAG" if out_of_tag_target else "正在导入图片")
        self._import_task.submit(
            lambda: import_images(
                self.library,
                files,
                directory,
                cancelled,
                self._import_progress.emit,
                tag_ids=tag_ids,
                out_of_tag_root=self._out_of_tag_root if out_of_tag_target else None,
            ),
            self._import_finished,
            self._import_failed,
        )

    def cancel_import(self) -> None:
        """Request cancellation at the next file boundary."""
        if self._import_cancel is not None:
            self._import_cancel.set()
            self.cancel_import_button.setEnabled(False)
            self._set_status("正在停止导入，已完成的记录会保留…")

    def _progress(self, count: int) -> None:
        if self._import_cancel is not None and not self._import_cancel.is_set():
            self._set_status(f"正在导入，已处理 {count} 个文件…")

    def _finish_import_ui(self) -> None:
        self._import_cancel = None
        self._update_gallery_controls()
        self.cancel_import_button.hide()
        self.activity_changed.emit("")

    def _import_finished(self, result: ImportSummary) -> None:
        self._finish_import_ui()
        if self._closing:
            return
        self._import_errors = result.errors
        self.import_details.setVisible(bool(result.errors))
        action = "导入已停止" if result.cancelled else "导入完成"
        if result.out_of_tag_mode:
            saved_mb = result.saved_bytes / (1024 * 1024)
            self._set_status(
                f"{action}（已移入 OUTOFTAG 并转为 WebP）。"
                f"新增 {result.new_assets} 张，去重 {result.existing_assets} 份，"
                f"移走源文件 {result.moved_sources} 个，节省 {saved_mb:.2f} MB，"
                f"失败 {len(result.errors)} 个。"
            )
        else:
            self._set_status(
                f"{action}。新增 {result.new_assets} 张，已存在 {result.existing_assets} 份，"
                f"更新标签 {result.tagged_assets} 张，失败 {len(result.errors)} 个。"
            )
        self.refresh_catalog()

    def _import_failed(self, message: str) -> None:
        self._finish_import_ui()
        self._report("导入", message)
        if not self._closing:
            self.refresh()

    def _compact_out_of_tag(self) -> None:
        if self._loading or self._mutating or self._closing or self._import_cancel is not None:
            return
        self._compacting_out_of_tag = True
        self._update_gallery_controls()
        self._set_status("正在将现有 OUTOFTAG 图片压缩为 WebP 训练缓存并清理冗余副本…")
        self.activity_changed.emit("正在压缩 OUTOFTAG")
        self._compact_out_of_tag_task.submit(
            lambda: compact_out_of_tag_library(
                self.library, out_of_tag_root=self._out_of_tag_root
            ),
            self._compact_out_of_tag_finished,
            self._compact_out_of_tag_failed,
        )

    def _compact_out_of_tag_finished(self, result: OutOfTagCompactResult) -> None:
        self._compacting_out_of_tag = False
        self.activity_changed.emit("")
        for error in result.errors:
            LOGGER.warning("压缩 OUTOFTAG：%s", error)
        if self._closing:
            return
        self.refresh_catalog()
        saved_mb = result.saved_bytes / (1024 * 1024)
        message = (
            f"OUTOFTAG 压缩完成：新转换 {result.converted} 张，已是缓存规格 {result.already_compact} 张，"
            f"清理冗余副本 {result.cleaned_objects} 个，释放 {saved_mb:.2f} MB。"
        )
        if result.skipped:
            message += f"跳过 {result.skipped} 张。{result.errors[0]}"
        self._set_status(message)

    def _compact_out_of_tag_failed(self, error: str) -> None:
        self._compacting_out_of_tag = False
        self.activity_changed.emit("")
        self._update_gallery_controls()
        self._report("压缩 OUTOFTAG", error)

    def _show_import_details(self) -> None:
        dialog = QMessageBox(self)
        dialog.setWindowTitle("导入错误")
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(f"{len(self._import_errors)} 个文件或目录未能导入。")
        dialog.setDetailedText("\n".join(self._import_errors))
        dialog.exec()

    def _sync_originals(self) -> None:
        if (
            self._sync_task.busy
            or self._mutating
            or self._loading
            or self._closing
            or self._import_cancel is not None
        ):
            return
        self._syncing = True
        self._update_gallery_controls()
        self._set_status("正在扫描原图目录并校验文件物理存在…")
        self.activity_changed.emit("正在同步原图目录")
        self._sync_task.submit(
            lambda: sync_original_dataset(self.library),
            self._sync_originals_finished,
            self._sync_originals_failed,
        )

    def _sync_originals_finished(self, summary: dict[str, int]) -> None:
        self._syncing = False
        self.activity_changed.emit("")
        if self._closing:
            return
        self._update_gallery_controls()
        changes = (
            summary["moved"]
            + summary["added"]
            + summary["restored"]
            + summary["removed_paths"]
            + summary["missing_excluded"]
            + summary["demoted_archived"]
        )
        if not changes and not summary.get("errors"):
            self._set_status(
                f"原图目录一致，共校验 {summary['scanned']:,} 张图片，无缺失或失效记录。"
            )
        else:
            parts = [f"共扫描 {summary['scanned']:,} 张"]
            if summary["moved"]:
                parts.append(f"移动/改名 {summary['moved']} 张（标签已保留）")
            if summary["added"]:
                parts.append(f"新增 {summary['added']} 张")
            if summary["restored"]:
                parts.append(f"恢复 {summary['restored']} 张")
            if summary["removed_paths"]:
                parts.append(f"清理失效路径 {summary['removed_paths']} 条")
            if summary["missing_excluded"]:
                parts.append(f"排除物理缺失图 {summary['missing_excluded']} 张")
            if summary["demoted_archived"]:
                parts.append(f"退回未归档 {summary['demoted_archived']} 张")
            if summary.get("errors"):
                parts.append(f"读取失败 {summary['errors']} 项（已保留对应记录）")
            self._set_status("原图同步完成：" + "，".join(parts) + "。")
        self.refresh_catalog()

    def _sync_originals_failed(self, message: str) -> None:
        self._syncing = False
        self.activity_changed.emit("")
        self._update_gallery_controls()
        self._report("同步原图", message)
