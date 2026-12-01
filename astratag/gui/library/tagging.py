"""Tagging actions, tag/group management, bulk edits, undo, and suggestion reviews."""

from __future__ import annotations

import sqlite3

from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import QDialog, QInputDialog, QListWidgetItem, QMessageBox

from ...library import Tag
from ...library.models import OUT_OF_TAG
from ...library.output_archive import active_output_shas
from .constants import LOGGER, SUGGESTION_STATUS
from .editor import BulkEdit, BulkEditDialog, NewTagDialog, tag_text


class _TaggingMixin:
    """Tagging gestures, tag/group CRUD, commit/undo transactions, and model suggestions."""

    def _apply_target(self, *, replace: bool = False) -> None:
        target = self.tags_panel.target_tag
        if target is not None:
            self.apply_bulk(
                self._selected_shas(),
                BulkEdit(present=(target.id,), replace_present=replace),
                target=target,
            )

    def _clear_output_tags(self) -> None:
        selected = self._selected_shas()
        if (
            self.tags_panel.output_view is None
            or not selected
            or self._loading
            or self._mutating
        ):
            return
        if self._drafts.keys() & set(selected):
            self._set_status("请先保存或舍弃所选图片的标注草稿。")
            return
        try:
            batch_id = self.library.apply_batch(
                selected,
                replace_present=True,
                source="manual",
                expected_revisions={sha: self._assets[sha].revision for sha in selected},
            )
            self.library.dismiss_output(selected)
        except (sqlite3.Error, OSError, ValueError, KeyError) as error:
            self._report("清除 Output 标签", error)
            return
        self._load_history_status()
        if batch_id is not None:
            self._sync_dataset_tags()
        self.refresh()
        self._set_status(
            f"已清除 {len(selected)} 张的标签并从 Output 移除，Input 原文件保留。"
        )

    def _apply_rating(self, rating: str) -> None:
        self.apply_bulk(self._selected_shas(), BulkEdit(rating=rating))

    def _remove_selected_tag(self, tag_id: int) -> None:
        if self._selection_order:
            self.apply_bulk((self._selection_order[-1],), BulkEdit(clear=(tag_id,)))

    def _remove_tile_tag(self, sha: str, tag_id: int) -> None:
        if sha in self._assets:
            self.apply_bulk((sha,), BulkEdit(clear=(tag_id,)))

    def _mark_out_of_tag(self) -> None:
        selected = self._selected_shas()
        if not selected or self._loading or self._mutating:
            return
        try:
            tag = self.library.get_or_create_tag("character", "", OUT_OF_TAG)
            if not tag.active:
                tag = self.library.set_tag_active(tag.id, True)
            if tag.id not in self._tags:
                self._load_tags()
        except (sqlite3.Error, OSError, ValueError) as error:
            self._report("登记 OUTOFTAG", error)
            return
        self.apply_bulk(selected, BulkEdit(present=(tag.id,), replace_present=True), target=tag)

    def _create_tag_group(self) -> None:
        if self._closing or self._mutating:
            return
        name, accepted = QInputDialog.getText(self, "新建标签分组", "标签分组名称")
        if not accepted:
            return
        try:
            group = self.library.create_tag_group(name)
            self._load_tag_panels()
        except (sqlite3.Error, OSError, ValueError) as error:
            self._report("创建标签分组", error)
            return
        self.tags_panel.set_tagging(True)
        self.tags_panel.select_target_group(group)
        self._set_status(f"已新建标签分组「{group}」。")

    def _move_tags(self, tag_ids: tuple[int, ...], group: str) -> None:
        if self._mutating or self._import_cancel is not None or self._closing:
            self._set_status("请等当前任务完成后再移动标签。")
            return
        if self._drafts:
            self._set_status("请先保存或舍弃标注草稿，再移动标签。")
            return
        self._editing_tags = True
        self._update_gallery_controls()
        self._set_status(f"正在向「{group}」转移标签…")
        self._move_task.submit(
            lambda: self.library.move_tags_to_group(tag_ids, group),
            lambda moved: self._tags_moved(group, moved),
            self._tag_move_failed,
        )

    def _tags_moved(self, group: str, moved: dict[int, int]) -> None:
        self._editing_tags = False
        if self._closing:
            return
        if not moved:
            self._update_gallery_controls()
            self._set_status(f"所选标签已在「{group}」。")
            return
        with QSignalBlocker(self.tags_panel):
            self._load_tags()
            self.tags_panel.select_output(None)
            self.tags_panel.select_filter_group(group)
            self.tags_panel.select_filter_tags(moved.values())
        self._load_history_status()
        self._filter_changed()
        merged = sum(source != target for source, target in moved.items())
        self._set_status(f"已向「{group}」转移 {len(moved)} 个标签，其中合并 {merged} 个。")

    def _tag_move_failed(self, error: str) -> None:
        self._editing_tags = False
        self._update_gallery_controls()
        self._report("转移标签", error)

    def _rename_selected_tag_group(self) -> None:
        if self._closing or self.detail_dialog.isVisible():
            return
        group = self.tags_panel.active_renamable_group
        if group is None:
            return
        if self._mutating or self._import_cancel is not None:
            self._set_status("请等当前任务完成后再重命名标签分组。")
            return
        if self._drafts:
            self._set_status("请先保存或舍弃标注草稿，再重命名标签分组。")
            return
        value, accepted = QInputDialog.getText(
            self, "重命名标签分组", f"将标签分组「{group}」重命名为：", text=group
        )
        if not accepted:
            return
        new_name = value.strip()
        if not new_name:
            return
        try:
            renamed = self.library.rename_tag_group(group, new_name)
        except (sqlite3.Error, ValueError) as error:
            self._report("重命名标签分组", error)
            return
        if renamed == group:
            return
        self.tags_panel.replace_group_name(group, renamed)
        self._set_status(f"已将标签分组「{group}」重命名为「{renamed}」（模型无需重新训练）。")
        self.refresh_catalog()

    def _rename_tag(self, tag_id: int) -> None:
        tag = self._tags.get(tag_id)
        if self._closing or tag is None or tag.name.casefold() == OUT_OF_TAG.casefold():
            return
        if self._mutating or self._import_cancel is not None:
            self._set_status("请等当前任务完成后再重命名标签。")
            return
        if self._drafts:
            self._set_status("请先保存或舍弃标注草稿，再重命名标签。")
            return
        value, accepted = QInputDialog.getText(
            self, "重命名标签", f"将「{tag_text(tag)}」重命名为：", text=tag.name
        )
        if not accepted:
            return
        new_name = value.strip()
        if not new_name or new_name == tag.name:
            return
        try:
            renamed = self.library.rename_tag(tag_id, new_name, require_unique_name=True)
        except (sqlite3.Error, ValueError) as error:
            self._report("重命名标签", error)
            return
        self._set_status(f"已将标签「{tag.name}」重命名为「{renamed.name}」（模型无需重新训练）。")
        self.refresh_catalog()

    def _delete_tag(self, tag_id: int) -> None:
        tag = self._tags.get(tag_id)
        if self._closing or tag is None or tag.name.casefold() == OUT_OF_TAG.casefold():
            return
        if self._mutating or self._import_cancel is not None:
            self._set_status("请等当前任务完成后再删除标签。")
            return
        if self._drafts:
            self._set_status("请先保存或舍弃标注草稿，再删除标签。")
            return

        dialog = QMessageBox(self)
        dialog.setWindowTitle("删除标签")
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setText(f"删除「{tag_text(tag)}」？")
        dialog.setInformativeText(
            "这会移除所有图片上的此标签，并从现有模型的推理结果中停用它。原图会保留。"
        )
        delete = dialog.addButton("删除标签", QMessageBox.ButtonRole.DestructiveRole)
        cancel = dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(cancel)
        dialog.setEscapeButton(cancel)
        dialog.exec()
        confirmed = dialog.clickedButton() is delete
        dialog.deleteLater()
        if not confirmed:
            return

        self._editing_tags = True
        self._update_gallery_controls()
        self._set_status(f"正在删除标签「{tag.name}」…")
        self._delete_task.submit(
            lambda: self.library.delete_tag(tag_id),
            lambda removed: self._tag_deleted(tag.name, removed),
            self._tag_delete_failed,
        )

    def _tag_deleted(self, name: str, removed: int) -> None:
        self._editing_tags = False
        if self._closing:
            return
        self._set_status(f"已删除标签「{name}」，已从 {removed:,} 张图片移除。")
        self._update_gallery_controls()
        self.refresh_catalog()

    def _tag_delete_failed(self, error: str) -> None:
        self._editing_tags = False
        self._update_gallery_controls()
        self._report("删除标签", error)

    def _create_tag(self) -> None:
        if self._closing or self._mutating:
            return
        group = self.tags_panel.target_group
        if group is None or group == OUT_OF_TAG:
            self._set_status("请先选择目标分组。")
            return
        dialog = NewTagDialog(self, group)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            tag = self.library.get_or_create_tag(
                dialog.kind.currentData(),
                group,
                dialog.name.text().strip(),
                require_unique_name=True,
            )
            self._load_tags()
        except (sqlite3.Error, OSError, ValueError) as error:
            self._report("创建标签", error)
            return
        self.tags_panel.select_target_tag(tag.id)
        self._set_status(f"已新建并选择目标标签「{tag.name}」。")

    def save_current(self, *, archive: bool = False) -> None:
        """Save this asset's changed observations, with optional archival and advance."""
        sha, draft = self._current_sha, self._editor_draft
        if sha is None or draft is None or self._loading or self._mutating:
            return
        retained_predictions = (
            tuple(
                tag for tag in draft.model_tags
                if tag not in draft.changes and draft.label(tag) == "present"
            )
            if self.tags_panel.output_view is not None else ()
        )
        if not archive and not draft.changed and not retained_predictions:
            return
        present, absent, clear = (
            tuple(tag_id for tag_id, value in draft.changes.items() if value == desired)
            for desired in ("present", "absent", None)
        )
        # Saving or archiving in Output confirms the model tags the user kept.
        present += retained_predictions
        rating = draft.rating if draft.rating != draft.original_rating else None
        asset = self._assets.get(sha)
        if asset is None or (archive and asset.state == "excluded"):
            return
        try:
            external_archive = archive and bool(active_output_shas(self.library, (sha,)))
            state = "review" if asset.state == "unlabeled" else None
            if archive and not external_archive:
                state = "archived"
            self.library.apply_batch(
                (sha,),
                present=present,
                absent=absent,
                clear=clear,
                rating=rating,
                state=state,
                source="manual",
                expected_revisions={sha: draft.revision},
            )
        except (sqlite3.Error, OSError, ValueError) as error:
            self._report("保存标注（可舍弃草稿读取最新状态）", error)
            return
        self._drafts.pop(sha, None)
        dismissed = (
            self._dismiss_untagged_output((sha,))
            if not external_archive and (clear or absent)
            else 0
        )
        self._sync_dataset_tags()
        self._load_history_status()
        neighbor = self.grid.item(self.grid.currentRow() + 1) if archive else None
        if external_archive:
            self._archive_output((sha,), preferred=self._item_sha(neighbor))
            return
        self.refresh(preferred=self._item_sha(neighbor) or sha)
        if dismissed:
            self._set_status("已移除全部标签并将图片移出 Output，Input 原文件保留。")
        else:
            self._set_status("图片已归档。" if archive else "标注已保存。")

    def _open_bulk_edit(self) -> None:
        selected = self._selected_shas()
        if not selected or self._loading or self._mutating:
            return
        try:
            dialog = BulkEditDialog(self.library, len(selected), self)
        except (sqlite3.Error, OSError, ValueError) as error:
            self._report("读取标签", error)
            return
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.apply_bulk(selected, dialog.edit())

    def apply_bulk(
        self, selected: tuple[str, ...], edit: BulkEdit, *, target: Tag | None = None
    ) -> None:
        """Commit one undoable operation for the gallery selection and its revisions."""
        if not selected or self._loading or self._mutating:
            return
        if self._drafts.keys() & set(selected):
            self._set_status("所选图片含有草稿，请保存或舍弃草稿后再批量编辑。")
            return
        try:
            output_shas = (
                active_output_shas(self.library, selected) if edit.state == "archived" else set()
            )
            output = tuple(sha for sha in selected if sha in output_shas)
            local = tuple(sha for sha in selected if sha not in output_shas)
            batch_id = None
            for members, state in ((local, edit.state), (output, None)):
                if members:
                    applied = self.library.apply_batch(
                        members,
                        present=edit.present,
                        clear=edit.clear,
                        replace_present=edit.replace_present,
                        rating=edit.rating,
                        state=state,
                        group_id=edit.group_id,
                        source="manual",
                        expected_revisions={
                            sha: self._assets[sha].revision
                            for sha in members
                            if sha in self._assets
                        },
                    )
                    batch_id = applied or batch_id
        except (sqlite3.Error, OSError, ValueError, KeyError) as error:
            self._report("批量编辑", error)
            return
        dismissed = (
            self._dismiss_untagged_output(selected)
            if not output and (edit.clear or edit.replace_present)
            else 0
        )
        self._load_history_status()
        if (batch_id is not None or dismissed) and (
            edit.present or edit.clear or edit.replace_present
        ):
            self._sync_dataset_tags()
        if output:
            self._archive_output(output)
            return
        self.refresh()
        message = (
            f"已提交 {len(selected)} 张图片的批量操作，可撤销。"
            if batch_id is not None
            else "所选图片状态已一致。"
        )
        if target is not None and batch_id is not None:
            message = f"已对所选 {len(selected)} 张图片应用标签「{target.name}」，可撤销。"
        elif dismissed:
            message = f"已移除标签，并将无标签的 {dismissed} 张图片移出 Output，Input 原文件保留。"
        elif edit.replace_present and batch_id is not None:
            message = f"已清除 {len(selected)} 张的标签，Input 原文件保留，可撤销。"
        self._set_status(message)

    def _dismiss_untagged_output(self, shas: tuple[str, ...]) -> int:
        output_shas = active_output_shas(self.library, shas)
        if not output_shas:
            return 0
        present_map = self.library.get_present_tags_batch(
            output_shas, include_model_output=True
        )
        emptied = [sha for sha in output_shas if not present_map.get(sha)]
        return self.library.dismiss_output(emptied) if emptied else 0

    def _sync_dataset_tags(self) -> None:
        try:
            self._load_tag_panels()
        except (sqlite3.Error, OSError, ValueError) as error:
            LOGGER.warning("标注已保存，刷新数据集标签时遇到错误：%s", error)

    def undo_last(self) -> None:
        """Reverse the library's latest manual batch if its revisions still match."""
        if self._mutating:
            return
        try:
            batch_id = self._latest_reversible()
            if batch_id is None:
                self._load_history_status()
                return
            self.library.undo_batch(batch_id)
        except (sqlite3.Error, OSError, ValueError) as error:
            self._report("撤销标注", error)
            return
        self._load_history_status()
        self._sync_dataset_tags()
        self.refresh()
        self._set_status("上一次标注操作已撤销。")

    def _load_suggestions(self, sha: str) -> None:
        in_output = self.tags_panel.output_view is not None
        self.reject_suggestion.setText("确认该标签未出现" if in_output else "驳回选中建议")
        runs = self.library.get_suggestions(sha, output_only=in_output)
        with QSignalBlocker(self.suggestions):
            self.suggestions.clear()
            pending = 0
            for run in runs:
                provenance = f"模型 {run.model_version} · 阈值 {run.threshold_version}"
                if run.status != "ready" or not run.suggestions:
                    status = SUGGESTION_STATUS.get(run.status, run.status)
                    item = QListWidgetItem(
                        f"{status} · {run.error or provenance}", self.suggestions
                    )
                    item.setToolTip(f"{provenance}\n{run.error or status}")
                for suggestion in run.suggestions:
                    tag = self._tags.get(suggestion.tag_id)
                    label = tag_text(tag) if tag is not None else f"标签 #{suggestion.tag_id}"
                    decision = SUGGESTION_STATUS.get(suggestion.decision, suggestion.decision)
                    item = QListWidgetItem(
                        f"{decision}  {label}  {suggestion.score:.1%}  ·  {run.model_version}",
                        self.suggestions,
                    )
                    item.setToolTip(provenance)
                    if suggestion.decision == "pending":
                        item.setData(Qt.ItemDataRole.UserRole, suggestion.id)
                        pending += 1
            if not runs:
                QListWidgetItem("此图片还没有分类建议。", self.suggestions)
        self._update_suggestions_button(pending)

    def _update_suggestions_button(self, pending: int | None = None) -> None:
        if pending is None:
            pending = sum(
                self.suggestions.item(row).data(Qt.ItemDataRole.UserRole) is not None
                for row in range(self.suggestions.count())
            )
        verb = "收起" if self.suggestions_button.isChecked() else "展开"
        self.suggestions_button.setText(f"{verb}模型建议（{pending}）")

    def _toggle_suggestions(self, shown: bool) -> None:
        self.suggestions_panel.setVisible(shown)
        self.suggestions_button.setAccessibleName("收起模型建议" if shown else "展开模型建议")
        self._update_suggestions_button()
        if shown:
            QTimer.singleShot(0, self._show_suggestion_controls)

    def _show_suggestion_controls(self) -> None:
        if self.suggestions_button.isChecked():
            self.editor_scroll.ensureWidgetVisible(self.suggestions_panel, 0, 0)

    def _selected_suggestion(self) -> int | None:
        items = self.suggestions.selectedItems()
        return items[0].data(Qt.ItemDataRole.UserRole) if items else None

    def _decide_suggestion(self, accept: bool) -> None:
        suggestion_id = self._selected_suggestion()
        draft = self._editor_draft
        if (
            suggestion_id is None
            or draft is None
            or draft.changed
            or self._loading
            or self._mutating
        ):
            return
        try:
            self.library.review_suggestion(
                suggestion_id,
                accept,
                expected_revision=draft.revision,
                confirm_absent=self.tags_panel.output_view is not None,
            )
        except (sqlite3.Error, OSError, ValueError) as error:
            self._report("复核模型建议", error)
            return
        self._load_history_status()
        if accept:
            self._sync_dataset_tags()
        self.refresh()
        if accept:
            self._set_status("已接受建议并保存标注。")
        elif self.tags_panel.output_view is not None:
            self._set_status("已记录该标签未出现。")
        else:
            self._set_status("已驳回建议。")
