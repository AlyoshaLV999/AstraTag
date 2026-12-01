"""Gallery filtering, async asset loading, thumbnails, selection, and detail editor sync."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QItemSelectionModel, QSignalBlocker, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QInputDialog, QListWidgetItem

from ...library import Asset, AssetSource
from ...library.models import MODEL_OUTPUT_SOURCE, OUT_OF_TAG, PENDING_REVIEW_GROUP
from .constants import (
    LOGGER,
    OUTPUT_SOURCE,
    SOURCE_NAMES,
    THUMBNAIL_BATCH,
    THUMBNAIL_DECODE_SIDE,
    GalleryQuery,
)
from .editor import RATINGS, STATES, AnnotationDraft, tag_text
from .media import THUMBNAIL_CACHE_SIZE, TILE_TAGS_ROLE, DecodedImage, TileTag, decode_image


class _GalleryMixin:
    """Catalog queries, gallery grid rendering, thumbnails, selection, and editor state."""

    def _load_tags(self) -> None:
        tags = self.library.list_tags()
        self._tags = {tag.id: tag for tag in tags}
        self._load_tag_panels()

    def _load_tag_panels(self) -> None:
        datasets = self.library.list_tag_groups()
        pending = self.library.list_tags(namespace=PENDING_REVIEW_GROUP)
        self.tags_panel.set_catalog(datasets, (*self._tags.values(), *pending))

    def _load_source_kinds(self) -> None:
        selected = self.source_filter.currentData()
        with QSignalBlocker(self.source_filter):
            self.source_filter.clear()
            self.source_filter.addItem("全部来源", None)
            self.source_filter.addItem("Output", OUTPUT_SOURCE)
            for kind in self.library.list_source_kinds():
                self.source_filter.addItem(SOURCE_NAMES.get(kind, kind), kind)
            self.source_filter.setCurrentIndex(max(self.source_filter.findData(selected), 0))

    def _load_history_status(self) -> None:
        try:
            self._has_reversible_batch = self._latest_reversible() is not None
        except (sqlite3.Error, OSError, ValueError) as error:
            self._has_reversible_batch = False
            self._report("读取撤销历史", error)
        self.undo_button.setEnabled(self._has_reversible_batch and not self._mutating)

    def _latest_reversible(self) -> int | None:
        batches = (
            self.library.latest_batch_id(source=source) for source in ("manual", "suggestion")
        )
        return max((batch for batch in batches if batch is not None), default=None)

    def refresh_catalog(self, *, preferred: str | None = None) -> None:
        """Reload the library after imports or inference jobs write to it."""
        if self._closing:
            return
        try:
            reconciled = self.library.reconcile_restored_deletions()
            if reconciled.errors:
                for error in reconciled.errors:
                    LOGGER.warning("恢复回收站文件：%s", error)
            self._load_tags()
            self._load_source_kinds()
            self._load_history_status()
        except (sqlite3.Error, OSError, ValueError) as error:
            self._report("刷新图库", error)
            return
        if reconciled.restored:
            self._set_status(
                f"检测到从回收站还原的 {len(reconciled.restored)} 张图片，原状态与标签已自动恢复。"
            )
        self.grid.clear_thumbnail_cache()
        self.refresh(preferred=preferred)

    def _filter_changed(self) -> None:
        self._filter_timer.stop()
        self.grid.clearSelection()
        self.refresh(preserve_scroll=False)

    def _source_changed(self) -> None:
        with QSignalBlocker(self.tags_panel):
            self.tags_panel.select_output(
                "tagged" if self.source_filter.currentData() == OUTPUT_SOURCE else None
            )
        self._filter_changed()

    def _browse_confirmed_tags(self) -> None:
        self.tags_panel.select_output(None)

    def open_output(self) -> None:
        """Open the full inference queue regardless of earlier gallery filters."""
        if not self._closing:
            self._reset_filters(output=True)
            self.grid.clearSelection()
            self.refresh_catalog()

    def _step_filter(self, offset: int) -> None:
        self.tags_panel.step_filter(offset)

    def _clear_filters(self) -> None:
        self._reset_filters(output=self.tags_panel.output_view is not None)
        self._filter_changed()

    def _reset_filters(self, *, output: bool) -> None:
        with (
            QSignalBlocker(self.source_filter),
            QSignalBlocker(self.rating_filter),
            QSignalBlocker(self.source_query),
            QSignalBlocker(self.tags_panel),
            QSignalBlocker(self.match_mode),
        ):
            for combo in (self.source_filter, self.rating_filter):
                combo.setCurrentIndex(0)
            self.source_query.clear()
            self.tags_panel.clear_filters()
            self.tags_panel.select_output("tagged" if output else None)
            if output:
                self.source_filter.setCurrentIndex(self.source_filter.findData(OUTPUT_SOURCE))
            self.match_mode.setCurrentIndex(self.match_mode.findData(True))
        self._group_filter = None
        self.group_filter_button.setChecked(False)

    def _choose_group_filter(self) -> None:
        value, accepted = QInputDialog.getText(
            self, "筛选作品组", "作品组名称（留空显示全部）", text=self._group_filter or ""
        )
        if accepted:
            self._group_filter = value.strip() or None
            self._filter_changed()
        self.group_filter_button.setChecked(self._group_filter is not None)

    def set_tag_filter(self, tag_ids: tuple[int, ...], match_all: bool) -> None:
        """Apply an explicit label intersection or union in the gallery."""
        with QSignalBlocker(self.tags_panel), QSignalBlocker(self.match_mode):
            self.tags_panel.select_filter_tags(tag_ids)
            self.match_mode.setCurrentIndex(self.match_mode.findData(match_all))
        self._filter_changed()

    def refresh(
        self, *, preferred: str | None = None, preserve_scroll: bool = True
    ) -> None:
        """Fetch matching image metadata for a continuous, scrollable gallery."""
        if self._closing:
            return
        preferred = preferred or self._current_sha
        selected = self._selected_shas()
        scroll_value = self.grid.verticalScrollBar().value() if preserve_scroll else None
        output_view = self.tags_panel.output_view
        with QSignalBlocker(self.source_filter):
            if output_view is not None:
                self.source_filter.setCurrentIndex(self.source_filter.findData(OUTPUT_SOURCE))
            elif self.source_filter.currentData() == OUTPUT_SOURCE:
                self.source_filter.setCurrentIndex(0)
        rating = self.rating_filter.currentData()
        source_kind = self.source_filter.currentData() if output_view is None else None
        source_query = self.source_query.text().strip() or None
        group_id = self._group_filter
        tag_group, tag_ids = self.tags_panel.filter_group, self.tags_panel.filter_ids
        included_tag_groups = self.tags_panel.included_groups
        excluded_tag_groups = self.tags_panel.excluded_groups
        match_all = bool(self.match_mode.currentData())
        exact_single_tag = self.tags_panel.exact_tag_id is not None
        filters = {
            "tag_group": tag_group,
            "included_tag_groups": included_tag_groups,
            "excluded_tag_groups": excluded_tag_groups,
            "rating": rating,
            "source_kind": source_kind,
            "source_query": source_query,
            "group_id": group_id,
            "tag_ids": tag_ids,
            "match_all": match_all,
            "exact_single_tag": exact_single_tag,
        }

        def list_gallery() -> GalleryQuery:
            found = self.library.list_assets(**filters, output_view=output_view, include_excluded=False)
            shas = [asset.sha256 for asset in found]
            sources = self.library.get_primary_sources(shas)
            raw_tags = self.library.get_present_tags_batch(
                shas, include_model_output=output_view is not None
            )
            tile_tags = {
                sha: tuple(TileTag(tag_id, name, is_model) for tag_id, name, is_model in items)
                for sha, items in raw_tags.items()
            }
            counts = self.library.tag_counts(
                **filters, output_view=output_view, include_excluded=False
            )
            pending_counts = (
                self.library.pending_folder_counts() if tag_group == PENDING_REVIEW_GROUP else None
            )
            output_counts = (
                self.library.output_counts(
                    tag_group=tag_group, included_tag_groups=included_tag_groups
                )[2]
                if output_view is not None else None
            )
            return found, sources, tile_tags, counts, output_counts, pending_counts

        def displayed(result: GalleryQuery) -> None:
            found, sources, tile_tags, counts, output_counts, pending_counts = result
            if self.tags_panel.set_counts(
                counts, output_counts=output_counts, pending_counts=pending_counts
            ):
                self._filter_changed()
                return
            self._populate_grid(
                found,
                sources,
                tile_tags,
                preferred=preferred,
                selected=selected,
                scroll_value=scroll_value,
            )

        def failed(error: str) -> None:
            self._loading = False
            self._update_gallery_controls()
            self.page_status.setText("读取失败 · 可刷新重试")
            if not self._assets:
                self._show_empty_gallery(
                    "图库读取失败", "刷新后重新读取当前视图。", "刷新", self.refresh_catalog
                )
            self._report("读取图库", error)

        self._loading = True
        self.tags_panel.invalidate_counts()
        self.page_status.setText("正在读取…")
        self._update_gallery_controls()
        self._query.submit(list_gallery, displayed, failed)

    def _populate_grid(
        self,
        found: list[Asset],
        sources: dict[str, AssetSource],
        tile_tags: dict[str, tuple[TileTag, ...]],
        *,
        preferred: str | None,
        selected: tuple[str, ...],
        scroll_value: int | None = None,
    ) -> None:
        self._cancel_thumbnails()
        self._loading = False
        self._assets = {asset.sha256: asset for asset in found}
        self._sources = sources
        self._items.clear()
        selected_set = set(selected)
        with QSignalBlocker(self.grid):
            self.grid.clear()
            self.grid.clear_anchor()
            for sha, asset in self._assets.items():
                name = self._asset_name(sha)
                tags = tile_tags.get(sha, ())
                item = QListWidgetItem(name, self.grid)
                item.setData(Qt.ItemDataRole.UserRole, sha)
                item.setData(TILE_TAGS_ROLE, tags)
                tag_summary = "、".join(tag.name for tag in tags) if tags else "无标签"
                item.setToolTip(
                    f"{name}\n标签：{tag_summary}\n{STATES[asset.state]} · {RATINGS[asset.rating]}\nSHA-256 {sha}"
                )
                if sha in selected_set:
                    item.setSelected(True)
                self._items[sha] = item
            current_item = self._items.get(preferred or "") or self.grid.item(0)
            if current_item is not None:
                self.grid.setCurrentItem(current_item, QItemSelectionModel.SelectionFlag.NoUpdate)
                if scroll_value is None:
                    self.grid.scrollToItem(current_item)
        self._focus_selected(force=True)
        self._update_gallery_controls()
        shown = len(self._assets)
        self.page_status.setText(f"{shown:,} 张")
        if shown:
            self.gallery_content.setCurrentWidget(self.grid)
            if scroll_value is not None:
                self.grid.doItemsLayout()
                bar = self.grid.verticalScrollBar()
                bar.setValue(min(scroll_value, bar.maximum()))
        else:
            self._show_no_images()
        if self.status.text() == "正在打开图库…":
            self._set_status("")

    def _show_no_images(self) -> None:
        if (
            self.tags_panel.filter_group is not None
            or self.tags_panel.included_groups
            or self.tags_panel.excluded_groups
            or self.tags_panel.filter_ids
            or isinstance(self.tags_panel.output_view, int)
            or self.rating_filter.currentData() is not None
            or self.source_filter.currentData() not in (None, OUTPUT_SOURCE)
            or self.source_query.text().strip()
            or self._group_filter
        ):
            self._show_empty_gallery(
                "没有符合筛选条件的图片",
                "清空筛选可查看当前视图的所有图片。",
                "清空筛选",
                self._clear_filters,
            )
        elif self.tags_panel.output_view is not None:
            self._show_empty_gallery(
                "暂无 Output 图片",
                "推理后，带标签的待复核图片会显示在这里。",
                "浏览图库",
                self._browse_confirmed_tags,
            )
        else:
            self._show_empty_gallery(
                "图库里还没有图片",
                "导入图片或整理现有目录，开始标注。",
                "导入图片…",
                self.import_files_button.click,
            )

    def _show_empty_gallery(
        self, heading: str, detail: str, label: str, action: Callable[[], None]
    ) -> None:
        self.empty_heading.setText(heading)
        self.empty_detail.setText(detail)
        self.empty_button.setText(label)
        self._empty_action = action
        self.gallery_content.setCurrentWidget(self.empty_gallery)

    def _asset_name(self, sha: str) -> str:
        source = self._sources.get(sha)
        return Path(source.path).name if source is not None else sha[:12]

    def _cancel_thumbnails(self) -> None:
        self._thumbnail_timer.stop()
        self._thumbnail_task.invalidate()
        self._thumbnail_queue.clear()
        self._thumbnail_batch = ()

    def _request_thumbnail(self, sha: str) -> None:
        if (
            self._loading
            or self._closing
            or sha not in self._assets
            or sha in self._thumbnail_batch
        ):
            return
        self._thumbnail_queue[sha] = None
        self._thumbnail_queue.move_to_end(sha)
        if len(self._thumbnail_queue) > THUMBNAIL_CACHE_SIZE:
            self._thumbnail_queue.popitem(last=False)
        if not self._thumbnail_batch and not self._thumbnail_timer.isActive():
            self._thumbnail_timer.start()

    def _load_thumbnails(self) -> None:
        if self._closing or self._loading or not self._thumbnail_queue:
            return
        requested = tuple(reversed(self._thumbnail_queue))[:THUMBNAIL_BATCH]
        for sha in requested:
            del self._thumbnail_queue[sha]
        self._thumbnail_batch = requested

        decode_side = self._thumbnail_decode_side

        def load() -> dict[str, DecodedImage]:
            return {
                sha: decode_image(
                    path, decode_side, expected_sha=self._external_sha(path, sha)
                )
                for sha, path in self.library.asset_paths(requested).items()
            }

        self._thumbnail_task.submit(load, self._show_thumbnails, self._thumbnail_failed)

    def _show_thumbnails(self, images: dict[str, DecodedImage]) -> None:
        self._thumbnail_batch = ()
        self.grid.cache_thumbnails(images)
        for sha, decoded in images.items():
            if decoded.error and (item := self._items.get(sha)) is not None:
                tooltip = item.toolTip().partition("\n无法读取缩略图。")[0]
                item.setToolTip(f"{tooltip}\n无法读取缩略图。{decoded.error}")
        if self._thumbnail_queue:
            self._thumbnail_timer.start()

    def _thumbnail_failed(self, error: str) -> None:
        self._thumbnail_batch = ()
        self._report("读取缩略图", error)
        if self._thumbnail_queue:
            self._thumbnail_timer.start()

    def _on_grid_zoom_changed(self, percent: int) -> None:
        self.zoom_reset.setText(f"{percent}%")
        needed = min(1024, max(THUMBNAIL_DECODE_SIDE, self.grid.iconSize().width()))
        if needed > self._thumbnail_decode_side:
            self._thumbnail_decode_side = needed
            self._cancel_thumbnails()
            self.grid.clear_thumbnail_cache()
            self.grid.viewport().update()

    def _invert_selection(self) -> None:
        with QSignalBlocker(self.grid):
            for index in range(self.grid.count()):
                item = self.grid.item(index)
                item.setSelected(not item.isSelected())
        self._focus_selected()

    def _show_details(self, item: QListWidgetItem | None) -> None:
        sha = self._item_sha(item)
        if sha is None or self._loading:
            return
        self.grid.setCurrentItem(item, QItemSelectionModel.SelectionFlag.NoUpdate)
        self.detail_feedback.clear()
        self.detail_feedback.hide()
        if not self.detail_dialog.isVisible():
            self._size_detail_for_screen()
        self.detail_dialog.show()
        self._load_editor(sha, reload_preview=True)

    def _size_detail_for_screen(self) -> None:
        screen = self.window().screen() or QGuiApplication.primaryScreen()
        if screen is None or screen == self._detail_screen:
            return
        self._detail_screen = screen
        available = screen.availableGeometry()
        width = min(1200, round(available.width() * 0.94))
        height = min(880, round(available.height() * 0.92))
        horizontal = width >= 820
        self.detail_splitter.setOrientation(
            Qt.Orientation.Horizontal if horizontal else Qt.Orientation.Vertical
        )
        self.detail_dialog.resize(width, height)
        if horizontal:
            sizes = [width - 352, 352]
        else:
            preview_height = round(height * 0.59)
            sizes = [preview_height, height - preview_height]
        self.detail_splitter.setSizes(sizes)

    @staticmethod
    def _item_sha(item: QListWidgetItem | None) -> str | None:
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _selected_shas(self) -> tuple[str, ...]:
        return tuple(
            sha for item in self.grid.selectedItems() if (sha := self._item_sha(item)) is not None
        )

    def _update_gallery_controls(self) -> None:
        self.gallery_content.import_available = self._import_cancel is None and not (
            self._closing or self._mutating
        )
        count = len(self._selected_shas())
        editable = not self._loading and not self._mutating
        target = self.tags_panel.target_tag
        self.target_hint.setText(f"目标标签 · {target.name} · 已选 {count} 张" if target else "")
        self.target_hint.setToolTip(tag_text(target) if target else "")
        self.target_hint.setVisible(target is not None)
        self.apply_target_button.setEnabled(target is not None and count > 0 and editable)
        self.rating_actions.setEnabled(count > 0 and editable)
        in_output = self.tags_panel.output_view is not None
        self.gallery_heading.setText("Output" if in_output else "图片")
        self.output_actions.setVisible(in_output)
        self.tagging_actions.setVisible(self.tags_panel.tagging)
        self.clear_output_tags_button.setEnabled(in_output and count > 0 and editable)
        self.archive_output_button.setText(
            ("归档所选" if count else "归档当前结果") if in_output else "归档 Output"
        )
        self.archive_output_button.setToolTip(
            "选择「筛选 → 来源 → Output」归档推理结果。"
            f"按标签分组移到 {self._archive_root}，{OUT_OF_TAG} 自动压缩为 <=512px WebP 移到 "
            f"{self._out_of_tag_root / OUT_OF_TAG}。未打标的图片保留在 Output。"
        )
        self.archive_output_button.setEnabled(
            in_output and bool(self._assets) and editable and self._import_cancel is None and not self._closing
        )
        self.out_of_tag_button.setEnabled(in_output and count > 0 and editable)
        self.match_mode.setVisible(not in_output)
        self.match_mode.setEnabled(not in_output and self.tags_panel.exact_tag_id is None)
        self.empty_button.setEnabled(not self._loading)
        self.current_image_tags.setEnabled(editable)
        self.bulk_button.setText(f"批量编辑（{count}）…" if count else "批量编辑…")
        self.bulk_button.setEnabled(count > 0 and editable)
        self.delete_assets_button.setEnabled(
            count > 0 and editable and self._import_cancel is None and not self._closing
        )
        self.delete_assets_button.setToolTip(
            f"删除所选的 {count} 张图片（移入回收站，可在回收站还原后刷新恢复）"
            if count
            else "删除所选图片（默认移入回收站）"
        )
        self.sync_originals_button.setEnabled(
            not self._mutating and self._import_cancel is None and not self._closing
        )
        self.invert_button.setEnabled(self.grid.count() > 0 and not self._loading)
        self.details_button.setEnabled(self.grid.currentItem() is not None and not self._loading)
        self.grid.setEnabled(not self._loading)
        self.tags_panel.new_group_button.setEnabled(not self._mutating)
        self.new_target_button.setEnabled(
            editable and self.tags_panel.target_group not in (None, OUT_OF_TAG)
        )
        can_import = self._import_cancel is None and not self._closing and not self._mutating
        out_of_tag_target = self._is_out_of_tag_import_target()
        self.compact_out_of_tag_button.setVisible(not in_output and out_of_tag_target)
        self.compact_out_of_tag_button.setEnabled(
            not in_output and out_of_tag_target and editable and self._import_cancel is None and not self._closing
        )
        if out_of_tag_target:
            out_dir = self._out_of_tag_root / OUT_OF_TAG
            self.import_files_button.setToolTip(
                f"当前目标为 {OUT_OF_TAG}：将所选图片直接移入 {out_dir} 并转为 <=512px WebP 缓存格式。"
            )
            self.import_folder_button.setToolTip(
                f"包含子目录。当前目标为 {OUT_OF_TAG}：将外部图片直接移入 {out_dir} 并转为 <=512px WebP 缓存格式。"
            )
            self.gallery_content.setToolTip(
                f"当前目标为 {OUT_OF_TAG}：拖入外部图片或目录将直接移入 {out_dir} 并转为 WebP 缓存格式。"
            )
        else:
            import_tags_hint = "选中图库标签后，重复导入会将已有图片的标签替换为所选标签。"
            self.import_files_button.setToolTip(import_tags_hint)
            self.import_folder_button.setToolTip(f"包含子目录。{import_tags_hint}")
            self.gallery_content.setToolTip("从资源管理器拖入图片或目录，按当前图库筛选标签导入。")
        self.import_files_button.setEnabled(can_import)
        self.import_folder_button.setEnabled(can_import)
        self.undo_button.setEnabled(self._has_reversible_batch and not self._mutating)
        self._update_editor_controls()

    def _focus_selected(self, *_args: object, force: bool = False) -> None:
        current_sha = self._item_sha(self.grid.currentItem())
        selected = self._selected_shas()
        self._update_current_tags(selected, current_sha, force=force)
        sha = current_sha if current_sha in selected or not selected else selected[0]
        if self.detail_dialog.isVisible() and current_sha is not None:
            sha = current_sha
        if force or sha != self._current_sha:
            self._load_editor(sha, reload_preview=sha != self._current_sha)
        self._update_gallery_controls()

    def _update_current_tags(
        self, selected: tuple[str, ...], focused: str | None, *, force: bool
    ) -> None:
        previous = self._selection_order[-1] if self._selection_order else None
        selected_set = set(selected)
        retained = [sha for sha in self._selection_order if sha in selected_set]
        retained_set = set(retained)
        retained.extend(sha for sha in selected if sha not in retained_set and sha != focused)
        if focused in selected_set and focused not in retained_set:
            retained.append(focused)
        self._selection_order = retained
        current = retained[-1] if retained else None
        if current == previous and not force:
            return
        if current is None:
            self.current_image_tags.show_tags(None)
            return
        try:
            records = self.library.get_tag_records(
                current, include_model_output=self.tags_panel.output_view is not None
            )
            tags = [
                self._tags[tag_id]
                for tag_id, item in records.items()
                if item.value == "present" and tag_id in self._tags
            ]
        except (OSError, ValueError, sqlite3.Error) as error:
            self.current_image_tags.show_tags(None)
            self._report("读取图片标签", error)
            return
        self.current_image_tags.show_tags(
            self._asset_name(current),
            sorted(tags, key=lambda tag: (tag.namespace, tag.name, tag.id)),
            model_tags=frozenset(
                tag_id for tag_id, item in records.items() if item.source == MODEL_OUTPUT_SOURCE
            ),
        )

    def _external_sha(self, path: Path, sha: str) -> str | None:
        return None if path.is_relative_to(self.library.root) else sha

    def _load_editor(self, sha: str | None, *, reload_preview: bool) -> None:
        self._current_sha = sha
        self._editor_draft = None
        self.tag_list.clearSelection()
        if sha is None:
            self.image_title.setText("图片标注")
            self.image_title.setToolTip("")
            self.image_info.clear()
            self.image_info.setToolTip("")
            self.preview.show_path(None)
            self._render_editor_tags()
            self.suggestions.clear()
            self._update_suggestions_button(0)
            self._update_editor_controls()
            return
        try:
            asset = self.library.get_asset(sha)
            if asset is None:
                raise ValueError("此图片记录已不可用，请刷新图库。")
            sources = self.library.get_sources(sha)
            draft = self._drafts.get(sha)
            if draft is None:
                records = self.library.get_tag_records(
                    sha, include_model_output=self.tags_panel.output_view is not None
                )
                draft = AnnotationDraft(
                    asset.revision,
                    {tag_id: item.value for tag_id, item in records.items()},
                    asset.rating,
                    asset.rating,
                    model_tags=frozenset(
                        tag_id
                        for tag_id, item in records.items()
                        if item.source == MODEL_OUTPUT_SOURCE
                    ),
                )
            self._editor_draft = draft
            self._show_asset_info(asset, sources)
            if reload_preview and self.detail_dialog.isVisible():
                path = self.library.asset_path(sha)
                self.preview.show_path(path, expected_sha=self._external_sha(path, sha))
            self._load_suggestions(sha)
        except (sqlite3.Error, OSError, ValueError) as error:
            self.preview.show_path(None)
            self.image_title.setText("图片记录无法读取")
            self.image_info.clear()
            self.suggestions.clear()
            self._report("读取图片记录", error)
        self._reflect_draft()

    def _show_asset_info(self, asset: Asset, sources: list[AssetSource]) -> None:
        name = self._asset_name(asset.sha256)
        self.image_title.setText(name if len(name) <= 46 else f"{name[:42]}…")
        self.image_title.setToolTip(name)
        summary = f"{STATES[asset.state]} · {len(sources)} 个来源 · {asset.sha256[:12]}"
        if asset.group_id:
            group = asset.group_id if len(asset.group_id) <= 46 else f"{asset.group_id[:42]}…"
            summary += f"\n作品组 {group}"
        self.image_info.setText(summary)
        details = [f"SHA-256  {asset.sha256}"]
        details.extend(
            f"{SOURCE_NAMES.get(source.source_kind, source.source_kind)}  {source.path}"
            for source in sources
        )
        self.image_info.setToolTip("\n".join(details))

    def _reflect_draft(self) -> None:
        draft = self._editor_draft
        if draft is not None:
            with QSignalBlocker(self.rating_editor):
                self.rating_editor.setCurrentIndex(self.rating_editor.findData(draft.rating))
        self._render_editor_tags()
        self._update_editor_controls()

    def _render_editor_tags(self) -> None:
        if self._editor_draft is None:
            self.tag_list.clear()
            return
        query = self.tag_search.text().strip()
        try:
            tags = self.library.list_tags(query=query) if query else list(self._tags.values())
            self.tag_list.show_tags(tags, self._editor_draft)
        except (sqlite3.Error, OSError, ValueError) as error:
            self._report("搜索标签", error)
        self._update_editor_controls()

    def _update_editor_controls(self) -> None:
        draft = self._editor_draft
        active = draft is not None and not self._loading and not self._mutating
        changed = bool(draft and draft.changed)
        self.editor.setEnabled(active)
        confirm_output = bool(draft and draft.model_tags and self.tags_panel.output_view is not None)
        self.save_button.setEnabled(active and (changed or confirm_output))
        self.save_button.setToolTip(
            "确认当前保留的人物标签，图片可继续在 Output 中归档。"
            if confirm_output else "保存当前图片的标注"
        )
        asset = self._assets.get(self._current_sha or "")
        self.archive_button.setEnabled(active and asset is not None and asset.state != "excluded")
        self.discard_button.setVisible(changed)
        for button in self.tag_actions.values():
            button.setEnabled(active and bool(self.tag_list.selectedItems()))
        pending = self._selected_suggestion() is not None
        self.accept_suggestion.setEnabled(active and pending and not changed)
        self.reject_suggestion.setEnabled(active and pending and not changed)
        self.draft_status.setText(f"未保存草稿 {self.dirty_count} 张" if self.dirty_count else "")
        self.draft_status.setVisible(self.dirty_count > 0)

    def _change_tags(self, value: str | None) -> None:
        if self._editor_draft is not None:
            self._editor_draft.set_labels(self.tag_list.selected_ids(), value)
            self._remember_draft()
            self._render_editor_tags()

    def _edit_rating(self) -> None:
        if self._editor_draft is not None:
            self._editor_draft.rating = self.rating_editor.currentData()
            self._remember_draft()

    def _remember_draft(self) -> None:
        sha, draft = self._current_sha, self._editor_draft
        if sha is not None and draft is not None:
            if draft.changed:
                self._drafts[sha] = draft
            else:
                self._drafts.pop(sha, None)
        self._update_editor_controls()

    def _discard_current_draft(self) -> None:
        if self._current_sha is not None:
            self._drafts.pop(self._current_sha, None)
            self._load_editor(self._current_sha, reload_preview=False)
            self._set_status("已舍弃当前图片的草稿。")
