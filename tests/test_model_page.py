"""Check the model dropdowns, grouped cache and Qt process lifecycle."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from time import monotonic, sleep

import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QProcess, Qt
from PySide6.QtGui import QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionComboBox

from astratag.gui.model import ModelPage
from astratag.gui.model import page as model_page
from astratag.library import Library
from astratag.ml.registry import registry_path

MODEL = "a" * 64
_RUNNER = '''"""Synthetic CLI used to test process lifecycle and argument handoffs."""
import argparse
import json
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--library', type=Path, required=True)
parser.add_argument('command')
parser.add_argument('--batch-size')
args, rest = parser.parse_known_args()
(args.library / 'last-call.json').write_text(json.dumps(sys.argv[1:]), encoding='utf-8')
text = '进程已运行'.encode('utf-8')
sys.stderr.buffer.write(text[:5])
sys.stderr.buffer.flush()
time.sleep(.02)
sys.stderr.buffer.write(text[5:] + b'\\n')
sys.stderr.buffer.flush()
if args.batch_size == '64':
    time.sleep(30)
if args.batch_size == '24':
    print('synthetic failure', file=sys.stderr)
    raise SystemExit(2)
result = {
    'train': {'model': 'a' * 64, 'trained_tags': 2},
    'predict': {'output': 3, 'archived': 1, 'errors': 1},
    'shuffle-input': {'total': 20, 'input': 10, 'pool': 10, 'deduped': 1, 'renamed': 2, 'moved': 8},
    'cache': {'generated': 7, 'reused': 2, 'errors': 0},
    'review-status': {'tags': [{'name': 'Alice', 'namespace': 'demo', 'can_trial_train': False,
                                'train': {'positive_groups': 4, 'negative_groups': 1},
                                'val': {'positive_groups': 2, 'negative_groups': 0}}]},
}
if args.command == 'trial-train':
    result['trial-train'] = {'run_dir': rest[rest.index('--run-dir') + 1]}
if args.command == 'train':
    print('Loading weights: complete')
    if '--from-model' in rest:
        registry = next((Path.cwd() / 'models' / 'multilabel').iterdir())
        (registry / 'unified.json').write_text(json.dumps({'model_id': 'a' * 64}), encoding='utf-8')
        result['train'].update(model_alias='unified', updated_tags=2, deferred_tags=0)
print(json.dumps(result[args.command]))
if args.command == 'train':
    sys.stdout.write('\\x1b[0m')
'''


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _wait(condition: Callable[[], bool]) -> None:
    deadline = monotonic() + 6
    while not condition() and monotonic() < deadline:
        QApplication.processEvents()
        sleep(0.01)
    assert condition(), "The synthetic Qt process did not reach the expected state"


@pytest.fixture
def page(qt_app: QApplication, tmp_path: Path) -> Iterator[ModelPage]:
    project = tmp_path / "project with spaces"
    (project / "astratag" / "cli").mkdir(parents=True)
    (project / "astratag" / "cli" / "workflow.py").write_text(_RUNNER, encoding="utf-8")
    (project / "astratag" / "cli" / "multilabel.py").write_text(_RUNNER, encoding="utf-8")
    library = Library(tmp_path / "catalog")
    tag = library.get_or_create_tag("character", "分组 A", "Alice")
    library.get_or_create_tag("character", "分组 B", "Bob")
    path = tmp_path / "sample.png"
    Image.new("RGB", (10, 10), "red").save(path)
    asset = library.import_file(path).asset
    library.apply_batch((asset.sha256,), present=(tag.id,), state="archived")
    entry = registry_path(project, library.catalog_id) / MODEL
    entry.mkdir(parents=True)
    (entry / "model.json").write_text(
        json.dumps(
            {
                "name": "统一模型",
                "input_size": 384,
                "trained_tags": 2,
                "ready_tags": 1,
                "registered_at": "2026-11-18",
            }
        ),
        encoding="utf-8",
    )
    (entry / "best.pt").touch()
    (entry / "snapshot.json").touch()
    widget = ModelPage(project, library)
    yield widget
    widget.prepare_close()
    _wait(lambda: not widget.busy)
    widget.deleteLater()
    qt_app.processEvents()


def _call(page: ModelPage) -> list[str]:
    return json.loads((page.library.root / "last-call.json").read_text(encoding="utf-8"))


def test_training_defaults_and_continue_registered_model(page: ModelPage) -> None:
    page.show()
    QApplication.processEvents()
    assert not page.train_button.isEnabled()
    page.train_groups.select_all.click()
    assert page.train_groups.selected() == ["分组 a", "分组 b"]
    page.train_groups.select_all.click()
    assert not page.train_button.isEnabled()
    page.train_groups.buttons["分组 a"].click()
    assert page.train_groups.selected() == ["分组 a"]
    assert page.train_button.isEnabled()
    assert page.train_model.isVisible()
    assert page.epochs.currentData() == 30
    assert page.train_mode.currentData() == "unified"

    # Exercise the actual arrow hit area instead of setting the value programmatically.
    option = QStyleOptionComboBox()
    option.initFrom(page.epochs)
    arrow = page.epochs.style().subControlRect(
        QStyle.ComplexControl.CC_ComboBox,
        option,
        QStyle.SubControl.SC_ComboBoxArrow,
        page.epochs,
    )
    QTest.mouseClick(page.epochs, Qt.MouseButton.LeftButton, pos=arrow.center())
    assert page.epochs.view().isVisible()
    page.epochs.hidePopup()

    page.epochs.setCurrentIndex(page.epochs.findData(30))
    page.train_mode.setCurrentIndex(page.train_mode.findData("standalone"))
    page.train_button.click()
    _wait(lambda: not page.busy)
    args = _call(page)
    assert args == [
        "--library",
        str(page.library.root),
        "train",
        "--resolution",
        "384",
        "--epochs",
        "30",
        "--batch-size",
        "8",
        "--learning-rate",
        "0.001",
        "--device",
        "auto",
        "--no-deferred-calibration",
        "--keep-models",
        "3",
        "--group",
        "分组 a",
        "--standalone",
    ]
    page.train_mode.setCurrentIndex(page.train_mode.findData("continue"))
    page.train_model.setCurrentIndex(page.train_model.findData(MODEL))
    assert page.train_model.isVisible()
    assert page.train_model.currentData() == MODEL
    assert not page.train_resolution_field.isVisible()
    page.train_button.click()
    _wait(lambda: not page.busy)
    assert _call(page)[-2:] == ["--from-model", MODEL]
    assert "统一模型已就绪" in page.status.text()
    assert page.predict_model.currentData() == "unified"
    assert "进程已运行" in page._log_path.read_text(encoding="utf-8")


def test_prediction_uses_model_id_and_signals_output(page: ModelPage) -> None:
    changed: list[bool] = []
    viewed: list[bool] = []
    page.catalog_changed.connect(lambda: changed.append(True))
    page.view_output_requested.connect(lambda: viewed.append(True))
    page.view_output_button.click()
    assert viewed == [True]
    page.start_prediction()
    _wait(lambda: not page.busy)
    assert _call(page)[2:] == [
        "predict",
        "--model",
        MODEL,
        "--device",
        "auto",
        "--batch-size",
        "32",
        "--fallback-candidates",
        "0",
    ]
    assert "写入 Output 3 张" in page.status.text()
    assert "读取失败 1 张" in page.status.text()
    assert changed == [True]

    page.predict_batch.setCurrentIndex(page.predict_batch.findData(24))
    page.start_prediction()
    _wait(lambda: not page.busy)
    assert "未完成" in page.status.text()
    assert "synthetic failure" in page.log.toPlainText()
    assert changed == [True, True]


def test_review_evidence_and_trial_use_the_same_scope(page: ModelPage) -> None:
    assert not page.review_button.isEnabled()
    group = "分组 a"
    tag = page.library.list_tags(kind="character", namespace=group)[0]
    page.train_groups.buttons[group].click()
    page.review_button.click()
    _wait(lambda: not page.busy)
    scope = ["--tag-id", str(tag.id)]
    assert _call(page)[2:] == ["review-status", *scope]
    assert "0/1" in page.status.text()
    assert "Alice" in page.log.toPlainText()
    assert "验证 正 2 / 负 0" in page.log.toPlainText()
    page.train_mode.setCurrentIndex(page.train_mode.findData("reviewed"))
    page.train_button.click()
    _wait(lambda: not page.busy)
    args = _call(page)[2:]
    assert args[: 1 + len(scope)] == ["trial-train", *scope]
    assert args[args.index("--input-size") + 1] == "384"
    run = Path(args[args.index("--run-dir") + 1])
    assert run.parent == page.project_root / "logs" / "character-trials" / page.library.catalog_id
    assert str(run) in page.status.text()
    assert not (page._registry / "unified.json").exists()


def test_training_reports_registered_model_when_dropdown_cannot_load_it(
    page: ModelPage, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_page, "list_models", lambda _registry: [])
    page.train_groups.buttons["分组 a"].click()
    page.start_training()
    _wait(lambda: not page.busy)
    assert "训练完成，已登记模型" in page.status.text()
    assert "下拉列表无法读取该模型" in page.status.text()
    assert page.predict_model.currentData() is None


def test_cache_requires_an_explicit_group_and_remembers_it(page: ModelPage) -> None:
    assert not page.cache_button.isEnabled()
    page.restore_settings({"tab": 2, "cache_group": "分组 a", "cache_resolution": 448})
    assert page.tabs.currentIndex() == 2
    assert page.cache_button.isEnabled()
    page.cache_button.click()
    _wait(lambda: not page.busy)
    assert _call(page)[2:] == ["cache", "--dataset", "分组 a", "--resolution", "448"]
    assert "新生成 7" in page.status.text()
    assert page.settings_state()["cache_group"] == "分组 a"
    assert "log" not in page.settings_state()


def test_cancel_waits_for_process_exit(page: ModelPage) -> None:
    page.predict_batch.setCurrentIndex(page.predict_batch.findData(64))
    page.start_prediction()
    _wait(lambda: "进程已运行" in page.log.toPlainText())
    page.stop_button.click()
    assert page.busy and "正在停止" in page.status.text()
    _wait(lambda: not page.busy)
    assert "已停止" in page.status.text()
    assert page.process.state() == QProcess.ProcessState.NotRunning
    assert page.predict_button.isEnabled()


def test_start_failure_releases_job(page: ModelPage, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_page.sys, "executable", str(page.library.root / "missing-python.exe"))
    page.start_prediction()
    _wait(lambda: not page.busy)
    assert "启动失败" in page.status.text()
    assert page._log_file is None
    assert page.predict_button.isEnabled()


def test_shorter_task_form_leaves_room_for_logs(page: ModelPage) -> None:
    page.resize(840, 680)
    page.show()
    QApplication.processEvents()
    train_height = page.tabs.height()
    page.tabs.setCurrentIndex(2)
    QApplication.processEvents()
    assert page.cache_button.isVisible()
    assert page.tabs.height() < train_height


def test_incoming_log_preserves_selection_and_scrolled_position(page: ModelPage) -> None:
    page.resize(840, 680)
    page.show()
    page.log.setPlainText("\n".join(f"line {index}" for index in range(200)))
    cursor = page.log.textCursor()
    cursor.movePosition(QTextCursor.MoveOperation.End)
    cursor.movePosition(QTextCursor.MoveOperation.StartOfLine, QTextCursor.MoveMode.KeepAnchor)
    page.log.setTextCursor(cursor)
    page._append_log("\nline 200")
    assert page.log.textCursor().selectedText() == "line 199"

    cursor.clearSelection()
    page.log.setTextCursor(cursor)
    scroll = page.log.verticalScrollBar()
    scroll.setValue(scroll.maximum() - 6)
    position = scroll.value()
    page._append_log("\nline 201")
    assert scroll.value() == position


def test_training_summary_markdown_generation_and_gui_rendering(
    page: ModelPage, tmp_path: Path
) -> None:
    """Format a Markdown training summary and render it in ModelPage's summary tab."""
    from types import SimpleNamespace

    import torch

    from astratag.ml.training import format_training_summary_markdown

    snapshot = SimpleNamespace(
        stats=lambda: {"splits": {"train": 120, "val": 30, "calibration": 30}},
    )
    artifact = {
        "encoder": {"name": "facebook/dinov3-vitl16-pretrain-lvd1689m", "input_size": 384},
        "selected_epoch": 12,
        "tags": [
            {"id": 1, "kind": "character", "namespace": "hsr", "name": "流萤"},
            {"id": 2, "kind": "character", "namespace": "hsr", "name": "知更鸟"},
        ],
        "validation": {
            "macro_average_precision": 0.9421,
            "per_tag": {
                "1": {"positive": 15, "negative": 15, "average_precision": 0.9812},
                "2": {"positive": 3, "negative": 27, "average_precision": 0.9030},
            },
        },
        "thresholds": {
            "1": {
                "status": "ready",
                "threshold": 0.72,
                "positive": 14,
                "negative": 16,
                "accepted": 13,
                "observed_precision": 0.965,
            },
            "2": {
                "status": "insufficient_calibration_support",
                "threshold": None,
                "positive": 2,
                "negative": 28,
                "accepted": 0,
                "observed_precision": None,
            },
        },
        "similarity_thresholds": torch.tensor([0.48, 0.35]),
    }
    history = [{"epoch": i, "train_loss": 0.1, "val_macro_average_precision": 0.9} for i in range(1, 21)]
    md = format_training_summary_markdown(
        snapshot,
        artifact,
        history,
        outcomes={"1": "updated", "2": "insufficient_support"},
        elapsed_seconds=42.5,
    )
    assert "# 训练总结" in md
    assert "0.9421" in md
    assert "流萤" in md and "0.72" in md and "0.48" in md
    assert "知更鸟" in md and "校准样本不足" in md
    assert "42.5 秒" in md

    summary_file = tmp_path / "summary.md"
    summary_file.write_text(md, encoding="utf-8")
    page._load_training_summary({"summary_path": str(summary_file)})
    page._update_controls()
    assert page.output_tabs.currentWidget() is page.summary_view
    assert page.open_summary_button.isEnabled()
    rendered = page.summary_view.toPlainText()
    assert "训练总结" in rendered
    assert "流萤" in rendered
    assert "知更鸟" in rendered


def test_tqdm_carriage_return_overwrites_progress_line_in_place(page: ModelPage) -> None:
    """In-place tqdm carriage-return updates replace the active line without spamming lines."""
    page.log.clear()
    page._pending_cr = False
    page._append_log("[3/4 开始训练]\n")
    page._append_log("\rEpoch  1/18 [LoRA微调]:  10%|█         | 10/100 [00:05<00:45]")
    page._append_log("\rEpoch  1/18 [LoRA微调]:  50%|█████     | 50/100 [00:25<00:25]")
    page._append_log("\rEpoch  1/18 [LoRA微调]: 100%|██████████| 100/100 [00:50<00:00]\n")
    # Simulate a leave=False eval bar cleared via \r + spaces + \r before the summary line.
    page._append_log("\rEpoch  1/18 [验证评估]:  50%|█████     | 5/10")
    page._append_log("\r" + " " * 60 + "\r")
    page._append_log("Epoch  1/18 [LoRA微调 55.0s] | Loss 0.0011 | Val mAP 0.7983\n")
    lines = page.log.toPlainText().splitlines()
    assert lines == [
        "[3/4 开始训练]",
        "Epoch  1/18 [LoRA微调]: 100%|██████████| 100/100 [00:50<00:00]",
        "Epoch  1/18 [LoRA微调 55.0s] | Loss 0.0011 | Val mAP 0.7983",
    ]
    # Split CRLF across chunks must act as a normal newline rather than overwriting.
    page._append_log("header\r")
    page._append_log("\nnext line\n")
    assert page.log.toPlainText().splitlines()[-2:] == ["header", "next line"]


def test_efficiency_controls_and_training_guide_tab(page: ModelPage) -> None:
    """Verify efficiency scheme controls, CLI flag handoff, settings persistence, and guide tab."""
    import torch

    from astratag.ml.snapshot import SnapshotRow
    from astratag.ml.training import select_replay_indices

    # 1. Guide tab exists at index 3 alongside 训练 / 推理 / 生成缓存 and renders Markdown.
    assert page.tabs.count() == 4
    assert page.tabs.tabText(3) == "训练说明"
    guide_text = page.guide_view.toPlainText()
    assert "训练方案与效率优化说明" in guide_text
    assert "复用已有 LoRA" in guide_text
    assert "动态回放" in guide_text
    assert "延迟校准" in guide_text

    # 2. Selecting efficiency options passes the corresponding CLI flags.
    page.train_groups.buttons["分组 a"].click()
    page.train_strength.setCurrentIndex(page.train_strength.findData("reuse_lora"))
    page.ready_replay_ratio.setCurrentIndex(page.ready_replay_ratio.findData(0.20))
    page.ready_replay_min.setCurrentIndex(page.ready_replay_min.findData(30))
    page.ready_replay_max.setCurrentIndex(page.ready_replay_max.findData(150))
    page.early_stopping.setCurrentIndex(page.early_stopping.findData(5))
    page.deferred_calibration.setCurrentIndex(page.deferred_calibration.findData(True))
    page.realtime_register.setCurrentIndex(page.realtime_register.findData(False))
    page.keep_models.setCurrentIndex(page.keep_models.findData(5))
    page.train_button.click()
    _wait(lambda: not page.busy)
    args = _call(page)
    assert "--reuse-lora" in args
    assert "--ready-replay-ratio" in args and args[args.index("--ready-replay-ratio") + 1] == "0.2"
    assert "--ready-replay-min" in args and args[args.index("--ready-replay-min") + 1] == "30"
    assert "--ready-replay-max" in args and args[args.index("--ready-replay-max") + 1] == "150"
    assert "--early-stopping" in args and args[args.index("--early-stopping") + 1] == "5"
    assert "--no-deferred-calibration" not in args
    assert "--no-realtime-register" in args
    assert "--keep-models" in args and args[args.index("--keep-models") + 1] == "5"

    # 3. Dynamic replay selection keeps 100% of unready rows and caps ready-only rows cleanly.
    rows = [
        *[SnapshotRow(f"{i:064x}", f"r{i}.png", f"g{i}", "train", (1,), (), ()) for i in range(100)],
        *[SnapshotRow(f"{100 + i:064x}", f"u{i}.png", f"gu{i}", "train", (2,), (), ()) for i in range(10)],
        *[SnapshotRow(f"{200 + i:064x}", f"n{i}.png", f"gn{i}", "train", (), (1, 2), ()) for i in range(5)],
    ]
    picked_20 = select_replay_indices(
        rows, {1}, ratio=0.20, min_per_tag=15, max_per_tag=30, rng=torch.Generator().manual_seed(42)
    )
    # 100 * 0.20 = 20 ready rows + 10 unready rows + 5 negative rows = 35 rows.
    assert len(picked_20) == 35
    assert set(range(100, 110)).issubset(picked_20)
    picked_zero = select_replay_indices(
        rows, {1}, ratio=0.0, min_per_tag=15, max_per_tag=30, rng=torch.Generator().manual_seed(42)
    )
    assert len(picked_zero) == 15
    assert all(idx >= 100 for idx in picked_zero)


def test_prune_models_keeps_latest_n_and_active_unified(tmp_path: Path) -> None:
    """Verify prune_models retains newest N revisions plus active unified and deletes older ones."""
    from astratag.ml.registry import (
        activate_unified_model,
        get_model,
        list_models,
        prune_models,
    )

    reg = tmp_path / "models" / "multilabel" / "00000000-0000-0000-0000-000000000001"
    ids = []
    for idx in range(4):
        mid = f"{idx + 1:064x}"
        d = reg / mid
        d.mkdir(parents=True)
        (d / "best.pt").write_bytes(b"pt")
        (d / "model.json").write_text(
            json.dumps(
                {
                    "name": f"m{idx}",
                    "input_size": 384,
                    "trained_tags": 10,
                    "ready_tags": 5,
                    "registered_at": f"2026-11-2{idx}T00:00:00+00:00",
                }
            ),
            encoding="utf-8",
        )
        ids.append(mid)
    # Activate oldest model (ids[0]) as unified; keep_latest=2 should keep ids[3], ids[2], and ids[0].
    activate_unified_model(reg, get_model(reg, ids[0]))
    removed = prune_models(reg, 2)
    assert removed == [ids[1]]
    remaining = {m.id for m in list_models(reg)}
    assert remaining == {ids[0], ids[2], ids[3]}


def test_shuffle_input_pool_dedupes_renames_and_preserves_subdirectories(
    page: ModelPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify shuffle_input_pool ignores subdirs, hashes only name+size collisions, renames collisions, and wires GUI."""
    from astratag.ml import input_pool as wf

    hashed_paths: list[Path] = []
    orig_hash = wf._file_sha256

    def tracked_hash(path: Path) -> tuple[Path, str]:
        hashed_paths.append(path)
        return orig_hash(path)

    monkeypatch.setattr(wf, "_file_sha256", tracked_hash)

    proj = tmp_path / "shuffle_proj"
    inp = proj / "input"
    pool = tmp_path / "pool_x"
    inp.mkdir(parents=True)
    pool.mkdir(parents=True)
    (pool / "subdir").mkdir()
    (pool / "subdir" / "ignored.jpg").write_bytes(b"subdir-ignored")
    (pool / "note.txt").write_text("keep", encoding="utf-8")

    # Identical (name, sha256) across input and pool -> keep one, delete duplicate.
    (inp / "dup.jpg").write_bytes(b"same-bytes")
    (pool / "dup.jpg").write_bytes(b"same-bytes")
    # Same name, different content (same size) -> both hashed, both kept, one auto-renamed.
    (inp / "clash.png").write_bytes(b"bytes-A")
    (pool / "clash.png").write_bytes(b"bytes-B")
    # Distinct extra images -> unique filenames must NOT be hashed at all.
    for i in range(4):
        (pool / f"extra_{i}.jpg").write_bytes(f"extra-{i}".encode())

    report = wf.shuffle_input_pool(proj, pool, count=3, seed=7)
    assert len(hashed_paths) == 4
    assert report["total"] == 7
    assert report["deduped"] == 1
    assert report["input"] == 3
    assert report["pool"] == 4
    inp_imgs = [p for p in inp.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".png"}]
    pool_imgs = [p for p in pool.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".png"}]
    assert len(inp_imgs) == 3
    assert len(pool_imgs) == 4
    assert (pool / "subdir" / "ignored.jpg").read_bytes() == b"subdir-ignored"
    assert (pool / "note.txt").read_text(encoding="utf-8") == "keep"
    all_contents = sorted(p.read_bytes() for p in [*inp_imgs, *pool_imgs])
    assert sorted(
        [b"same-bytes", b"bytes-A", b"bytes-B", b"extra-0", b"extra-1", b"extra-2", b"extra-3"]
    ) == all_contents

    # GUI controls & CLI handoff.
    page.set_shuffle_pool_dirs([pool])
    page.shuffle_count.setValue(1200)
    page.shuffle_button.click()
    _wait(lambda: not page.busy)
    assert _call(page)[2:] == ["shuffle-input", "--pool-dir", str(pool), "--count", "1200"]
    assert "洗牌完成" in page.status.text()
    assert page.settings_state()["shuffle_pool_dirs"] == [str(pool)]
    assert page.settings_state()["shuffle_count"] == 1200


def test_training_summary_only_reports_inference_readiness_transitions(
    page: ModelPage, tmp_path: Path
) -> None:
    """Only tags crossing the 'ready' inference boundary appear in the comparison diff tables."""
    from types import SimpleNamespace

    import torch

    from astratag.ml.training import format_training_summary_markdown

    snapshot = SimpleNamespace(
        stats=lambda: {"train": {"images": 200}, "val": {"images": 50}, "calibration": {"images": 50}}
    )
    previous_artifact = {
        "tags": [
            {"id": 1, "kind": "character", "namespace": "hsr", "name": "稳健角色"},
            {"id": 2, "kind": "character", "namespace": "hsr", "name": "小幅提升仍未达标"},
            {"id": 3, "kind": "character", "namespace": "hsr", "name": "新晋达标角色"},
            {"id": 4, "kind": "character", "namespace": "hsr", "name": "跌出阈值角色"},
        ],
        "validation": {
            "macro_average_precision": 0.70,
            "per_tag": {
                "1": {"average_precision": 1.00},
                "2": {"average_precision": 0.10},
                "3": {"average_precision": 0.65},
                "4": {"average_precision": 0.96},
            },
        },
        "thresholds": {
            "1": {"status": "ready", "threshold": 0.70, "observed_precision": 1.00, "accepted": 20},
            "2": {"status": "precision_or_coverage_target_unmet", "threshold": None, "positive": 10},
            "3": {"status": "precision_or_coverage_target_unmet", "threshold": None, "positive": 12},
            "4": {"status": "ready", "threshold": 0.75, "observed_precision": 0.96, "accepted": 15},
        },
    }
    current_artifact = {
        "encoder": {"name": "facebook/dinov3-vitl16-pretrain-lvd1689m", "input_size": 384},
        "selected_epoch": 10,
        "tags": [
            *previous_artifact["tags"],
            {"id": 5, "kind": "character", "namespace": "zzz", "name": "新增即达标"},
        ],
        "validation": {
            "macro_average_precision": 0.80,
            "per_tag": {
                "1": {"average_precision": 0.96},  # 100% -> 95% still ready -> must NOT report!
                "2": {"average_precision": 0.22},  # 0.10 -> 0.22 still unready -> must NOT report!
                "3": {"average_precision": 0.94},  # unready -> ready -> MUST report unlocked!
                "4": {"average_precision": 0.72},  # ready -> unready -> MUST report dropped!
                "5": {"average_precision": 0.98},  # newly added -> ready -> MUST report unlocked!
            },
        },
        "thresholds": {
            "1": {"status": "ready", "threshold": 0.72, "observed_precision": 0.95, "accepted": 19},
            "2": {"status": "precision_or_coverage_target_unmet", "threshold": None, "positive": 10},
            "3": {"status": "ready", "threshold": 0.80, "observed_precision": 0.97, "accepted": 14},
            "4": {"status": "precision_or_coverage_target_unmet", "threshold": None, "positive": 15},
            "5": {"status": "ready", "threshold": 0.85, "observed_precision": 0.99, "accepted": 18},
        },
        "similarity_thresholds": torch.tensor([0.5, 0.3, 0.5, 0.3, 0.6]),
    }

    md = format_training_summary_markdown(
        snapshot,
        current_artifact,
        [{"epoch": 1, "train_loss": 0.05, "val_macro_average_precision": 0.80}],
        previous_artifact=previous_artifact,
        elapsed_seconds=60.0,
    )
    diff_section = md.split("## 与上次训练对比")[1].split("## 需关注的标签")[0]
    assert "新解锁可推理标签（+2 个）" in diff_section
    assert "跌出可推理标签（-1 个）" in diff_section
    assert "新晋达标角色" in diff_section and "未达标 → 可推理" in diff_section
    assert "新增即达标" in diff_section and "新增 → 可推理" in diff_section
    assert "跌出阈值角色" in diff_section and "可推理 → 未达标" in diff_section
    # Fluctuations that do not cross the 'ready' threshold must NOT appear in the diff section.
    assert "稳健角色" not in diff_section
    assert "小幅提升仍未达标" not in diff_section

    summary_file = tmp_path / "summary.md"
    summary_file.write_text(md, encoding="utf-8")
    page._load_training_summary({"summary_path": str(summary_file)})
    assert "与上次训练对比" in page.summary_view.toPlainText()


def test_shuffle_input_pool_cross_volume_atomic_move_and_overlap_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify shuffle rejects nested dirs, never overwrites, and handles cross-drive moves safely."""
    import errno
    import os

    from astratag.ml import input_pool as wf

    proj = tmp_path / "proj"
    inp = proj / "input"
    nested = inp / "nested_pool"
    nested.mkdir(parents=True)
    with pytest.raises(ValueError, match="互相包含"):
        wf.shuffle_input_pool(proj, nested, count=1)

    pool = tmp_path / "pool"
    pool.mkdir()
    src = inp / "Photo.jpg"
    dst = pool / "photo.jpg"
    extra = pool / "move_me.jpg"
    src.write_bytes(b"upper-photo")
    dst.write_bytes(b"lower-photo")
    extra.write_bytes(b"extra-photo")

    # Simulate cross-volume EXDEV on os.rename for cross-directory moves so atomic copy+verify runs.
    real_rename = os.rename
    cross_volume_calls = 0

    def simulated_cross_device_rename(a: object, b: object) -> None:
        nonlocal cross_volume_calls
        src_p, dst_p = Path(a), Path(b)
        if src_p.parent != dst_p.parent:
            cross_volume_calls += 1
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        real_rename(a, b)

    monkeypatch.setattr(os, "rename", simulated_cross_device_rename)
    report = wf.shuffle_input_pool(proj, pool, count=3, seed=42)
    assert report["total"] == 3
    assert report["input"] == 3
    assert report["pool"] == 0
    assert report["deduped"] == 0
    assert cross_volume_calls >= 2
    remaining_bytes = sorted(
        p.read_bytes()
        for folder in (inp, pool)
        for p in folder.iterdir()
        if p.is_file()
    )
    assert remaining_bytes == [b"extra-photo", b"lower-photo", b"upper-photo"]
    assert not list(inp.glob("*.part")) and not list(pool.glob("*.part"))

    # _safe_move_no_overwrite refuses to overwrite an existing destination and keeps src intact.
    a_file = tmp_path / "a.jpg"
    b_file = tmp_path / "b.jpg"
    a_file.write_bytes(b"source-data")
    b_file.write_bytes(b"existing-target")
    with pytest.raises(FileExistsError):
        wf._safe_move_no_overwrite(a_file, b_file)
    assert a_file.read_bytes() == b"source-data"
    assert b_file.read_bytes() == b"existing-target"


def test_shuffle_input_pool_pass2_failure_restores_temp_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass-2 failure must roll back or cleanly rename every .shuffle_tmp_* file without data loss."""
    from astratag.ml import input_pool as wf

    def _find_swap_seed(proj_root: Path, pool_root: Path) -> int:
        # Pick a deterministic seed where input/a.jpg and pool/a.jpg swap directories.
        for candidate in range(64):
            items = [proj_root / "input" / "a.jpg", pool_root / "a.jpg"]
            import random

            random.Random(candidate).shuffle(items)
            if items[0] == pool_root / "a.jpg":
                return candidate
        raise AssertionError("Could not find swap seed")

    # Case 1: Fail on move #1 -> both Pass-1 temp files restore to their exact original paths.
    proj1 = tmp_path / "p1"
    inp1 = proj1 / "input"
    pool1 = tmp_path / "pool1"
    inp1.mkdir(parents=True)
    pool1.mkdir()
    (inp1 / "a.jpg").write_bytes(b"in-a")
    (pool1 / "a.jpg").write_bytes(b"pool-a")
    swap_seed = _find_swap_seed(proj1, pool1)

    def fail_first(_src: Path, _dst: Path) -> None:
        raise OSError("simulated disk full on first move")

    monkeypatch.setattr(wf, "_safe_move_no_overwrite", fail_first)
    with pytest.raises(OSError, match="simulated disk full"):
        wf.shuffle_input_pool(proj1, pool1, count=1, seed=swap_seed)
    assert (inp1 / "a.jpg").read_bytes() == b"in-a"
    assert (pool1 / "a.jpg").read_bytes() == b"pool-a"
    assert not any(
        p.name.startswith(".shuffle_tmp_") for p in (*inp1.iterdir(), *pool1.iterdir())
    )

    # Case 2: Fail on move #2 after move #1 occupied the other file's original path -> no .shuffle_tmp_* stranded.
    monkeypatch.undo()
    real_move = wf._safe_move_no_overwrite
    calls = 0

    def fail_second(src: Path, dst: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated disk full on second move")
        real_move(src, dst)

    monkeypatch.setattr(wf, "_safe_move_no_overwrite", fail_second)
    with pytest.raises(OSError, match="simulated disk full on second move"):
        wf.shuffle_input_pool(proj1, pool1, count=1, seed=swap_seed)
    all_remaining = [*inp1.iterdir(), *pool1.iterdir()]
    assert not any(p.name.startswith(".shuffle_tmp_") for p in all_remaining)
    assert sorted(p.read_bytes() for p in all_remaining) == [b"in-a", b"pool-a"]


def test_train_catalog_realtime_register_protects_rollback_model_when_no_tags_updated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With realtime_register=True and keep_models=1, previous model must survive for rollback."""
    import torch

    from astratag.ml import workflow as wf
    from astratag.ml.artifacts import (
        ARTIFACT_FORMAT,
        metric_head_config,
        stamp_artifact,
    )
    from astratag.ml.encoding import FEATURE_MODE_V2, PREPROCESSING_VERSION
    from astratag.ml.registry import (
        activate_unified_model,
        get_unified_model,
        register_model,
        registry_path,
    )
    from astratag.ml.snapshot import build_snapshot, write_snapshot

    project = tmp_path / "project"
    library = Library(tmp_path / "library")
    tag = library.get_or_create_tag("character", "hsr", "Robin")
    img = tmp_path / "robin.png"
    Image.new("RGB", (24, 24), "cyan").save(img)
    asset = library.import_file(img).asset
    library.apply_batch((asset.sha256,), present=(tag.id,), state="archived")

    tags, rows = library.snapshot_data(training_only=True, include_excluded=True, accepted_labels=True)
    snap = build_snapshot(rows, tags, catalog_id=library.catalog_id, accepted_labels=True)

    def _write_run(run_dir: Path, bias_val: float) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        write_snapshot(snap, run_dir / "snapshot.json")
        hc = metric_head_config(16)
        payload = {
            "format": ARTIFACT_FORMAT,
            "snapshot_sha256": snap.sha256,
            "catalog_id": library.catalog_id,
            "encoder": {
                "name": "dummy",
                "revision": "rev1",
                "identity": "dummy@rev1",
                "hidden_size": 16,
                "input_size": 32,
                "preprocessing": PREPROCESSING_VERSION,
                "feature_mode": FEATURE_MODE_V2,
            },
            "tags": [{"id": tag.id, "kind": tag.kind, "namespace": tag.namespace, "name": tag.name}],
            "head_config": hc,
            "head_state": {
                "proj.0.weight": torch.ones(16),
                "proj.0.bias": torch.zeros(16),
                "proj.1.weight": torch.zeros(int(hc["hidden_dim"]), 16),
                "proj.4.weight": torch.zeros(int(hc["embed_dim"]), int(hc["hidden_dim"])),
                "weight": torch.zeros(1, int(hc["embed_dim"])),
                "bias": torch.tensor([bias_val]),
            },
            "prototypes": torch.zeros(1, int(hc["embed_dim"])),
            "similarity_thresholds": torch.zeros(1),
            "thresholds": {str(tag.id): {"status": "ready", "threshold": 0.5}},
            "calibration_policy": {
                "target_observed_precision": 0.95,
                "min_accepted_known_groups": 1,
            },
            "training_evidence": {str(tag.id): "a" * 64},
        }
        stamp_artifact(payload)
        torch.save(payload, run_dir / "best.pt")

    registry = registry_path(project, library.catalog_id)
    seed_run = tmp_path / "seed_run"
    _write_run(seed_run, 0.1)
    prev_model = register_model(registry, library.catalog_id, seed_run, name="seed")
    activate_unified_model(registry, prev_model)

    def fake_train(_snapshot, *, run_dir: Path, on_best_saved=None, **_kwargs):
        _write_run(run_dir, 0.9)
        if on_best_saved is not None:
            on_best_saved(run_dir)
        return {
            "updated_tags": [],
            "update_outcomes": {str(tag.id): "retained_previous"},
            "validation": {"macro_average_precision": 0.5},
        }

    monkeypatch.setattr("astratag.ml.training.train", fake_train)
    result = wf.train_catalog(
        library,
        project,
        device="cpu",
        unified=True,
        realtime_register=True,
        keep_models=1,
    )
    assert result["model"] == prev_model.id
    active = get_unified_model(registry)
    assert active is not None and active.id == prev_model.id
    assert prev_model.checkpoint.is_file()


def test_prediction_custom_input_dir_gui_and_settings(page: ModelPage, tmp_path: Path) -> None:
    """Custom prediction input directory toggles UI text, forwards --input-dir, and persists cleanly."""
    custom_dir = tmp_path / "external_infer"
    custom_dir.mkdir()

    assert page.predict_button.text() == "推理 Input"
    assert not page.predict_input_reset_button.isEnabled()

    page.predict_input_dir.setText(str(custom_dir))
    assert page.predict_button.text() == "推理所选目录"
    assert page.predict_input_reset_button.isEnabled()
    assert "临时输入目录" in page.predict_hint.text()

    page.start_prediction()
    _wait(lambda: not page.busy)
    assert _call(page)[2:] == [
        "predict",
        "--model",
        MODEL,
        "--device",
        "auto",
        "--batch-size",
        "32",
        "--fallback-candidates",
        "0",
        "--input-dir",
        str(custom_dir),
    ]
    assert page.settings_state()["predict_input_dir"] == str(custom_dir)

    page.predict_input_reset_button.click()
    assert page.predict_input_dir.text() == ""
    assert page.predict_button.text() == "推理 Input"
    assert not page.predict_input_reset_button.isEnabled()

    page.restore_settings({"predict_input_dir": str(custom_dir)})
    assert page.predict_input_dir.text() == str(custom_dir)
    assert page.predict_button.text() == "推理所选目录"

    # Pointing back to project input/ omits --input-dir.
    page.predict_input_dir.setText(str(page.project_root / "input"))
    assert page.predict_button.text() == "推理 Input"
    page.start_prediction()
    _wait(lambda: not page.busy)
    assert "--input-dir" not in _call(page)


def test_shuffle_input_pool_multiple_pools_and_home_retention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multiple pool dirs dedupe globally, keep leftover pool images in-place, and allow nested pools."""
    from astratag.ml import input_pool as wf

    proj = tmp_path / "multi_proj"
    inp = proj / "input"
    pool_a = tmp_path / "pool_a"
    pool_b = tmp_path / "pool_b"
    pool_a_sub = pool_a / "sub"
    for folder in (inp, pool_a, pool_b, pool_a_sub):
        folder.mkdir(parents=True)

    (inp / "in_0.jpg").write_bytes(b"in-0")
    (inp / "in_1.jpg").write_bytes(b"in-1")
    for idx in range(3):
        (pool_a / f"a_{idx}.jpg").write_bytes(f"pool-a-{idx}".encode())
    for idx in range(3):
        (pool_b / f"b_{idx}.png").write_bytes(f"pool-b-{idx}".encode())
    # Same name & content across pool_a and pool_b -> deduped.
    (pool_a / "shared.jpg").write_bytes(b"dup-across-pools")
    (pool_b / "shared.jpg").write_bytes(b"dup-across-pools")
    # Nested pool sub/ participates only as its own pool.
    (pool_a_sub / "nested.jpg").write_bytes(b"nested-pool-img")

    pool_dirs_set = {pool_a.resolve(), pool_b.resolve(), pool_a_sub.resolve()}
    cross_pool_moves: list[tuple[Path, Path]] = []
    real_move = wf._safe_move_no_overwrite

    def tracked_move(src: Path, dst: Path) -> None:
        if src.parent in pool_dirs_set and dst.parent in pool_dirs_set:
            cross_pool_moves.append((src, dst))
        real_move(src, dst)

    monkeypatch.setattr(wf, "_safe_move_no_overwrite", tracked_move)

    report = wf.shuffle_input_pool(
        proj, [pool_a, pool_b, pool_a_sub, pool_a], count=4, seed=19
    )
    assert report["pool_dirs"] == 3
    assert report["deduped"] == 1
    assert report["total"] == 10
    assert report["input"] == 4
    assert report["pool"] == 6
    assert cross_pool_moves == []

    inp_files = [p for p in inp.iterdir() if p.is_file()]
    pool_files = [p for folder in (pool_a, pool_b, pool_a_sub) for p in folder.iterdir() if p.is_file()]
    assert len(inp_files) == 4
    assert len(pool_files) == 6
    # Verify non-empty overlap guard still applies against input/.
    with pytest.raises(ValueError, match="互相包含"):
        wf.shuffle_input_pool(proj, [pool_a, inp], count=2)
    with pytest.raises(ValueError, match="至少需要"):
        wf.shuffle_input_pool(proj, [], count=2)


def test_multi_shuffle_pool_gui_management_and_legacy_restore(
    page: ModelPage, tmp_path: Path
) -> None:
    """ModelPage supports adding/removing multiple pool dirs, forwarding all of them, and migrating settings."""
    pool_1 = tmp_path / "pool_one"
    pool_2 = tmp_path / "pool_two"
    pool_1.mkdir()
    pool_2.mkdir()

    page.set_shuffle_pool_dirs([])
    assert page.shuffle_pool_dirs() == []
    assert not page.shuffle_button.isEnabled()

    assert not page.add_shuffle_pool_dir(page.project_root / "input")
    assert "默认参与洗牌" in page.status.text()

    assert page.add_shuffle_pool_dir(pool_1)
    assert page.add_shuffle_pool_dir(pool_2)
    assert not page.add_shuffle_pool_dir(pool_1)
    assert "已在列表中" in page.status.text()
    assert page.shuffle_pool_dirs() == [str(pool_1), str(pool_2)]
    assert page.shuffle_button.isEnabled()
    assert "2 个池目录" in page.shuffle_hint.text()

    page.start_shuffle()
    _wait(lambda: not page.busy)
    assert _call(page)[2:] == [
        "shuffle-input",
        "--pool-dir",
        str(pool_1),
        "--pool-dir",
        str(pool_2),
        "--count",
        str(page.shuffle_count.value()),
    ]
    assert page.settings_state()["shuffle_pool_dirs"] == [str(pool_1), str(pool_2)]

    # Selecting an entry enables removal, and deleting all disables shuffle.
    page.shuffle_pool_list.item(0).setSelected(True)
    assert page.shuffle_remove_button.isEnabled()
    page.remove_selected_shuffle_pool_dirs()
    assert page.shuffle_pool_dirs() == [str(pool_2)]

    # Legacy single-path preference key restores cleanly into the list.
    page.restore_settings({"shuffle_pool_dir": str(pool_1)})
    assert page.shuffle_pool_dirs() == [str(pool_1)]


def test_infer_input_custom_directory_and_cli_parsing(tmp_path: Path) -> None:
    """infer_input reads only from custom input_dir when supplied, validates redirects, and CLI parses flags."""
    from types import SimpleNamespace

    import torch

    from astratag.cli.workflow import _parser
    from astratag.library import objects as lib_objects
    from astratag.ml import inference as ml_inference
    from astratag.ml import workflow as wf
    from astratag.ml.artifacts import ARTIFACT_FORMAT, metric_head_config, stamp_artifact
    from astratag.ml.encoding import FEATURE_MODE_V2, PREPROCESSING_VERSION
    from astratag.ml.registry import activate_unified_model, register_model, registry_path
    from astratag.ml.snapshot import build_snapshot, write_snapshot

    parsed_predict = _parser().parse_args(
        ["predict", "--model", "unified", "--input-dir", str(tmp_path / "custom")]
    )
    assert parsed_predict.input_dir == tmp_path / "custom"
    parsed_shuffle = _parser().parse_args(
        ["shuffle-input", "--pool-dir", str(tmp_path / "p1"), "--pool-dir", str(tmp_path / "p2")]
    )
    assert parsed_shuffle.pool_dir == [tmp_path / "p1", tmp_path / "p2"]

    project = tmp_path / "proj"
    default_input = project / "input"
    custom_input = tmp_path / "batch_dir"
    default_input.mkdir(parents=True)
    custom_input.mkdir(parents=True)

    library = Library(tmp_path / "lib")
    tag = library.get_or_create_tag("character", "hsr", "Kafka")
    seed_img = tmp_path / "seed.png"
    Image.new("RGB", (16, 16), "blue").save(seed_img)
    seed_asset = library.import_file(seed_img).asset
    library.apply_batch((seed_asset.sha256,), present=(tag.id,), state="archived")
    tags, rows = library.snapshot_data(training_only=True, include_excluded=True, accepted_labels=True)
    snap = build_snapshot(rows, tags, catalog_id=library.catalog_id, accepted_labels=True)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_snapshot(snap, run_dir / "snapshot.json")
    hc = metric_head_config(4)
    payload = {
        "format": ARTIFACT_FORMAT,
        "snapshot_sha256": snap.sha256,
        "catalog_id": library.catalog_id,
        "encoder": {
            "name": "dummy",
            "revision": "r1",
            "identity": "dummy@r1",
            "hidden_size": 4,
            "input_size": 16,
            "preprocessing": PREPROCESSING_VERSION,
            "feature_mode": FEATURE_MODE_V2,
        },
        "tags": [{"id": tag.id, "kind": tag.kind, "namespace": tag.namespace, "name": tag.name}],
        "head_config": hc,
        "head_state": {
            "proj.0.weight": torch.ones(4),
            "proj.0.bias": torch.zeros(4),
            "proj.1.weight": torch.zeros(int(hc["hidden_dim"]), 4),
            "proj.4.weight": torch.zeros(int(hc["embed_dim"]), int(hc["hidden_dim"])),
            "weight": torch.zeros(1, int(hc["embed_dim"])),
            "bias": torch.zeros(1),
        },
        "prototypes": torch.zeros(1, int(hc["embed_dim"])),
        "thresholds": {str(tag.id): {"status": "ready", "threshold": 0.5}},
        "calibration_policy": {
            "target_observed_precision": 0.95,
            "min_accepted_known_groups": 1,
        },
        "similarity_thresholds": torch.zeros(1),
    }
    stamp_artifact(payload)
    torch.save(payload, run_dir / "best.pt")
    registry = registry_path(project, library.catalog_id)
    model = register_model(registry, library.catalog_id, run_dir, name="u")
    activate_unified_model(registry, model)

    default_only = default_input / "default_ignored.png"
    custom_only = custom_input / "custom_target.png"
    Image.new("RGB", (20, 20), "green").save(default_only)
    Image.new("RGB", (22, 22), "yellow").save(custom_only)

    predicted_paths: list[Path] = []
    orig_predict = ml_inference.predict
    try:
        def fake_predict(paths, *, known_shas, **_kwargs):
            predicted_paths.extend(paths)
            for p in paths:
                yield SimpleNamespace(
                    path=p,
                    sha256=known_shas[p],
                    model_version="m1",
                    threshold_version="t1",
                    scores={tag.id: 0.9},
                    status="ready",
                    error="",
                )

        ml_inference.predict = fake_predict
        report = wf.infer_input(library, project, model.id, input_dir=custom_input, device="cpu")
    finally:
        ml_inference.predict = orig_predict

    assert report["files"] == 1
    assert report["output"] == 1
    assert len(predicted_paths) == 1
    assert custom_only.is_file()

    with pytest.raises(ValueError, match="不存在"):
        wf.infer_input(library, project, model.id, input_dir=tmp_path / "missing_dir")

    orig_is_redirect = wf.is_redirect
    try:
        wf.is_redirect = lambda p: p == custom_input or lib_objects.is_redirect(p)
        with pytest.raises(ValueError, match="符号链接或目录联接"):
            wf.infer_input(library, project, model.id, input_dir=custom_input)
    finally:
        wf.is_redirect = orig_is_redirect


def test_training_summary_plain_language_diagnostics_and_recommendations(
    page: ModelPage, tmp_path: Path
) -> None:
    """Summary renders plain-language accuracy, per-tag data counts, reasons, and advice."""
    from types import SimpleNamespace

    import torch

    from astratag.ml.training import format_training_summary_markdown

    stats_payload = {
        "train": {
            "images": 180,
            "tags": {
                "1": {"positive": 42, "positive_groups": 30},
                "2": {"positive": 8, "positive_groups": 6},
                "3": {"positive": 40, "positive_groups": 32},
                "4": {"positive": 2, "positive_groups": 2},
                "5": {"positive": 12, "positive_groups": 2},
                "6": {"positive": 15, "positive_groups": 10},
            },
        },
        "val": {
            "images": 60,
            "tags": {
                "1": {"positive": 12, "positive_groups": 10},
                "2": {"positive": 1, "positive_groups": 1},
                "3": {"positive": 12, "positive_groups": 10},
                "4": {"positive": 0, "positive_groups": 0},
                "5": {"positive": 1, "positive_groups": 1},
                "6": {"positive": 5, "positive_groups": 4},
            },
        },
        "calibration": {
            "images": 30,
            "tags": {
                "1": {"positive": 6, "positive_groups": 5},
                "2": {"positive": 1, "positive_groups": 1},
                "3": {"positive": 6, "positive_groups": 5},
                "4": {"positive": 0, "positive_groups": 0},
                "5": {"positive": 1, "positive_groups": 1},
                "6": {"positive": 5, "positive_groups": 4},
            },
        },
        "test": {
            "images": 30,
            "tags": {
                "1": {"positive": 5, "positive_groups": 4},
                "2": {"positive": 1, "positive_groups": 1},
                "3": {"positive": 5, "positive_groups": 4},
                "4": {"positive": 0, "positive_groups": 0},
                "5": {"positive": 1, "positive_groups": 1},
                "6": {"positive": 5, "positive_groups": 4},
            },
        },
    }
    snapshot = SimpleNamespace(stats=lambda: stats_payload)
    artifact = {
        "encoder": {"name": "facebook/dinov3-vitl16-pretrain-lvd1689m", "input_size": 384},
        "selected_epoch": 15,
        "calibration_policy": {"target_observed_precision": 0.95, "min_accepted_known_groups": 4},
        "tags": [
            {"id": 1, "kind": "character", "namespace": "hsr", "name": "达标角色"},
            {"id": 2, "kind": "character", "namespace": "hsr", "name": "高分缺图角色"},
            {"id": 3, "kind": "character", "namespace": "hsr", "name": "多图低准角色"},
            {"id": 4, "kind": "character", "namespace": "hsr", "name": "两图未参训角色"},
            {"id": 5, "kind": "character", "namespace": "hsr", "name": "同图变体角色"},
            {"id": 6, "kind": "other", "namespace": "OUTOFTAG", "name": "OUTOFTAG"},
        ],
        "validation": {
            "macro_average_precision": 0.8125,
            "macro_precision": 0.885,
            "macro_recall": 0.740,
            "per_tag": {
                "1": {"positive": 12, "negative": 48, "average_precision": 0.96, "precision": 0.98, "recall": 0.92, "f1": 0.949},
                "2": {"positive": 1, "negative": 59, "average_precision": 0.95, "precision": 1.00, "recall": 1.00, "f1": 1.00},
                "3": {"positive": 12, "negative": 48, "average_precision": 0.62, "precision": 0.71, "recall": 0.58, "f1": 0.638},
                "4": {"positive": 0, "negative": 60, "average_precision": None, "precision": None, "recall": None, "f1": None},
                "5": {"positive": 1, "negative": 59, "average_precision": 0.91, "precision": 1.00, "recall": 1.00, "f1": 1.00},
                "6": {"positive": 5, "negative": 55, "average_precision": 0.62, "precision": None, "recall": 0.0, "f1": 0.0},
            },
        },
        "thresholds": {
            "1": {
                "status": "ready",
                "threshold": 0.76,
                "positive": 18,
                "negative": 72,
                "positive_groups": 15,
                "accepted": 17,
                "observed_precision": 0.972,
                "observed_recall": 0.889,
            },
            "2": {
                "status": "precision_or_coverage_target_unmet",
                "threshold": None,
                "positive": 2,
                "negative": 88,
                "positive_groups": 2,
                "best_precision": 1.0,
                "best_recall": 1.0,
                "max_groups_at_target_precision": 2,
                "max_covered_groups": 2,
            },
            "3": {
                "status": "precision_or_coverage_target_unmet",
                "threshold": None,
                "positive": 18,
                "negative": 72,
                "positive_groups": 15,
                "best_precision": 0.74,
                "best_recall": 0.65,
                "max_groups_at_target_precision": 1,
                "max_covered_groups": 15,
            },
            "4": {"status": "no_training_support", "threshold": None, "positive": 0, "negative": 0},
            "5": {
                "status": "insufficient_calibration_support",
                "threshold": None,
                "positive": 2,
                "negative": 88,
                "positive_groups": 2,
            },
            "6": {
                "status": "precision_or_coverage_target_unmet",
                "threshold": None,
                "positive": 10,
                "negative": 80,
                "positive_groups": 8,
                "best_precision": None,
                "best_recall": 0.0,
                "max_groups_at_target_precision": 0,
                "max_covered_groups": 0,
            },
        },
        "similarity_thresholds": torch.tensor([0.52, 0.45, 0.38, 0.35, 0.40, 0.35]),
    }
    history = [{"epoch": 1, "train_loss": 0.1, "val_macro_average_precision": 0.8125}]
    md = format_training_summary_markdown(snapshot, artifact, history, elapsed_seconds=12.3)

    assert "怎么看这些数字" in md
    assert "精确率 **88.5%** · 召回率 **74.0%**" in md
    assert "校准精确率 ≥ **95%**，且至少命中 **4** 组独立作品" in md
    assert "良好" in md and "优秀" in md

    assert "高分缺图角色" in md
    assert "11 张 (训8/验1/校1)" in md
    assert "精确率 100.0% / 召回率 100.0%" in md
    assert "验证+校准仅 2 组正例" in md
    assert "识别已好，补足样本量" in md

    assert "多图低准角色" in md
    assert "63 张" in md
    assert "高精度覆盖不足" in md
    assert "数据量已不低，优先排查错标/易混角色" in md

    assert "两图未参训角色" in md
    assert "2 张 (训2/验0/校0)" in md
    assert "样本过少（未能同时分入训练集和验证集，未参与训练）" in md
    assert "建议补充约 +18 张" in md

    assert "同图变体角色" in md
    assert "15 张/5 组" in md
    assert "需不同作品，非同图变体" in md

    assert "OUTOFTAG" in md
    assert "置信度过低/未过相似度门限" in md
    assert "建议补充约 +20 张（多风格无关杂图，补至 ≥50 张）" in md

    assert "达标角色" in md and "88.9%" in md and "0.76 / 0.52" in md

    summary_file = tmp_path / "summary.md"
    summary_file.write_text(md, encoding="utf-8")
    page._load_training_summary({"summary_path": str(summary_file)})
    rendered = page.summary_view.toPlainText()
    assert "怎么看这些数字" in rendered
    assert "高分缺图角色" in rendered
    assert "两图未参训角色" in rendered

