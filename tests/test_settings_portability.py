"""Portability, configurable workspace settings, and offline/online encoder tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from astratag.cli.workflow import _parser
from astratag.gui.library import LibraryPage
from astratag.gui.model import ModelPage
from astratag.gui.runtime import load_preferences
from astratag.gui.settings_page import WorkspaceSettings
from astratag.gui.shell import WorkspaceWindow
from astratag.library import Library
from astratag.ml import encoding, input_pool


@pytest.fixture(scope="module")
def qt_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_workspace_settings_defaults_and_round_trip(tmp_path: Path) -> None:
    project = tmp_path / "proj"
    library = Library(tmp_path / "lib")

    defaults = WorkspaceSettings.from_mapping(
        {"archive_root": 123, "allow_download": "invalid"}
    )
    assert defaults == WorkspaceSettings()
    assert defaults.resolved_archive_root(project, library) == project / "datasets" / "archived"
    assert defaults.resolved_out_of_tag_root(project) == project / "datasets"
    assert defaults.resolved_input_root(project) == project / "input"
    assert defaults.resolved_cache_root(project) == project / "cache" / "multilabel"
    assert defaults.resolved_models_root(project) == project / "models" / "multilabel"

    registered = tmp_path / "existing_datasets"
    registered.mkdir()
    img = tmp_path / "img.png"
    Image.new("RGB", (16, 16), "red").save(img)
    (registered / "g" / "c").mkdir(parents=True)
    img.replace(registered / "g" / "c" / "a.png")
    mapping = tmp_path / "map.json"
    mapping.write_text("[]", encoding="utf-8")
    from astratag.library.original_import import register_original_dataset

    register_original_dataset(library, registered, mapping)
    assert defaults.resolved_archive_root(project, library) == registered.resolve()

    custom = WorkspaceSettings(
        archive_root="custom_archive",
        out_of_tag_root=str(tmp_path / "oot"),
        input_root=str(tmp_path / "inp"),
        cache_root=str(tmp_path / "cache"),
        models_root=str(tmp_path / "models"),
        encoder_model="facebook/dinov3-vitb16-pretrain-lvd1689m",
        allow_download=False,
    )
    reloaded = WorkspaceSettings.from_mapping(custom.to_dict())
    assert reloaded == custom
    assert reloaded.resolved_archive_root(project, library) == project / "custom_archive"
    assert reloaded.resolved_out_of_tag_root(project) == tmp_path / "oot"
    assert reloaded.resolved_input_root(project) == tmp_path / "inp"
    assert reloaded.resolved_cache_root(project) == tmp_path / "cache"
    assert reloaded.resolved_models_root(project) == tmp_path / "models"


def test_workspace_window_settings_apply_persist_and_reset(
    qt_app: QApplication, tmp_path: Path
) -> None:
    project = tmp_path / "proj"
    user_dir = tmp_path / "user"
    library = Library(tmp_path / "lib")

    window = WorkspaceWindow(project, user_dir, user_dir / "session.log", library)
    try:
        assert window.library_page._archive_root == project / "datasets" / "archived"
        assert window.model_page.shuffle_pool_dirs() == []

        custom_archive = tmp_path / "my_archive"
        custom_oot = tmp_path / "my_oot"
        custom_input = tmp_path / "my_input"
        custom_cache = tmp_path / "my_cache"
        custom_models = tmp_path / "my_models"
        local_model = tmp_path / "local_dinov3"
        local_model.mkdir()

        window.settings_page.archive_root_edit.setText(str(custom_archive))
        window.settings_page.out_of_tag_root_edit.setText(str(custom_oot))
        window.settings_page.input_root_edit.setText(str(custom_input))
        window.settings_page.cache_root_edit.setText(str(custom_cache))
        window.settings_page.models_root_edit.setText(str(custom_models))
        window.settings_page.encoder_model_edit.setText(str(local_model))
        window.settings_page.allow_download_check.setChecked(False)
        window.settings_page.apply_button.click()

        assert window.library_page._archive_root == custom_archive
        assert window.library_page._out_of_tag_root == custom_oot
        assert window.library_page._input_root == custom_input
        assert window.model_page._input_root == custom_input
        assert window.model_page._cache_root == custom_cache
        assert window.model_page._models_root == custom_models
        assert window.model_page._encoder_model == str(local_model)
        assert window.model_page._allow_download is False
        assert "已应用并保存" in window.settings_status.text()

        saved = load_preferences(root=user_dir)["workspace_settings"]
        assert saved["archive_root"] == str(custom_archive)
        assert saved["allow_download"] is False

        # Reject path edits while a background job is flagged active.
        window.model_page._running = True
        window.settings_page.archive_root_edit.setText(str(tmp_path / "ignored"))
        window.settings_page.apply_button.click()
        assert "请等待" in window.settings_status.text()
        assert window.library_page._archive_root == custom_archive
        assert window.settings_page.archive_root_edit.text() == str(custom_archive)
        window.model_page._running = False
    finally:
        window.close()
        window.deleteLater()
        qt_app.processEvents()

    reopened = WorkspaceWindow(project, user_dir, user_dir / "session2.log", library)
    try:
        assert reopened.library_page._archive_root == tmp_path / "my_archive"
        assert reopened.model_page._cache_root == tmp_path / "my_cache"
        assert reopened.model_page._allow_download is False

        reopened.settings_page.reset_all_button.click()
        assert reopened.library_page._archive_root == project / "datasets" / "archived"
        assert reopened.library_page._input_root == project / "input"
        assert reopened.model_page._allow_download is True
    finally:
        reopened.close()
        reopened.deleteLater()
        qt_app.processEvents()


def test_model_page_forwards_custom_workspace_paths_and_offline_flag(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "proj"
    (project / "astratag" / "cli").mkdir(parents=True)
    (project / "astratag" / "cli" / "workflow.py").write_text("", encoding="utf-8")
    library = Library(tmp_path / "lib")
    library.get_or_create_tag("character", "demo", "Alice")

    custom_input = tmp_path / "inp"
    custom_cache = tmp_path / "cache"
    custom_models = tmp_path / "models"
    local_encoder = str(tmp_path / "local_vit")

    page = ModelPage(
        project,
        library,
        input_root=custom_input,
        cache_root=custom_cache,
        models_root=custom_models,
        encoder_model=local_encoder,
        allow_download=False,
    )
    launched: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(page, "_launch", lambda cmd, args: launched.append((cmd, args)))
    try:
        assert page.shuffle_pool_dirs() == []
        page.train_groups.buttons["demo"].click()
        page.start_training()
        cmd, train_args = launched.pop()
        assert cmd == "train"
        assert "--model-name" in train_args and local_encoder in train_args
        assert "--offline" in train_args
        assert train_args[train_args.index("--cache-root") + 1] == str(custom_cache)
        assert train_args[train_args.index("--models-root") + 1] == str(custom_models)

        page.predict_model.clear()
        page.predict_model.addItem("unified", "unified")
        page.start_prediction()
        cmd, predict_args = launched.pop()
        assert cmd == "predict"
        assert predict_args[predict_args.index("--input-dir") + 1] == str(custom_input)
        assert "--offline" in predict_args
        assert predict_args[predict_args.index("--cache-root") + 1] == str(custom_cache)
        assert predict_args[predict_args.index("--models-root") + 1] == str(custom_models)

        pool = tmp_path / "pool"
        pool.mkdir()
        page.add_shuffle_pool_dir(pool)
        page.start_shuffle()
        cmd, shuffle_args = launched.pop()
        assert cmd == "shuffle-input"
        assert shuffle_args[shuffle_args.index("--input-dir") + 1] == str(custom_input)

        page.cache_group.addItem("demo", "demo")
        page.cache_group.setCurrentIndex(page.cache_group.findData("demo"))
        page.start_cache()
        cmd, cache_args = launched.pop()
        assert cmd == "cache"
        assert cache_args[cache_args.index("--cache-root") + 1] == str(custom_cache)
    finally:
        page.prepare_close()
        page.deleteLater()
        qt_app.processEvents()


def test_shuffle_input_pool_custom_input_dir_and_cli_required_pool(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    custom_input = tmp_path / "custom_input"
    pool = tmp_path / "pool"
    pool.mkdir()
    for i in range(4):
        (pool / f"img_{i}.png").write_bytes(f"data-{i}".encode())

    report = input_pool.shuffle_input_pool(proj, [pool], count=2, seed=5, input_dir=custom_input)
    assert report == {
        "total": 4,
        "input": 2,
        "pool": 2,
        "pool_dirs": 1,
        "deduped": 0,
        "renamed": 0,
        "moved": 2,
    }
    assert len(list(custom_input.iterdir())) == 2
    assert len(list(pool.iterdir())) == 2

    with pytest.raises(SystemExit):
        _parser().parse_args(["shuffle-input"])


def test_load_encoder_prefers_local_cache_before_online_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import transformers

    calls: list[bool] = []
    config = SimpleNamespace(
        model_type="dinov3_vit",
        hidden_size=4,
        _commit_hash="rev123",
        to_json_string=lambda use_diff=False: "{}",
    )
    dummy_model = type(
        "_Dummy",
        (),
        {
            "config": config,
            "requires_grad_": lambda self, flag=True: self,
            "eval": lambda self: self,
            "to": lambda self, device: self,
        },
    )()

    def fake_from_pretrained(_ref: str, *, local_files_only: bool, **_kwargs: object) -> object:
        calls.append(local_files_only)
        if local_files_only:
            raise OSError("not cached locally")
        return dummy_model

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", fake_from_pretrained)
    loaded = encoding.load_encoder(
        "facebook/dinov3-vitb16-pretrain-lvd1689m",
        None,
        device=encoding.choose_device("cpu"),
        local_files_only=False,
    )
    assert calls == [True, False]
    assert loaded.identity == "hub:facebook/dinov3-vitb16-pretrain-lvd1689m@rev123"


def test_source_package_has_no_personal_drive_paths_and_library_defaults_portable(
    qt_app: QApplication, tmp_path: Path
) -> None:
    root = Path(__file__).resolve().parents[1] / "astratag"
    forbidden = ("F:/datasets", "F:\\datasets", "F:\\x", "F:/x")
    for py_file in root.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Found hardcoded personal path {token!r} in {py_file}"

    library = Library(tmp_path / "lib")
    page = LibraryPage(library, project_root=tmp_path)
    try:
        assert page._archive_root == tmp_path / "datasets" / "archived"
        assert sys.platform != "win32" or str(page._archive_root).startswith(str(tmp_path))
    finally:
        page.prepare_close()
        page.deleteLater()
        qt_app.processEvents()
