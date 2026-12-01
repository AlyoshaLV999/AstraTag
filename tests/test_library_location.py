"""Library resolution is consistent for existing workspaces and overrides."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

from astratag.core.paths import library_root


def test_existing_project_catalog_takes_precedence_over_user_default(tmp_path: Path) -> None:
    project = tmp_path / "workspace"
    managed = project / "datasets" / "library"
    user_data = tmp_path / "user"
    managed.mkdir(parents=True)
    with patch.dict(os.environ, {"ASTRATAG_LIBRARY": "", "ASTRAVISION_LIBRARY": ""}):
        assert library_root(project_root=project, user_data_dir=user_data) == user_data / "library"
        (managed / "library.sqlite3").touch()
        assert library_root(project_root=project, user_data_dir=user_data) == managed
    assert not user_data.exists()


def test_explicit_path_and_environment_take_precedence(tmp_path: Path) -> None:
    project = tmp_path / "workspace"
    managed = project / "datasets" / "library"
    managed.mkdir(parents=True)
    (managed / "library.sqlite3").touch()
    environment = tmp_path / "configured"
    legacy_env = tmp_path / "legacy"
    explicit = tmp_path / "explicit"
    with patch.dict(
        os.environ,
        {"ASTRATAG_LIBRARY": str(environment), "ASTRAVISION_LIBRARY": str(legacy_env)},
    ):
        assert library_root(project_root=project) == environment
        assert library_root(explicit, project_root=project) == explicit
    with patch.dict(
        os.environ,
        {"ASTRATAG_LIBRARY": "", "ASTRAVISION_LIBRARY": str(legacy_env)},
    ):
        assert library_root(project_root=project) == legacy_env
    assert not environment.exists()
    assert not legacy_env.exists()
    assert not explicit.exists()
