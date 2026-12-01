"""Desktop application bootstrap and system font recovery."""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication, QMessageBox

LOGGER = logging.getLogger("astratag.gui")


def ensure_system_fonts() -> None:
    """Recover Windows fonts when a managed desktop hides the system font registry."""
    if os.name == "nt" and not QFontDatabase.families():
        for filename in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf"):
            path = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / filename
            if path.is_file():
                QFontDatabase.addApplicationFont(str(path))


def main(argv: Sequence[str] | None = None) -> int:
    """Create and run the AstraTag desktop workbench."""
    from ..core.paths import library_root
    from ..library import Library
    from .runtime import configure_app_logging, data_directory
    from .shell import WorkspaceWindow

    parser = argparse.ArgumentParser(description="AstraTag 桌面工作台")
    parser.add_argument("--library", type=Path, help="使用指定的本地图库目录")
    args = parser.parse_args(argv)
    project_root = Path(__file__).resolve().parents[2]

    app = QApplication(sys.argv[:1])
    ensure_system_fonts()
    app.setApplicationName("AstraTag")
    app.setOrganizationName("AstraTag")
    try:
        data_dir = data_directory()
        log_path = configure_app_logging(root=data_dir)
        library = Library(
            library_root(args.library, project_root=project_root, user_data_dir=data_dir)
        )
        window = WorkspaceWindow(project_root, data_dir, log_path, library)
        if os.name == "nt":
            from ctypes import windll

            if windll.shell32.IsUserAnAdmin():
                window.setWindowTitle(f"{window.windowTitle()}（管理员）")
                window.statusBar().showMessage(
                    "管理员窗口无法接收普通资源管理器拖入的文件。"
                    "请在资源管理器双击项目中的 Start-AstraTag.cmd 打开普通窗口。"
                )
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        LOGGER.exception("启动失败")
        QMessageBox.critical(
            None,
            "AstraTag 启动失败",
            f"无法读取用户数据或初始化窗口：{error}\n请检查用户数据目录权限和运行日志。",
        )
        return 2
    window.show()
    return app.exec()
