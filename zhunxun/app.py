"""帧巡程序入口。

启动顺序：日志 → 配置 → 资源自检 → 数据库（首次运行导入默认规则）→ 登录 → 主窗口。

* ``python -m zhunxun.app``            启动图形界面
* ``python -m zhunxun.app --video ...`` 带参数时转发到命令行最小链路（兼容旧用法）
"""

from __future__ import annotations

import sys
from collections.abc import Sequence


def _seed_rules(db, resources_dir) -> None:
    """规则表为空时，从 rules.json / rules.demo.json 导入。"""
    from .ai_core.rule_engine import RuleError, load_rules

    if db.count("rules"):
        return
    for name in ("rules.json", "rules.demo.json"):
        path = resources_dir / name
        if path.exists():
            try:
                db.sync_rules([r.as_dict() for r in load_rules(path)])
            except RuleError:
                pass


def run_gui(argv: Sequence[str] | None = None) -> int:
    """启动图形界面。

    启动顺序：读配置 → 初始化日志 → 资源自检（模型、规则）→ 打开数据库并导入默认规则 →
    登录（初始管理员密码需先修改）→ 主窗口。退出登录会回到登录页，关闭窗口则退出程序。
    任何一步失败都弹窗说明原因，不带着残缺状态继续。

    Args:
        argv: 传给 QApplication 的命令行参数，默认 ``sys.argv``。

    Returns:
        进程退出码，0 表示正常退出。
    """
    from PySide6.QtWidgets import QApplication, QMessageBox

    from .auth import AuthManager
    from .config import ConfigError, data_dir, load_config, log_level
    from .logger import setup_logging
    from .resource import ResourceError, get_resource_paths, run_self_check
    from .storage import Database, StorageError
    from .ui.common import AppContext, apply_light_theme
    from .ui.main_window import MainWindow
    from .ui.views import LoginDialog

    app = QApplication(list(argv) if argv is not None else sys.argv)
    app.setApplicationName("帧巡 FramePatrol")
    apply_light_theme(app)

    try:
        config = load_config()
        ddir = data_dir(config)
        log = setup_logging(ddir / "logs", log_level(config))
        if config.get("_load_error"):
            log.warning("config.json 读取失败，已回退默认配置：%s", config["_load_error"])
        check = run_self_check(config=config)
        log.info("资源自检通过：模型 %s MB，规则 %d 条", check["model"]["size_mb"],
                 check["rules_count"])
        paths = get_resource_paths(config["app"]["data_dir"])
        db_path = ddir / "zhunxun.db"
        db = Database(db_path)
    except (ConfigError, ResourceError, StorageError, OSError) as exc:
        QMessageBox.critical(None, "启动失败", f"{exc}\n\n请检查 resources 目录与模型文件。")
        return 1

    _seed_rules(db, paths.resources)
    auth = AuthManager(db)

    exit_code = 0
    while True:
        login = LoginDialog(
            auth, allow_register=bool(config.get("auth", {}).get("allow_register", True)))
        if not login.exec() or not login.token:
            break
        session = auth.get_session(login.token)
        if auth.must_change_password(login.token):
            # 初始密码人人皆知：不改密码不能进入主界面，取消则回到登录页。
            from .ui.dialogs import ForcePasswordDialog

            if not ForcePasswordDialog(auth, login.token, session.user_id).exec():
                auth.logout(login.token)
                continue
        ctx = AppContext(db=db, db_path=db_path, config=config, auth=auth, session=session,
                         data_dir=ddir, resources_dir=paths.resources,
                         token=login.token or "")
        window = MainWindow(ctx)
        relogin = {"flag": False}
        window.logout_requested.connect(lambda: relogin.update(flag=True))
        window.show()
        exit_code = app.exec()
        auth.logout(login.token)
        if not relogin["flag"]:
            break

    db.close()
    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """程序入口：带 ``--video`` 参数时转命令行分析，否则启动图形界面。"""
    args = list(sys.argv[1:] if argv is None else argv)
    if any(a.startswith("--video") for a in args):
        from .run_minimal import main as run_minimal_main

        return run_minimal_main(args)
    return run_gui()


if __name__ == "__main__":
    raise SystemExit(main())
