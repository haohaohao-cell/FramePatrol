"""测试 auth.py 认证、权限与审计功能。"""

from __future__ import annotations

import pytest

from zhunxun.auth import AuthError, AuthManager
from zhunxun.storage import Database


@pytest.fixture
def db():
    """内存数据库。"""
    return Database(":memory:")


@pytest.fixture
def auth_manager(db):
    """认证管理器（会自动创建默认管理员）。"""
    return AuthManager(db)


@pytest.fixture
def admin_token(auth_manager):
    """默认管理员登录后的 token。"""
    return auth_manager.authenticate("admin", "admin123")


@pytest.fixture
def operator_token(auth_manager, admin_token):
    """一个已登录的值班员 token。"""
    auth_manager.create_user(
        "operator1", "Operator123", role="operator", token=admin_token
    )
    return auth_manager.authenticate("operator1", "Operator123")


def test_default_admin_created(auth_manager, db):
    """测试默认管理员账号创建。"""
    admin = db.get_user_by_name("admin")
    assert admin is not None
    assert admin["role"] == "admin"
    assert admin["status"] == "active"


def test_create_user(auth_manager, admin_token, db):
    """管理员可以创建用户。"""
    user_id = auth_manager.create_user(
        "test_user", "password123", role="operator", token=admin_token
    )
    assert user_id > 0
    assert db.get_user(user_id)["role"] == "operator"


def test_create_user_requires_admin(auth_manager, operator_token, db):
    """值班员创建用户被拒，并写入 permission_denied 审计。"""
    with pytest.raises(AuthError, match="权限不足"):
        auth_manager.create_user("hacker", "Hacker123", token=operator_token)
    with pytest.raises(AuthError, match="缺少登录凭证"):
        auth_manager.create_user("hacker2", "Hacker123")
    denied = [a for a in db.list_audit() if a["action"] == "permission_denied"]
    assert denied and denied[0]["target"] == "user_create"


def test_authenticate_success(auth_manager, admin_token):
    """测试认证成功。"""
    auth_manager.create_user("user1", "Passw0rd1", token=admin_token)
    token = auth_manager.authenticate("user1", "Passw0rd1")
    assert token is not None
    assert len(token) > 20


def test_authenticate_wrong_password(auth_manager, admin_token, db):
    """测试密码错误，并记录登录失败审计。"""
    auth_manager.create_user("user2", "Correct123", token=admin_token)
    with pytest.raises(AuthError, match="用户名或密码错误"):
        auth_manager.authenticate("user2", "wrong")
    assert any(a["action"] == "login_failed" for a in db.list_audit())


def test_authenticate_disabled_user(auth_manager, admin_token):
    """测试停用账号无法登录。"""
    user_id = auth_manager.create_user("user3", "Passw0rd3", token=admin_token)
    auth_manager.set_user_status(user_id, "disabled", token=admin_token)
    with pytest.raises(AuthError, match="账号已被停用"):
        auth_manager.authenticate("user3", "Passw0rd3")


def test_session_management(auth_manager, admin_token):
    """测试会话管理。"""
    auth_manager.create_user("user4", "Passw0rd4", token=admin_token)
    token = auth_manager.authenticate("user4", "Passw0rd4")

    session = auth_manager.get_session(token)
    assert session.username == "user4"
    assert session.role == "operator"

    auth_manager.logout(token)
    with pytest.raises(AuthError, match="会话不存在"):
        auth_manager.get_session(token)


def test_change_password(auth_manager, admin_token):
    """测试修改密码。"""
    user_id = auth_manager.create_user("user5", "OldPass123", token=admin_token)
    user_token = auth_manager.authenticate("user5", "OldPass123")
    auth_manager.change_password(user_id, "OldPass123", "NewPass123", token=user_token)

    with pytest.raises(AuthError):
        auth_manager.authenticate("user5", "OldPass123")

    token = auth_manager.authenticate("user5", "NewPass123")
    assert token is not None


def test_change_password_only_self(auth_manager, admin_token):
    """管理员 token 也不能改别人的密码，避免借身份操作。"""
    user_id = auth_manager.create_user("user9", "UserPass123", token=admin_token)
    with pytest.raises(AuthError, match="只能修改自己的密码"):
        auth_manager.change_password(user_id, "UserPass123", "OtherPass123", token=admin_token)


def test_weak_password_rejected(auth_manager, admin_token):
    """弱口令（过短 / 纯数字 / 与用户名相同）被拒绝。"""
    for password in ("short1", "12345678", "weakuser"):
        with pytest.raises(AuthError):
            auth_manager.create_user("weakuser", password, token=admin_token)


def test_list_users_requires_admin(auth_manager, admin_token, operator_token):
    """用户列表仅管理员可看。"""
    users = auth_manager.list_users(token=admin_token)
    assert len(users) >= 1  # 至少有默认管理员
    assert all("username" in u for u in users)
    assert all("pwd_hash" not in u for u in users)  # 不返回密码

    with pytest.raises(AuthError, match="权限不足"):
        auth_manager.list_users(token=operator_token)


def test_set_user_status(auth_manager, admin_token, db):
    """测试停用/启用用户。"""
    user_id = auth_manager.create_user("user6", "Passw0rd6", token=admin_token)
    auth_manager.set_user_status(user_id, "disabled", token=admin_token)
    assert db.get_user(user_id)["status"] == "disabled"
    auth_manager.set_user_status(user_id, "active", token=admin_token)
    assert db.get_user(user_id)["status"] == "active"


def test_operator_cannot_get_users(auth_manager, operator_token):
    """值班员不能查看用户列表（服务层拦截）。"""
    with pytest.raises(AuthError, match="权限不足"):
        auth_manager.list_users(token=operator_token)


def test_register_creates_operator_and_can_login(auth_manager, db):
    """自助注册只得到值班员，能直接登录，并写 user_register 审计。"""
    user_id = auth_manager.register("新值班员_01", "Duty2026a", "Duty2026a")
    user = db.get_user(user_id)
    assert user["role"] == "operator"
    assert user["status"] == "active"
    token = auth_manager.authenticate("新值班员_01", "Duty2026a")
    assert not auth_manager.get_session(token).is_admin()
    row = db.conn.execute(
        "SELECT target, detail FROM audit_logs WHERE action = 'user_register'").fetchone()
    assert row["target"] == "新值班员_01"
    assert row["detail"] == "role=operator"


@pytest.mark.parametrize(
    ("username", "password", "confirm", "message"),
    [
        ("", "Duty2026a", "Duty2026a", "不能为空"),
        ("x" * 33, "Duty2026a", "Duty2026a", "不超过"),
        ("bad name", "Duty2026a", "Duty2026a", "只能包含"),
        ("duty02", "Duty2026a", "Duty2026b", "不一致"),
        ("duty02", "short1", "short1", "至少"),
        ("duty02", "12345678", "12345678", "字母和数字"),
        ("admin", "Admin2026", "Admin2026", "已存在"),
        ("Admin", "Admin2026", "Admin2026", "已存在"),
        ("ADMIN", "Admin2026", "Admin2026", "已存在"),
        (".hidden", "Duty2026a", "Duty2026a", "不能以点或横杠开头"),
        ("-admin", "Duty2026a", "Duty2026a", "不能以点或横杠开头"),
        ("ｇｕｏ", "Duty2026a", "Duty2026a", "只能包含"),
    ],
)
def test_register_rejects_invalid_input(auth_manager, db, username, password, confirm, message):
    """注册时用户名格式、两次密码、密码强度、重名都会被拦下，且不会多出用户。"""
    before = db.count("users")
    with pytest.raises(AuthError, match=message):
        auth_manager.register(username, password, confirm)
    assert db.count("users") == before


def test_must_change_password_only_for_admin_with_default(auth_manager, admin_token,
                                                          operator_token):
    """只有仍用 admin123 的 admin 需要强制改密；改完后不再要求，提示也消失。"""
    assert auth_manager.must_change_password(admin_token)
    assert not auth_manager.must_change_password(operator_token)
    admin_id = auth_manager.get_session(admin_token).user_id
    auth_manager.change_password(admin_id, "admin123", "NewAdmin2026", token=admin_token)
    assert not auth_manager.must_change_password(admin_token)
    assert not auth_manager.is_default_admin_password()


@pytest.mark.parametrize("username", ["zhang.san", "guo-xinhan", "duty_01", "郭欣翰", "a"])
def test_register_accepts_common_username_styles(auth_manager, username):
    """常见写法（点、横杠、下划线、中文、单字符）都能注册。"""
    auth_manager.register(username, "Duty2026a", "Duty2026a")
    assert auth_manager.authenticate(username, "Duty2026a")


def test_admin_create_user_also_checks_case_insensitive_duplicate(auth_manager, admin_token):
    """管理员建号同样不区分大小写查重。"""
    auth_manager.create_user("Zhang.San", "Passw0rd1", token=admin_token)
    with pytest.raises(AuthError, match="已存在"):
        auth_manager.create_user("zhang.san", "Passw0rd2", token=admin_token)


def _denied_count(db) -> int:
    return db.conn.execute(
        "SELECT COUNT(*) FROM audit_logs WHERE action = 'permission_denied'").fetchone()[0]


def test_delete_video_admin_only_and_audited(auth_manager, admin_token, operator_token, db):
    """删除视频走服务层：值班员被拒且留审计，管理员可删且级联清掉事件。"""
    vid = db.insert_video("D:/videos/a.mp4", fps=25, width=1280, height=720, duration=60)
    before = _denied_count(db)
    with pytest.raises(AuthError, match="权限不足"):
        auth_manager.delete_video(vid, token=operator_token)
    assert db.get_video(vid) is not None
    assert _denied_count(db) == before + 1

    auth_manager.delete_video(vid, token=admin_token)
    assert db.get_video(vid) is None
    row = db.conn.execute(
        "SELECT target FROM audit_logs WHERE action = 'video_delete'").fetchone()
    assert row["target"] == f"video:{vid}"

    with pytest.raises(AuthError, match="不存在"):
        auth_manager.delete_video(vid, token=admin_token)


def test_delete_video_and_audit_are_atomic(tmp_path):
    """审计写不进去时，视频也不能被删掉（同一事务回滚）。"""
    db = Database(tmp_path / "atomic.db")
    try:
        auth = AuthManager(db)
        token = auth.authenticate("admin", "admin123")
        vid = db.insert_video("D:/videos/b.mp4", fps=25, width=1280, height=720, duration=60)
        # 让 audit_logs 的插入失败：用触发器模拟磁盘满之类的写入错误。
        db.conn.execute(
            "CREATE TRIGGER fail_audit BEFORE INSERT ON audit_logs "
            "WHEN NEW.action = 'video_delete' BEGIN SELECT RAISE(ABORT, 'audit write failed'); END")
        with pytest.raises(Exception, match="audit write failed"):
            auth.delete_video(vid, token=token)
        assert db.get_video(vid) is not None
    finally:
        db.close()
