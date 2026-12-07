"""测试 auth.py 认证与权限功能。"""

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
    """认证管理器。"""
    return AuthManager(db)


def test_default_admin_created(auth_manager, db):
    """测试默认管理员账号创建。"""
    admin = db.get_user_by_name("admin")
    assert admin is not None
    assert admin["role"] == "admin"
    assert admin["status"] == "active"


def test_create_user(auth_manager):
    """测试创建用户。"""
    user_id = auth_manager.create_user("test_user", "password123", role="operator")
    assert user_id > 0


def test_authenticate_success(auth_manager):
    """测试认证成功。"""
    auth_manager.create_user("user1", "pass123")
    token = auth_manager.authenticate("user1", "pass123")
    assert token is not None
    assert len(token) > 20


def test_authenticate_wrong_password(auth_manager):
    """测试密码错误。"""
    auth_manager.create_user("user2", "correct")
    with pytest.raises(AuthError, match="用户名或密码错误"):
        auth_manager.authenticate("user2", "wrong")


def test_authenticate_disabled_user(auth_manager, db):
    """测试停用账号。"""
    user_id = auth_manager.create_user("user3", "pass")
    db.conn.execute("UPDATE users SET status = 'disabled' WHERE id = ?", (user_id,))
    db.conn.commit()
    with pytest.raises(AuthError, match="账号已被停用"):
        auth_manager.authenticate("user3", "pass")


def test_session_management(auth_manager):
    """测试会话管理。"""
    auth_manager.create_user("user4", "pass")
    token = auth_manager.authenticate("user4", "pass")
    
    session = auth_manager.get_session(token)
    assert session.username == "user4"
    assert session.role == "operator"
    
    # 登出
    auth_manager.logout(token)
    with pytest.raises(AuthError, match="会话不存在"):
        auth_manager.get_session(token)


def test_change_password(auth_manager):
    """测试修改密码。"""
    user_id = auth_manager.create_user("user5", "old_pass")
    auth_manager.change_password(user_id, "old_pass", "new_pass")
    
    # 旧密码失败
    with pytest.raises(AuthError):
        auth_manager.authenticate("user5", "old_pass")
    
    # 新密码成功
    token = auth_manager.authenticate("user5", "new_pass")
    assert token is not None


def test_list_users(auth_manager):
    """测试用户列表。"""
    users = auth_manager.list_users()
    assert len(users) >= 1  # 至少有默认管理员
    assert all("username" in u for u in users)
    assert all("pwd_hash" not in u for u in users)  # 不返回密码


def test_set_user_status(auth_manager, db):
    """测试停用/启用用户。"""
    user_id = auth_manager.create_user("user6", "pass")
    admin_id = db.get_user_by_name("admin")["id"]
    
    auth_manager.set_user_status(user_id, "disabled", admin_id=admin_id)
    user = db.get_user(user_id)
    assert user["status"] == "disabled"
    
    auth_manager.set_user_status(user_id, "active", admin_id=admin_id)
    user = db.get_user(user_id)
    assert user["status"] == "active"
