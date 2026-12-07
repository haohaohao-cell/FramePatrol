"""用户认证与权限管理。

包含：
- PBKDF2 加盐密码哈希
- 会话管理（内存会话，重启丢失）
- 角色装饰器（operator / admin）
- 审计日志写入
"""

from __future__ import annotations

import hashlib
import os
import secrets
from datetime import datetime, timedelta
from functools import wraps
from typing import Any, Callable, TypeVar

from .storage import Database

# 密码哈希参数
PBKDF2_ITERATIONS = 600_000
HASH_ALGORITHM = "sha256"
SALT_LENGTH = 32

# 会话过期时间
SESSION_TIMEOUT = timedelta(hours=8)

F = TypeVar("F", bound=Callable[..., Any])


class AuthError(Exception):
    """认证失败或权限不足。"""


class Session:
    """单个用户会话。"""

    def __init__(self, user_id: int, username: str, role: str) -> None:
        self.user_id = user_id
        self.username = username
        self.role = role
        self.login_time = datetime.now()
        self.last_activity = datetime.now()

    def is_expired(self) -> bool:
        return datetime.now() - self.last_activity > SESSION_TIMEOUT

    def refresh(self) -> None:
        self.last_activity = datetime.now()

    def is_admin(self) -> bool:
        return self.role == "admin"

    def is_operator(self) -> bool:
        return self.role == "operator"


class AuthManager:
    """认证与会话管理器。"""

    def __init__(self, db: Database) -> None:
        self.db = db
        self._sessions: dict[str, Session] = {}  # token -> Session
        self._ensure_admin()

    def _ensure_admin(self) -> None:
        """首次运行时创建默认管理员（admin / admin123）。"""
        if self.db.count("users") == 0:
            self.create_user("admin", "admin123", role="admin")

    def is_default_admin_password(self) -> bool:
        """admin 账号是否仍是初始密码（登录页据此显示提示）。"""
        row = self.db.conn.execute(
            "SELECT pwd_hash, salt FROM users WHERE username = 'admin'").fetchone()
        return row is not None and self.verify_password("admin123", row["pwd_hash"], row["salt"])

    def hash_password(self, password: str, salt: bytes | None = None) -> tuple[str, str]:
        """PBKDF2 加盐哈希，返回 (hex_hash, hex_salt)。"""
        if salt is None:
            salt = os.urandom(SALT_LENGTH)
        pwd_hash = hashlib.pbkdf2_hmac(
            HASH_ALGORITHM,
            password.encode("utf-8"),
            salt,
            PBKDF2_ITERATIONS,
        )
        return pwd_hash.hex(), salt.hex()

    def verify_password(self, password: str, stored_hash: str, stored_salt: str) -> bool:
        """验证密码。"""
        salt = bytes.fromhex(stored_salt)
        computed_hash, _ = self.hash_password(password, salt)
        return secrets.compare_digest(computed_hash, stored_hash)

    def create_user(
        self, username: str, password: str, *, role: str = "operator"
    ) -> int:
        """创建用户，返回 user_id。"""
        if role not in ("operator", "admin"):
            raise AuthError(f"无效角色: {role}")
        pwd_hash, salt = self.hash_password(password)
        created_at = datetime.now().isoformat(timespec="seconds")
        with self.db.transaction():
            cur = self.db.conn.execute(
                """INSERT INTO users (username, pwd_hash, salt, role, status, created_at)
                   VALUES (?, ?, ?, ?, 'active', ?)""",
                (username, pwd_hash, salt, role, created_at),
            )
            user_id = int(cur.lastrowid)
            self.db.add_audit("user_create", target=username, detail=f"role={role}")
        return user_id

    def authenticate(self, username: str, password: str) -> str:
        """验证用户名密码，成功返回 session token。"""
        row = self.db.conn.execute(
            "SELECT id, username, pwd_hash, salt, role, status FROM users WHERE username = ?",
            (username,),
        ).fetchone()
        if row is None:
            raise AuthError("用户名或密码错误")
        if row["status"] != "active":
            raise AuthError(f"账号已被停用")
        if not self.verify_password(password, row["pwd_hash"], row["salt"]):
            raise AuthError("用户名或密码错误")

        # 更新最后登录时间
        last_login = datetime.now().isoformat(timespec="seconds")
        with self.db.transaction():
            self.db.conn.execute(
                "UPDATE users SET last_login = ? WHERE id = ?", (last_login, row["id"])
            )
            self.db.add_audit("user_login", user_id=row["id"], target=username)

        # 创建会话
        token = secrets.token_urlsafe(32)
        session = Session(row["id"], row["username"], row["role"])
        self._sessions[token] = session
        return token

    def get_session(self, token: str) -> Session:
        """获取会话，检查过期。"""
        session = self._sessions.get(token)
        if session is None:
            raise AuthError("会话不存在，请重新登录")
        if session.is_expired():
            del self._sessions[token]
            raise AuthError("会话已过期，请重新登录")
        session.refresh()
        return session

    def logout(self, token: str) -> None:
        """登出。"""
        session = self._sessions.pop(token, None)
        if session:
            self.db.add_audit("user_logout", user_id=session.user_id, target=session.username)

    def change_password(
        self, user_id: int, old_password: str, new_password: str
    ) -> None:
        """修改密码。"""
        row = self.db.conn.execute(
            "SELECT username, pwd_hash, salt FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        if row is None:
            raise AuthError("用户不存在")
        if not self.verify_password(old_password, row["pwd_hash"], row["salt"]):
            raise AuthError("原密码错误")

        new_hash, new_salt = self.hash_password(new_password)
        with self.db.transaction():
            self.db.conn.execute(
                "UPDATE users SET pwd_hash = ?, salt = ? WHERE id = ?",
                (new_hash, new_salt, user_id),
            )
            self.db.add_audit("user_change_password", user_id=user_id, target=row["username"])

    def set_user_status(self, user_id: int, status: str, *, admin_id: int) -> None:
        """管理员停用/启用用户。"""
        if status not in ("active", "disabled"):
            raise AuthError(f"无效状态: {status}")
        row = self.db.conn.execute("SELECT username FROM users WHERE id = ?", (user_id,)).fetchone()
        if row is None:
            raise AuthError("用户不存在")
        with self.db.transaction():
            self.db.conn.execute("UPDATE users SET status = ? WHERE id = ?", (status, user_id))
            self.db.add_audit(
                f"user_set_status_{status}",
                user_id=admin_id,
                target=row["username"],
            )

    def list_users(self) -> list[dict[str, Any]]:
        """列出所有用户（不含密码）。"""
        rows = self.db.conn.execute(
            "SELECT id, username, role, status, created_at, last_login FROM users ORDER BY id"
        ).fetchall()
        return [dict(row) for row in rows]

    def require_role(self, *allowed_roles: str) -> Callable[[F], F]:
        """装饰器：要求指定角色。

        用法::

            @auth_manager.require_role("admin")
            def delete_user(user_id: int) -> None:
                ...
        """
        def decorator(func: F) -> F:
            @wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                # 从参数中提取 token（约定第一个参数或 token= 关键字）
                token = kwargs.get("token") or (args[0] if args else None)
                if not isinstance(token, str):
                    raise AuthError("缺少 token 参数")
                session = self.get_session(token)
                if session.role not in allowed_roles:
                    raise AuthError(f"权限不足，需要 {allowed_roles}，当前为 {session.role}")
                return func(*args, **kwargs)
            return wrapper  # type: ignore[return-value]
        return decorator
