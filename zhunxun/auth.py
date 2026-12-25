"""用户认证与权限管理。

包含：
- PBKDF2 加盐密码哈希（60 万次迭代、32 字节盐）
- 会话管理（内存会话，8 小时无操作过期）
- 服务层权限校验：用户管理、改密等入口都要求管理员/本人 token
- 审计日志写入：登录失败、越权尝试、规则/账号变更都会留痕

设计口径（对应立项报告 7.2）：权限判断不在界面上，按钮隐藏只是顺手；
真正的拦截在 ``require_admin`` 等入口里，越权尝试也要写一条
``permission_denied`` 审计。
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import sqlite3
from datetime import datetime, timedelta
from functools import wraps
from typing import Any, Callable, TypeVar

from .storage import Database

# 密码哈希参数
PBKDF2_ITERATIONS = 600_000
HASH_ALGORITHM = "sha256"
SALT_LENGTH = 32

# 密码策略
PASSWORD_MIN_LENGTH = 8

# 用户名：1~32 个字符，允许字母、数字、下划线、点、横杠和中文；
# 点和横杠不能打头，避免出现 “.” “-admin” 这类容易看错的名字。
USERNAME_MAX_LENGTH = 32
_USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_\u4e00-\u9fff][A-Za-z0-9_.\-\u4e00-\u9fff]*$")

# 会话过期时间
SESSION_TIMEOUT = timedelta(hours=8)

F = TypeVar("F", bound=Callable[..., Any])


class AuthError(Exception):
    """认证失败或权限不足。"""


def validate_password(password: str, username: str = "") -> None:
    """最小口令策略：至少 8 位、字母 + 数字、不能与用户名相同。

    默认管理员口令 ``admin123`` 满足该策略（8 位、字母 + 数字），
    但登录页会持续提示修改；新增账号必须通过这里校验。
    """

    if not password or len(password) < PASSWORD_MIN_LENGTH:
        raise AuthError(f"密码至少 {PASSWORD_MIN_LENGTH} 位")
    if password.isdigit() or password.isalpha():
        raise AuthError("密码需同时包含字母和数字")
    if username and password.strip().lower() == username.strip().lower():
        raise AuthError("密码不能与用户名相同")


def _clean_username(username: str | None) -> str:
    """去掉首尾空白并校验用户名格式，返回清洗后的用户名。

    Raises:
        AuthError: 为空、超过 32 个字符，或含空格、标点等不允许的字符。
    """
    name = (username or "").strip()
    if not name or len(name) > USERNAME_MAX_LENGTH:
        raise AuthError(f"用户名不能为空且不超过 {USERNAME_MAX_LENGTH} 个字符")
    if not _USERNAME_PATTERN.match(name):
        raise AuthError("用户名只能包含字母、数字、下划线、点、横杠或中文，且不能以点或横杠开头")
    return name


class Session:
    """单个用户会话。"""

    def __init__(self, user_id: int, username: str, role: str) -> None:
        self.user_id = user_id
        self.username = username
        self.role = role
        self.login_time = datetime.now()
        self.last_activity = datetime.now()

    def is_expired(self) -> bool:
        """距离上次操作是否已超过 8 小时（会话过期需重新登录）。"""
        return datetime.now() - self.last_activity > SESSION_TIMEOUT

    def refresh(self) -> None:
        """记录一次操作，重新开始计算过期时间。"""
        self.last_activity = datetime.now()

    def is_admin(self) -> bool:
        """是否为管理员。"""
        return self.role == "admin"

    def is_operator(self) -> bool:
        """是否为值班员。"""
        return self.role == "operator"


class AuthManager:
    """认证与会话管理器。"""

    def __init__(self, db: Database) -> None:
        self.db = db
        self._sessions: dict[str, Session] = {}  # token -> Session
        self._ensure_admin()

    # ------------------------------------------------------------------ #
    # 初始化 / 默认账号
    # ------------------------------------------------------------------ #
    def _ensure_admin(self) -> None:
        """首次运行时创建默认管理员（admin / admin123）。"""
        if self.db.count("users") == 0:
            self.create_user("admin", "admin123", role="admin", _bootstrap=True)

    def is_default_admin_password(self) -> bool:
        """admin 账号是否仍是初始密码（登录页据此显示提示）。"""
        row = self.db.conn.execute(
            "SELECT pwd_hash, salt FROM users WHERE username = 'admin'").fetchone()
        return row is not None and self.verify_password("admin123", row["pwd_hash"], row["salt"])

    def must_change_password(self, token: str) -> bool:
        """当前登录的是否为仍在用初始密码的 admin；是则必须先改密码才能进入主界面。

        初始密码 ``admin123`` 写在登录页提示和 README 里，任何人都知道；开放注册后
        更不能留着它。
        """
        session = self.get_session(token)
        return session.username == "admin" and self.is_default_admin_password()

    # ------------------------------------------------------------------ #
    # 密码
    # ------------------------------------------------------------------ #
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

    # ------------------------------------------------------------------ #
    # 权限校验（服务层入口，越权写审计）
    # ------------------------------------------------------------------ #
    def _audit_denied(self, session: Session, action: str, detail: str) -> None:
        self.db.add_audit(
            "permission_denied",
            user_id=session.user_id,
            target=action,
            detail=detail,
        )

    def require_admin(self, token: str | None, *, action: str = "admin_action") -> Session:
        """要求管理员会话；越权尝试写 ``permission_denied`` 审计后抛错。"""

        if not isinstance(token, str) or not token:
            raise AuthError("缺少登录凭证，请重新登录")
        session = self.get_session(token)
        if not session.is_admin():
            self._audit_denied(session, action, f"role={session.role}, need=admin")
            raise AuthError("权限不足：该操作仅管理员可执行")
        return session

    def require_self(self, token: str | None, user_id: int, *, action: str) -> Session:
        """要求 token 与目标用户一致；管理员也不能借他人身份改密。"""

        if not isinstance(token, str) or not token:
            raise AuthError("缺少登录凭证，请重新登录")
        session = self.get_session(token)
        if session.user_id != user_id:
            self._audit_denied(
                session, action, f"role={session.role}, target_user={user_id}"
            )
            raise AuthError("权限不足：只能修改自己的密码")
        return session

    # ------------------------------------------------------------------ #
    # 账号管理（仅管理员）
    # ------------------------------------------------------------------ #
    def create_user(
        self,
        username: str,
        password: str,
        *,
        role: str = "operator",
        token: str | None = None,
        _bootstrap: bool = False,
    ) -> int:
        """创建用户，返回 user_id。

        ``_bootstrap=True`` 仅供首次创建默认管理员使用，业务入口一律要求
        管理员 token；越权尝试写审计。
        """

        username = _clean_username(username)
        if role not in ("operator", "admin"):
            raise AuthError(f"无效角色: {role}")
        validate_password(password, username)

        actor: Session | None = None
        if not _bootstrap:
            actor = self.require_admin(token, action="user_create")
        return self._insert_user(
            username, password, role,
            audit_action="user_create",
            audit_user_id=actor.user_id if actor else None,
        )

    def register(self, username: str, password: str, password_confirm: str) -> int:
        """登录页自助注册：只能注册“值班员”，返回新用户 ID。

        管理员账号只能由已登录的管理员在“用户管理”里创建，防止任何人
        通过注册拿到管理员权限。注册成功写 ``user_register`` 审计。

        Args:
            username: 用户名，1~32 个字符，字母、数字、下划线、点、横杠或中文，不能以点或横杠开头。
            password: 密码，需满足 :func:`validate_password` 的策略。
            password_confirm: 再次输入的密码，必须与 ``password`` 一致。

        Returns:
            新用户的 ID。

        Raises:
            AuthError: 用户名不合法或已存在、两次密码不一致、密码太弱。
        """
        username = _clean_username(username)
        if password != password_confirm:
            raise AuthError("两次输入的密码不一致")
        validate_password(password, username)
        return self._insert_user(username, password, "operator",
                                 audit_action="user_register", audit_user_id=None)

    def _insert_user(self, username: str, password: str, role: str, *,
                     audit_action: str, audit_user_id: int | None) -> int:
        """写入一条新用户记录并在同一事务里写审计；用户名重复时抛 AuthError。"""
        existing = self.db.find_user_ignore_case(username)
        if existing is not None:
            # 不区分大小写：已有 admin 时不允许再建 Admin / ADMIN，避免冒充。
            raise AuthError(f"用户名已存在: {existing['username']}（不区分大小写）")

        pwd_hash, salt = self.hash_password(password)
        created_at = datetime.now().isoformat(timespec="seconds")
        try:
            with self.db.transaction():
                cur = self.db.conn.execute(
                    """INSERT INTO users (username, pwd_hash, salt, role, status, created_at)
                       VALUES (?, ?, ?, ?, 'active', ?)""",
                    (username, pwd_hash, salt, role, created_at),
                )
                user_id = int(cur.lastrowid)
                self.db.add_audit(audit_action, user_id=audit_user_id, target=username,
                                  detail=f"role={role}")
        except sqlite3.IntegrityError as exc:  # 并发注册同名账号时由唯一约束兜底
            raise AuthError(f"用户名已存在: {username}") from exc
        return user_id

    def authenticate(self, username: str, password: str) -> str:
        """验证用户名密码，成功返回 session token；失败写审计。"""

        row = self.db.conn.execute(
            "SELECT id, username, pwd_hash, salt, role, status FROM users WHERE username = ?",
            (username,),
        ).fetchone()
        if row is None:
            self.db.add_audit("login_failed", target=username)
            raise AuthError("用户名或密码错误")
        if row["status"] != "active":
            self.db.add_audit(
                "login_failed", user_id=row["id"], target=username,
                detail="account_disabled",
            )
            raise AuthError("账号已被停用")
        if not self.verify_password(password, row["pwd_hash"], row["salt"]):
            self.db.add_audit(
                "login_failed", user_id=row["id"], target=username,
                detail="wrong_password",
            )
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
        self,
        user_id: int,
        old_password: str,
        new_password: str,
        *,
        token: str | None = None,
    ) -> None:
        """修改密码：只能改自己的，且新密码要通过策略校验。"""

        session = self.require_self(token, user_id, action="user_change_password")
        row = self.db.conn.execute(
            "SELECT username, pwd_hash, salt FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        if row is None:
            raise AuthError("用户不存在")
        if not self.verify_password(old_password, row["pwd_hash"], row["salt"]):
            raise AuthError("原密码错误")
        validate_password(new_password, row["username"])
        if old_password == new_password:
            raise AuthError("新密码不能与原密码相同")

        new_hash, new_salt = self.hash_password(new_password)
        with self.db.transaction():
            self.db.conn.execute(
                "UPDATE users SET pwd_hash = ?, salt = ? WHERE id = ?",
                (new_hash, new_salt, user_id),
            )
            self.db.add_audit(
                "user_change_password", user_id=session.user_id, target=row["username"]
            )

    def set_user_status(
        self,
        user_id: int,
        status: str,
        *,
        token: str | None = None,
    ) -> None:
        """管理员停用/启用用户；不能停用当前登录账号。"""

        actor = self.require_admin(token, action="user_set_status")
        if status not in ("active", "disabled"):
            raise AuthError(f"无效状态: {status}")
        row = self.db.conn.execute(
            "SELECT username FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        if row is None:
            raise AuthError("用户不存在")
        if user_id == actor.user_id and status == "disabled":
            raise AuthError("不能停用当前登录的账号")
        with self.db.transaction():
            self.db.conn.execute("UPDATE users SET status = ? WHERE id = ?", (status, user_id))
            self.db.add_audit(
                f"user_set_status_{status}",
                user_id=actor.user_id,
                target=row["username"],
            )

    def list_users(self, token: str | None = None) -> list[dict[str, Any]]:
        """列出所有用户（不含密码），仅管理员。"""

        self.require_admin(token, action="user_list")
        rows = self.db.conn.execute(
            "SELECT id, username, role, status, created_at, last_login FROM users ORDER BY id"
        ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------ #
    # 业务数据管理（仅管理员）
    # ------------------------------------------------------------------ #
    def delete_video(self, video_id: int, *, token: str | None = None) -> None:
        """删除一条视频记录及其全部事件、证据记录（原视频文件不动），仅管理员。

        Args:
            video_id: 要删除的视频记录 ID。
            token: 当前登录会话；值班员调用会被拒绝并写 ``permission_denied`` 审计。

        Raises:
            AuthError: 未登录、权限不足或视频不存在。
        """
        actor = self.require_admin(token, action="video_delete")
        row = self.db.get_video(video_id)
        if row is None:
            raise AuthError(f"视频记录不存在: {video_id}")
        self.db.delete_video_audited(video_id, user_id=actor.user_id, detail=str(row["path"]))

    # ------------------------------------------------------------------ #
    # 装饰器（供后续服务层/命令行入口使用）
    # ------------------------------------------------------------------ #
    def require_role(self, *allowed_roles: str) -> Callable[[F], F]:
        """装饰器：要求指定角色，token 通过关键字参数传入。

        例::

            @auth.require_role("admin")
            def delete_something(token: str) -> None:
                ...
        """

        def decorator(func: F) -> F:
            @wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                token = kwargs.get("token")
                if not isinstance(token, str) or not token:
                    raise AuthError("缺少 token 参数")
                session = self.get_session(token)
                if session.role not in allowed_roles:
                    self._audit_denied(
                        session,
                        func.__name__,
                        f"role={session.role}, need={','.join(allowed_roles)}",
                    )
                    raise AuthError(
                        f"权限不足，需要 {allowed_roles}，当前为 {session.role}"
                    )
                return func(*args, **kwargs)

            return wrapper  # type: ignore[return-value]

        return decorator
