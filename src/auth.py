import hashlib
import hmac
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


@contextmanager
def _connection(db_path):
    conn = sqlite3.connect(db_path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


_PASSWORD_ITERATIONS = 600_000
_DUMMY_SALT = bytes.fromhex("4f8e2a713c9d6b05e1f437a8c0d29b56")
_USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


def _validate_username(username):
    if not isinstance(username, str) or not _USERNAME_PATTERN.fullmatch(username):
        raise ValueError(
            "Username harus 3-32 karakter: huruf, angka, titik, garis bawah, atau tanda hubung."
        )
    return username.lower()


def _validate_password(password):
    if not isinstance(password, str) or len(password) < 12:
        raise ValueError("Password harus memiliki minimal 12 karakter.")
    if len(password) > 128:
        raise ValueError("Password tidak boleh lebih dari 128 karakter.")


def _password_hash(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, _PASSWORD_ITERATIONS
    )


class AuthDatabase:
    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def init_db(self):
        with _connection(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY COLLATE NOCASE,
                    password_salt TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('developer', 'user')),
                    created_by TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS auth_sessions (
                    token_hash TEXT PRIMARY KEY,
                    username TEXT NOT NULL COLLATE NOCASE,
                    created_at TEXT NOT NULL
                )
                """
            )

    def has_developer(self):
        with _connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT 1 FROM users WHERE role = 'developer' LIMIT 1"
            ).fetchone()
        return row is not None

    def configure_developer(self, username, password):
        username = _validate_username(username)
        _validate_password(password)
        with _connection(self.db_path) as conn:
            developer = conn.execute(
                "SELECT username FROM users WHERE role = 'developer' LIMIT 1"
            ).fetchone()
            if developer is None:
                salt = secrets.token_bytes(16)
                password_hash = _password_hash(password, salt)
                conn.execute(
                    """
                    INSERT INTO users
                        (username, password_salt, password_hash, role, created_by, created_at)
                    VALUES (?, ?, ?, 'developer', NULL, ?)
                    """,
                    (
                        username,
                        salt.hex(),
                        password_hash.hex(),
                        datetime.now().astimezone().isoformat(timespec="seconds"),
                    ),
                )
                return username
        return developer[0]

    def create_session(self, username):
        token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with _connection(self.db_path) as conn:
            user = conn.execute(
                "SELECT username FROM users WHERE username = ? COLLATE NOCASE",
                (username,),
            ).fetchone()
            if user is None:
                raise PermissionError("Akun tidak ditemukan.")
            conn.execute(
                """
                INSERT INTO auth_sessions (token_hash, username, created_at)
                VALUES (?, ?, ?)
                """,
                (
                    token_hash,
                    user[0],
                    datetime.now().astimezone().isoformat(timespec="seconds"),
                ),
            )
        return token

    def get_session_user(self, token):
        if not isinstance(token, str) or not token:
            return None
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with _connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT users.username, users.role
                FROM auth_sessions
                JOIN users ON users.username = auth_sessions.username COLLATE NOCASE
                WHERE auth_sessions.token_hash = ?
                """,
                (token_hash,),
            ).fetchone()
        if row is None:
            return None
        return {"username": row[0], "role": row[1]}

    def revoke_session(self, token):
        if token is None:
            return
        if not isinstance(token, str) or not token:
            raise ValueError("Token sesi tidak valid.")
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with _connection(self.db_path) as conn:
            conn.execute(
                "DELETE FROM auth_sessions WHERE token_hash = ?",
                (token_hash,),
            )

    def change_developer_password(
        self, username, current_password, new_password, keep_session_token=None
    ):
        _validate_password(new_password)
        if not isinstance(current_password, str):
            raise PermissionError("Password saat ini tidak sesuai.")
        with _connection(self.db_path) as conn:
            developer = conn.execute(
                """
                SELECT password_salt, password_hash
                FROM users
                WHERE username = ? COLLATE NOCASE AND role = 'developer'
                """,
                (username,),
            ).fetchone()
            if developer is None:
                raise PermissionError("Akun pengembang tidak ditemukan.")
            actual_hash = _password_hash(
                current_password, bytes.fromhex(developer[0])
            )
            if not hmac.compare_digest(actual_hash, bytes.fromhex(developer[1])):
                raise PermissionError("Password saat ini tidak sesuai.")
            salt = secrets.token_bytes(16)
            password_hash = _password_hash(new_password, salt)
            conn.execute(
                """
                UPDATE users
                SET password_salt = ?, password_hash = ?
                WHERE username = ? COLLATE NOCASE AND role = 'developer'
                """,
                (salt.hex(), password_hash.hex(), username),
            )
            if keep_session_token is None:
                conn.execute(
                    "DELETE FROM auth_sessions WHERE username = ? COLLATE NOCASE",
                    (username,),
                )
            else:
                current_session_hash = hashlib.sha256(
                    keep_session_token.encode("utf-8")
                ).hexdigest()
                conn.execute(
                    """
                    DELETE FROM auth_sessions
                    WHERE username = ? COLLATE NOCASE AND token_hash != ?
                    """,
                    (username, current_session_hash),
                )

    def register_user(self, username, password):
        username = _validate_username(username)
        _validate_password(password)
        salt = secrets.token_bytes(16)
        password_hash = _password_hash(password, salt)
        with _connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO users
                    (username, password_salt, password_hash, role, created_by, created_at)
                VALUES (?, ?, ?, 'user', NULL, ?)
                """,
                (
                    username,
                    salt.hex(),
                    password_hash.hex(),
                    datetime.now().astimezone().isoformat(timespec="seconds"),
                ),
            )

    def create_user(self, username, password, created_by):
        username = _validate_username(username)
        _validate_password(password)
        salt = secrets.token_bytes(16)
        password_hash = _password_hash(password, salt)
        with _connection(self.db_path) as conn:
            creator = conn.execute(
                "SELECT role FROM users WHERE username = ? COLLATE NOCASE",
                (created_by,),
            ).fetchone()
            if creator is None or creator[0] != "developer":
                raise PermissionError("Hanya pengembang yang dapat membuat akun user.")
            conn.execute(
                """
                INSERT INTO users
                    (username, password_salt, password_hash, role, created_by, created_at)
                VALUES (?, ?, ?, 'user', ?, ?)
                """,
                (
                    username,
                    salt.hex(),
                    password_hash.hex(),
                    created_by,
                    datetime.now().astimezone().isoformat(timespec="seconds"),
                ),
            )

    def authenticate(self, username, password):
        if not isinstance(username, str) or not isinstance(password, str):
            return None
        with _connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT username, password_salt, password_hash, role
                FROM users WHERE username = ? COLLATE NOCASE
                """,
                (username.strip(),),
            ).fetchone()
        if row is None:
            hmac.compare_digest(_password_hash(password, _DUMMY_SALT), bytes(32))
            return None
        expected = bytes.fromhex(row[2])
        actual = _password_hash(password, bytes.fromhex(row[1]))
        if not hmac.compare_digest(actual, expected):
            return None
        return {"username": row[0], "role": row[3]}

    def list_users(self):
        with _connection(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT username, role, created_by, created_at
                FROM users ORDER BY role, username COLLATE NOCASE
                """
            ).fetchall()
        return [dict(row) for row in rows]
