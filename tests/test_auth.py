import sqlite3
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
import sys

sys.path.insert(0, str(ROOT / "src"))

from auth import AuthDatabase


@pytest.fixture
def auth():
    with tempfile.TemporaryDirectory() as temporary_directory:
        yield AuthDatabase(Path(temporary_directory) / "auth.db")


def test_developer_bootstrap_does_not_overwrite_existing_credentials(auth):
    assert not auth.has_developer()
    auth.configure_developer("Admin", "a-strong-password")

    assert auth.has_developer()
    assert auth.authenticate("admin", "a-strong-password") == {
        "username": "admin",
        "role": "developer",
    }
    assert auth.authenticate("admin", "wrong-password") is None
    auth.configure_developer("operator", "another-strong-password")
    assert auth.authenticate("admin", "a-strong-password") == {
        "username": "admin",
        "role": "developer",
    }
    assert auth.authenticate("operator", "another-strong-password") is None


def test_developer_can_change_password_and_keep_it_after_restart(auth):
    auth.configure_developer("admin", "a-strong-password")
    with pytest.raises(PermissionError, match="tidak sesuai"):
        auth.change_developer_password(
            "admin", "wrong-password", "new-strong-password"
        )

    auth.change_developer_password(
        "admin", "a-strong-password", "new-strong-password"
    )
    restarted_auth = AuthDatabase(auth.db_path)
    restarted_auth.configure_developer("admin", "a-strong-password")

    assert restarted_auth.authenticate("admin", "a-strong-password") is None
    assert restarted_auth.authenticate("admin", "new-strong-password") == {
        "username": "admin",
        "role": "developer",
    }


def test_browser_session_survives_reload_and_can_be_revoked(auth):
    auth.register_user("alice", "a-strong-password")
    token = auth.create_session("alice")

    assert auth.get_session_user(token) == {"username": "alice", "role": "user"}
    connection = sqlite3.connect(auth.db_path)
    try:
        stored_hashes = {
            row[0]
            for row in connection.execute("SELECT token_hash FROM auth_sessions")
        }
    finally:
        connection.close()
    assert token not in stored_hashes

    restarted_auth = AuthDatabase(auth.db_path)
    assert restarted_auth.get_session_user(token) == {
        "username": "alice",
        "role": "user",
    }
    restarted_auth.revoke_session(token)
    assert restarted_auth.get_session_user(token) is None


def test_password_change_keeps_current_session_and_revokes_others(auth):
    auth.configure_developer("admin", "a-strong-password")
    current_session = auth.create_session("admin")
    other_session = auth.create_session("admin")

    auth.change_developer_password(
        "admin",
        "a-strong-password",
        "new-strong-password",
        keep_session_token=current_session,
    )

    assert auth.get_session_user(current_session) == {
        "username": "admin",
        "role": "developer",
    }
    assert auth.get_session_user(other_session) is None


def test_users_cannot_change_their_password_through_developer_flow(auth):
    auth.register_user("alice", "a-strong-password")
    with pytest.raises(PermissionError, match="tidak ditemukan"):
        auth.change_developer_password(
            "alice", "a-strong-password", "new-strong-password"
        )


def test_users_can_register_and_cannot_create_accounts(auth):
    auth.register_user("Alice", "another-strong-password")

    assert auth.authenticate("ALICE", "another-strong-password") == {
        "username": "alice",
        "role": "user",
    }
    with pytest.raises(PermissionError):
        auth.create_user("Bob", "yet-another-password", "alice")


def test_developer_can_create_user(auth):
    auth.configure_developer("admin", "a-strong-password")
    auth.create_user("Alice", "another-strong-password", "admin")

    assert auth.authenticate("ALICE", "another-strong-password") == {
        "username": "alice",
        "role": "user",
    }
    with pytest.raises(sqlite3.IntegrityError):
        auth.create_user("alice", "different-strong-password", "admin")


def test_password_and_username_validation(auth):
    with pytest.raises(ValueError, match="minimal 12"):
        auth.configure_developer("admin", "short")
    with pytest.raises(ValueError, match="Username"):
        auth.register_user("bad username", "a-strong-password")
