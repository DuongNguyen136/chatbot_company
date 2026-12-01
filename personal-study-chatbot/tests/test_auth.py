import time

import pytest

import auth
from access_control import Identity


class FakeUser:
    is_logged_in = True

    def __init__(self, claims):
        self.claims = claims

    def to_dict(self):
        return dict(self.claims)

    def __bool__(self):
        return True


class StopExecution(Exception):
    pass


def test_expired_oidc_session_logs_out_without_database_upsert(monkeypatch):
    monkeypatch.setattr(auth, "AUTH_MODE", "oidc")
    monkeypatch.setattr(
        auth.st,
        "user",
        FakeUser({
            "sub": "expired",
            "email": "expired@test.local",
            "exp": int(time.time()) - 1,
        }),
    )
    calls = {"logout": 0}
    monkeypatch.setattr(auth.st, "warning", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        auth.st,
        "logout",
        lambda: calls.__setitem__("logout", calls["logout"] + 1),
    )
    monkeypatch.setattr(auth.st, "stop", lambda: (_ for _ in ()).throw(StopExecution()))
    monkeypatch.setattr(
        auth,
        "upsert_identity",
        lambda claims: (_ for _ in ()).throw(AssertionError("DB upsert called")),
    )
    with pytest.raises(StopExecution):
        auth.require_identity()
    assert calls["logout"] == 1


def test_valid_oidc_session_upserts_identity(monkeypatch):
    monkeypatch.setattr(auth, "AUTH_MODE", "oidc")
    claims = {
        "sub": "valid",
        "email": "valid@test.local",
        "name": "Valid User",
        "exp": int(time.time()) + 300,
    }
    monkeypatch.setattr(auth.st, "user", FakeUser(claims))
    sentinel = object()
    captured = {}

    def fake_upsert(value):
        captured.update(value)
        return sentinel

    monkeypatch.setattr(auth, "upsert_identity", fake_upsert)
    assert auth.require_identity() is sentinel
    assert captured == claims


def test_local_session_has_absolute_and_idle_expiry(monkeypatch):
    identity = Identity(
        "local:1", "local@test.local", "Local", 1, False, (), "local", "v1"
    )
    state = {
        auth.LOCAL_SESSION_KEY: {
            "identity": identity,
            "issued_at": 100.0,
            "last_seen": 100.0,
        }
    }
    monkeypatch.setattr(auth.st, "session_state", state)
    monkeypatch.setattr(auth.time, "time", lambda: 100.0 + 8 * 60 * 60 + 1)
    monkeypatch.setattr(
        auth,
        "current_identity",
        lambda value: (_ for _ in ()).throw(AssertionError("DB lookup called")),
    )
    assert auth._local_identity() is None
    assert auth.LOCAL_SESSION_KEY not in state


def test_local_session_invalidates_after_password_version_change(monkeypatch):
    identity = Identity(
        "local:1", "local@test.local", "Local", 1, False, (), "local", "v1"
    )
    changed = Identity(
        "local:1", "local@test.local", "Local", 1, False, (), "local", "v2"
    )
    state = {
        auth.LOCAL_SESSION_KEY: {
            "identity": identity,
            "issued_at": 100.0,
            "last_seen": 100.0,
        }
    }
    monkeypatch.setattr(auth.st, "session_state", state)
    monkeypatch.setattr(auth.time, "time", lambda: 101.0)
    monkeypatch.setattr(auth, "current_identity", lambda value: changed)
    assert auth._local_identity() is None
    assert auth.LOCAL_SESSION_KEY not in state
