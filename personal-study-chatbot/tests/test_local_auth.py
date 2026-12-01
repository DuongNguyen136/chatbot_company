"""Local auth integration tests; requires a disposable database ending _test."""

import uuid

from argon2 import Type, extract_parameters
import pytest

from access_control import allowed_document_ids
from admin_service import reset_local_password, set_user_access
from bootstrap_admin import grant_admin_by_email
from db import connection, migrate
from local_auth import (
    AuthenticationError,
    GENERIC_LOGIN_ERROR,
    PASSWORD_HASHER,
    RegistrationError,
    authenticate_local,
    change_password,
    register_local_account,
)


@pytest.fixture(scope="module", autouse=True)
def disposable_database():
    with connection() as conn:
        name = conn.execute("SELECT current_database() AS name").fetchone()["name"]
    if not name.endswith("_test"):
        pytest.skip("DATABASE_URL must point to a disposable *_test database")
    migrate()
    migrate()
    with connection() as conn, conn.transaction():
        conn.execute(
            """TRUNCATE local_login_attempt,feedback,faq,sop,ingest_job,chunk,
               document_acl,document_version,document,user_group_member,
               user_group,app_user RESTART IDENTITY CASCADE"""
        )


def test_argon2id_cost_floor():
    parameters = extract_parameters(
        PASSWORD_HASHER.hash("This is a test password 123")
    )
    assert parameters.type is Type.ID
    assert parameters.memory_cost >= 19_456
    assert parameters.time_cost >= 2
    assert parameters.parallelism >= 1


def test_registration_normalizes_email_and_grants_nothing():
    identity = register_local_account(
        "  New.User@Example.COM ", "a long unique password", "New User"
    )
    assert identity.email == "new.user@example.com"
    assert identity.is_admin is False
    assert identity.group_ids == ()
    assert identity.auth_method == "local"
    with connection() as conn:
        row = conn.execute(
            """SELECT u.is_admin,u.password_hash,count(m.group_id) AS group_count
               FROM app_user u LEFT JOIN user_group_member m ON m.user_id=u.id
               WHERE u.id=%s GROUP BY u.id""",
            (identity.user_id,),
        ).fetchone()
    assert row["is_admin"] is False
    assert row["group_count"] == 0
    assert row["password_hash"].startswith("$argon2id$")
    with pytest.raises(RegistrationError, match="đã được đăng ký"):
        register_local_account(
            "NEW.USER@example.com", "another unique password", "Duplicate"
        )


def test_failed_login_is_generic_and_locks_per_normalized_email():
    identity = register_local_account(
        "lockout@example.com", "correct horse battery", "Lock Test"
    )
    for _ in range(5):
        with pytest.raises(AuthenticationError) as captured:
            authenticate_local(identity.email, "wrong password value")
        assert str(captured.value) == GENERIC_LOGIN_ERROR
    with pytest.raises(AuthenticationError) as captured:
        authenticate_local(identity.email, "correct horse battery")
    assert str(captured.value) == GENERIC_LOGIN_ERROR
    with pytest.raises(AuthenticationError) as unknown:
        authenticate_local("missing@example.com", "wrong password value")
    assert str(unknown.value) == GENERIC_LOGIN_ERROR
    with connection() as conn:
        row = conn.execute(
            """SELECT failed_count,locked_until > now() AS locked
               FROM local_login_attempt WHERE email_normalized=%s""",
            (identity.email,),
        ).fetchone()
    assert row == {"failed_count": 5, "locked": True}


def test_local_member_uses_live_acl_and_password_change():
    identity = register_local_account(
        "member.local@example.com", "member password long", "Local Member"
    )
    with connection() as conn, conn.transaction():
        group_id = conn.execute(
            "INSERT INTO user_group(slug,name) VALUES ('local-members','Local Members') RETURNING id"
        ).fetchone()["id"]
        conn.execute(
            "INSERT INTO user_group_member(user_id,group_id) VALUES (%s,%s)",
            (identity.user_id, group_id),
        )
        document_id, version_id = uuid.uuid4(), uuid.uuid4()
        conn.execute(
            """INSERT INTO document(id,source_key,title,mime_type)
               VALUES (%s,'local-auth-doc','Local auth doc','text/plain')""",
            (document_id,),
        )
        conn.execute(
            """INSERT INTO document_version
               (id,document_id,content_hash,version_no,status)
               VALUES (%s,%s,'local-auth-hash',1,'active')""",
            (version_id, document_id),
        )
        conn.execute(
            "UPDATE document SET active_version_id=%s WHERE id=%s",
            (version_id, document_id),
        )
        conn.execute(
            "INSERT INTO document_acl(document_id,group_id) VALUES (%s,%s)",
            (document_id, group_id),
        )
    logged_in = authenticate_local(identity.email, "member password long")
    assert allowed_document_ids(logged_in) == {str(document_id)}
    change_password(logged_in, "member password long", "replacement password long")
    with pytest.raises(AuthenticationError):
        authenticate_local(identity.email, "member password long")
    assert authenticate_local(
        identity.email, "replacement password long"
    ).user_id == identity.user_id


def test_bootstrap_by_email_then_admin_grant_and_password_reset():
    admin = register_local_account(
        "bootstrap@example.com", "bootstrap password long", "Bootstrap"
    )
    member = register_local_account(
        "managed@example.com", "managed password long", "Managed"
    )
    with pytest.raises(SystemExit, match="Từ chối cấp admin"):
        grant_admin_by_email(admin.email)
    grant_admin_by_email(
        "  BOOTSTRAP@example.com ", confirmed_verified_owner=True
    )
    with connection() as conn, conn.transaction():
        group_id = conn.execute(
            "INSERT INTO user_group(slug,name) VALUES ('managed','Managed') RETURNING id"
        ).fetchone()["id"]
    set_user_access(admin, member.user_id, [group_id], False)
    reset_local_password(admin, member.user_id, "admin reset password long")
    with connection() as conn:
        row = conn.execute(
            """SELECT u.is_admin,array_agg(m.group_id) AS group_ids
               FROM app_user u JOIN user_group_member m ON m.user_id=u.id
               WHERE u.id=%s GROUP BY u.id""",
            (member.user_id,),
        ).fetchone()
    assert row["is_admin"] is False
    assert row["group_ids"] == [group_id]
    with pytest.raises(AuthenticationError):
        authenticate_local(member.email, "managed password long")
    assert authenticate_local(
        member.email, "admin reset password long"
    ).user_id == member.user_id
