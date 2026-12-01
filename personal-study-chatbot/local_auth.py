"""Database-backed local account registration and password authentication."""

from __future__ import annotations

from datetime import timedelta
import hashlib
import re

from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from psycopg.errors import UniqueViolation

from access_control import Identity
from db import connection


MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 128
MAX_FAILED_ATTEMPTS = 5
ATTEMPT_WINDOW = timedelta(minutes=15)
LOCKOUT_DURATION = timedelta(minutes=15)
GENERIC_LOGIN_ERROR = "Email hoặc mật khẩu không đúng."

# RFC 9106's memory-constrained Argon2id baseline (19 MiB, 2 iterations).
PASSWORD_HASHER = PasswordHasher(
    time_cost=2,
    memory_cost=19_456,
    parallelism=1,
    hash_len=32,
    salt_len=16,
    type=Type.ID,
)
_DUMMY_HASH = PASSWORD_HASHER.hash("not-a-real-account-password")
_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_COMMON_PASSWORDS = {
    "123456789012",
    "password1234",
    "qwerty123456",
    "studychatbot",
}


class RegistrationError(ValueError):
    """A registration field is invalid or the normalized email is taken."""


class AuthenticationError(ValueError):
    """Authentication failed; the public message is intentionally generic."""


class PasswordPolicyError(ValueError):
    """A password does not satisfy the local password policy."""


def normalize_email(email: str) -> str:
    normalized = str(email or "").strip().lower()
    if len(normalized) > 254 or not _EMAIL_PATTERN.fullmatch(normalized):
        raise RegistrationError("Email không hợp lệ.")
    return normalized


def validate_password(password: str) -> None:
    if not isinstance(password, str):
        raise PasswordPolicyError("Mật khẩu không hợp lệ.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            f"Mật khẩu phải có ít nhất {MIN_PASSWORD_LENGTH} ký tự."
        )
    if len(password) > MAX_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            f"Mật khẩu không được quá {MAX_PASSWORD_LENGTH} ký tự."
        )
    if password.lower() in _COMMON_PASSWORDS:
        raise PasswordPolicyError("Mật khẩu này quá phổ biến.")


def hash_password(password: str) -> str:
    validate_password(password)
    return PASSWORD_HASHER.hash(password)


def _identity(row: dict) -> Identity:
    return Identity(
        subject=f"local:{row['id']}",
        email=row["email"],
        name=row["display_name"] or row["email"],
        user_id=row["id"],
        is_admin=row["is_admin"],
        group_ids=tuple(row.get("group_ids") or ()),
        auth_method="local",
        credential_version=(
            row["password_changed_at"].isoformat()
            if row.get("password_changed_at")
            else ""
        ),
    )


def register_local_account(
    email: str, password: str, display_name: str = ""
) -> Identity:
    normalized = normalize_email(email)
    clean_name = str(display_name or "").strip()
    if len(clean_name) > 120:
        raise RegistrationError("Tên hiển thị không được quá 120 ký tự.")
    if not clean_name:
        clean_name = normalized.split("@", 1)[0]
    password_hash = hash_password(password)
    try:
        with connection() as conn, conn.transaction():
            row = conn.execute(
                """INSERT INTO app_user
                   (oidc_subject,email,display_name,is_admin,password_hash,
                    password_changed_at)
                   VALUES (NULL,%s,%s,FALSE,%s,now())
                   RETURNING id,email,display_name,is_admin,password_changed_at""",
                (normalized, clean_name, password_hash),
            ).fetchone()
    except UniqueViolation as error:
        raise RegistrationError("Email này đã được đăng ký.") from error
    # Registration never grants a group or administrator capability.
    row["group_ids"] = ()
    return _identity(row)


def _attempt_key(email: str) -> tuple[str, str | None]:
    try:
        normalized = normalize_email(email)
        return normalized, normalized
    except RegistrationError:
        digest = hashlib.sha256(str(email or "").encode("utf-8")).hexdigest()
        return f"invalid:{digest}", None


def _password_matches(password_hash: str, password: str) -> bool:
    try:
        return PASSWORD_HASHER.verify(password_hash, password)
    except (InvalidHashError, VerificationError, VerifyMismatchError):
        return False


def authenticate_local(email: str, password: str) -> Identity:
    attempt_key, normalized = _attempt_key(email)
    supplied_password = password if isinstance(password, str) else ""
    with connection() as conn, conn.transaction():
        conn.execute(
            """INSERT INTO local_login_attempt(email_normalized)
               VALUES (%s) ON CONFLICT (email_normalized) DO NOTHING""",
            (attempt_key,),
        )
        attempt = conn.execute(
            """SELECT failed_count,window_started_at,locked_until,
                      now() AS database_now
               FROM local_login_attempt
               WHERE email_normalized=%s FOR UPDATE""",
            (attempt_key,),
        ).fetchone()
        now = attempt["database_now"]
        if attempt["locked_until"] and attempt["locked_until"] > now:
            _password_matches(_DUMMY_HASH, supplied_password)
            raise AuthenticationError(GENERIC_LOGIN_ERROR)

        user = None
        if normalized:
            user = conn.execute(
                """SELECT id,email,display_name,is_admin,password_hash,
                          password_changed_at
                   FROM app_user
                   WHERE lower(btrim(email))=%s AND password_hash IS NOT NULL
                   FOR UPDATE""",
                (normalized,),
            ).fetchone()
        password_hash = user["password_hash"] if user else _DUMMY_HASH
        if _password_matches(password_hash, supplied_password):
            conn.execute(
                "DELETE FROM local_login_attempt WHERE email_normalized=%s",
                (attempt_key,),
            )
            if PASSWORD_HASHER.check_needs_rehash(password_hash):
                refreshed = PASSWORD_HASHER.hash(supplied_password)
                refreshed_row = conn.execute(
                    """UPDATE app_user
                       SET password_hash=%s,password_changed_at=now()
                       WHERE id=%s RETURNING password_changed_at""",
                    (refreshed, user["id"]),
                ).fetchone()
                user["password_changed_at"] = refreshed_row["password_changed_at"]
            groups = conn.execute(
                "SELECT group_id FROM user_group_member WHERE user_id=%s",
                (user["id"],),
            ).fetchall()
            user["group_ids"] = tuple(row["group_id"] for row in groups)
            return _identity(user)

        window_expired = attempt["window_started_at"] <= now - ATTEMPT_WINDOW
        failed_count = 1 if window_expired else attempt["failed_count"] + 1
        locked_until = (
            now + LOCKOUT_DURATION
            if failed_count >= MAX_FAILED_ATTEMPTS
            else None
        )
        conn.execute(
            """UPDATE local_login_attempt
               SET failed_count=%s,
                   window_started_at=CASE WHEN %s THEN %s ELSE window_started_at END,
                   locked_until=%s,updated_at=%s
               WHERE email_normalized=%s""",
            (
                failed_count,
                window_expired,
                now,
                locked_until,
                now,
                attempt_key,
            ),
        )
    raise AuthenticationError(GENERIC_LOGIN_ERROR)


def update_profile(identity: Identity, display_name: str) -> Identity:
    clean_name = str(display_name or "").strip()
    if not clean_name or len(clean_name) > 120:
        raise RegistrationError("Tên hiển thị phải từ 1 đến 120 ký tự.")
    with connection() as conn, conn.transaction():
        row = conn.execute(
            """UPDATE app_user SET display_name=%s
               WHERE id=%s AND password_hash IS NOT NULL
               RETURNING id,email,display_name,is_admin,password_changed_at""",
            (clean_name, identity.user_id),
        ).fetchone()
        if not row:
            raise AuthenticationError("Tài khoản không còn khả dụng.")
        groups = conn.execute(
            "SELECT group_id FROM user_group_member WHERE user_id=%s",
            (identity.user_id,),
        ).fetchall()
    row["group_ids"] = tuple(item["group_id"] for item in groups)
    return _identity(row)


def change_password(
    identity: Identity, current_password: str, new_password: str
) -> None:
    new_hash = hash_password(new_password)
    with connection() as conn, conn.transaction():
        row = conn.execute(
            """SELECT password_hash FROM app_user
               WHERE id=%s AND password_hash IS NOT NULL FOR UPDATE""",
            (identity.user_id,),
        ).fetchone()
        if not row or not _password_matches(row["password_hash"], current_password):
            raise AuthenticationError(GENERIC_LOGIN_ERROR)
        conn.execute(
            """UPDATE app_user
               SET password_hash=%s,password_changed_at=now() WHERE id=%s""",
            (new_hash, identity.user_id),
        )
        conn.execute(
            "DELETE FROM local_login_attempt WHERE email_normalized=%s",
            (identity.email,),
        )
