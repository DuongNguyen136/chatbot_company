"""Identity and document ACL checks. ACL is enforced before and after search."""

from dataclasses import dataclass
from typing import Any

from db import connection


@dataclass(frozen=True)
class Identity:
    subject: str
    email: str
    name: str
    user_id: int
    is_admin: bool
    group_ids: tuple[int, ...]
    auth_method: str = "oidc"
    credential_version: str = ""


def _identity_predicate(identity: Identity) -> tuple[str, tuple]:
    if identity.auth_method == "local":
        return (
            "id=%s AND lower(btrim(email))=%s AND password_hash IS NOT NULL",
            (identity.user_id, identity.email),
        )
    return (
        "id=%s AND oidc_subject=%s",
        (identity.user_id, identity.subject),
    )


def current_identity(identity: Identity) -> Identity | None:
    predicate, values = _identity_predicate(identity)
    with connection() as conn:
        row = conn.execute(
            f"""SELECT id,email,display_name,is_admin,password_changed_at
                FROM app_user
                WHERE {predicate}""",
            values,
        ).fetchone()
        if not row:
            return None
        groups = conn.execute(
            "SELECT group_id FROM user_group_member WHERE user_id=%s",
            (row["id"],),
        ).fetchall()
    return Identity(
        identity.subject,
        row["email"],
        row["display_name"] or row["email"],
        row["id"],
        row["is_admin"],
        tuple(item["group_id"] for item in groups),
        identity.auth_method,
        (
            row["password_changed_at"].isoformat()
            if row["password_changed_at"]
            else ""
        ),
    )


def upsert_identity(claims: dict[str, Any]) -> Identity:
    subject = str(claims.get("sub", "")).strip()
    email = str(claims.get("email", "")).strip().lower()
    name = str(claims.get("name") or email).strip()
    if not subject or not email:
        raise ValueError("OIDC claims thiếu sub hoặc email.")
    with connection() as conn, conn.transaction():
        user = conn.execute(
            """INSERT INTO app_user(oidc_subject,email,display_name)
               VALUES (%s,%s,%s)
               ON CONFLICT (oidc_subject) DO UPDATE SET
                 email=EXCLUDED.email, display_name=EXCLUDED.display_name
               RETURNING id,is_admin""",
            (subject, email, name),
        ).fetchone()
        groups = conn.execute(
            "SELECT group_id FROM user_group_member WHERE user_id=%s",
            (user["id"],),
        ).fetchall()
    return Identity(
        subject, email, name, user["id"], user["is_admin"],
        tuple(row["group_id"] for row in groups),
    )


def allowed_document_ids(identity: Identity) -> set[str]:
    predicate, values = _identity_predicate(identity)
    with connection() as conn:
        current_user = conn.execute(
            f"SELECT is_admin FROM app_user WHERE {predicate}",
            values,
        ).fetchone()
        if not current_user:
            return set()
        if current_user["is_admin"]:
            rows = conn.execute(
                "SELECT id::text AS id FROM document WHERE active_version_id IS NOT NULL"
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT DISTINCT d.id::text AS id FROM document d
                   JOIN document_acl a ON a.document_id=d.id
                   JOIN user_group_member m ON m.group_id=a.group_id
                   WHERE d.active_version_id IS NOT NULL
                     AND m.user_id=%s""",
                (identity.user_id,),
            ).fetchall()
    return {row["id"] for row in rows}
