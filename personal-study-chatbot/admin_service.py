"""Admin operations with a fresh authority check on every call."""

import hashlib
import json
import uuid
from pathlib import Path

from psycopg.errors import UniqueViolation

from access_control import Identity
from catalog import require_admin
from db import connection
from ingest_worker import enqueue_file
from local_auth import hash_password


def list_groups(identity: Identity) -> list[dict]:
    require_admin(identity)
    with connection() as conn:
        return conn.execute("SELECT id,slug,name FROM user_group ORDER BY name").fetchall()


def create_group(identity: Identity, slug: str, name: str) -> None:
    require_admin(identity)
    with connection() as conn, conn.transaction():
        conn.execute(
            """INSERT INTO user_group(slug,name) VALUES (%s,%s)
               ON CONFLICT(slug) DO UPDATE SET name=EXCLUDED.name""",
            (slug.strip(), name.strip()),
        )


def list_users(identity: Identity) -> list[dict]:
    require_admin(identity)
    with connection() as conn:
        return conn.execute(
            """SELECT u.id,u.email,u.display_name,u.is_admin,
               (u.password_hash IS NOT NULL) AS has_local_password,
               COALESCE(array_agg(m.group_id) FILTER
               (WHERE m.group_id IS NOT NULL),'{}') AS group_ids
               FROM app_user u LEFT JOIN user_group_member m ON m.user_id=u.id
               GROUP BY u.id ORDER BY u.email"""
        ).fetchall()


def set_user_access(
    identity: Identity, user_id: int, group_ids: list[int], is_admin: bool
) -> None:
    require_admin(identity)
    if user_id == identity.user_id and not is_admin:
        raise ValueError("Không thể tự thu hồi quyền admin của phiên hiện tại.")
    with connection() as conn, conn.transaction():
        conn.execute("UPDATE app_user SET is_admin=%s WHERE id=%s", (is_admin, user_id))
        conn.execute("DELETE FROM user_group_member WHERE user_id=%s", (user_id,))
        conn.cursor().executemany(
            "INSERT INTO user_group_member(user_id,group_id) VALUES (%s,%s)",
            [(user_id, group_id) for group_id in group_ids],
        )


def reset_local_password(
    identity: Identity, user_id: int, new_password: str
) -> None:
    """Replace a local password after a fresh administrator authority check."""
    require_admin(identity)
    password_hash = hash_password(new_password)
    with connection() as conn, conn.transaction():
        row = conn.execute(
            """UPDATE app_user
               SET password_hash=%s,password_changed_at=now()
               WHERE id=%s AND password_hash IS NOT NULL
               RETURNING email""",
            (password_hash, user_id),
        ).fetchone()
        if not row:
            raise ValueError("Không tìm thấy tài khoản cục bộ.")
        conn.execute(
            """DELETE FROM local_login_attempt
               WHERE email_normalized=lower(btrim(%s))""",
            (row["email"],),
        )


def queue_upload(
    identity: Identity,
    path: Path,
    group_ids: list[int],
    source_name: str,
    logical_source_key: str,
) -> bool:
    require_admin(identity)
    return enqueue_file(path, group_ids, source_name, logical_source_key)


def queue_catalog_item(
    identity: Identity, kind: str, title: str, body: str, group_ids: list[int],
    item_id: int | None = None,
) -> bool:
    require_admin(identity)
    if kind not in {"faq", "sop"}:
        raise ValueError("Catalog type không hợp lệ.")
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    try:
        with connection() as conn, conn.transaction():
            table = "faq" if kind == "faq" else "sop"
            title_column = "question" if kind == "faq" else "title"
            if item_id is None:
                row = conn.execute(
                    f"INSERT INTO {table}({title_column},body,active) VALUES (%s,%s,FALSE) RETURNING id"
                    if kind == "sop" else
                    "INSERT INTO faq(question,answer,active) VALUES (%s,%s,FALSE) RETURNING id",
                    (title.strip(), body.strip()),
                ).fetchone()
                item_id = row["id"]
            payload = {
                "catalog_id": item_id, "title": title.strip(),
                "body": body.strip(), "group_ids": group_ids,
            }
            conn.execute(
                """INSERT INTO ingest_job
                   (id,source_key,content_hash,status,job_type,payload)
                   VALUES (%s,%s,%s,'queued',%s,%s::jsonb)""",
                (
                    uuid.uuid4(), f"catalog:{kind}:{item_id}", digest, kind,
                    json.dumps(payload, ensure_ascii=False),
                ),
            )
        return True
    except UniqueViolation:
        return False


def list_feedback(identity: Identity, limit: int = 100) -> list[dict]:
    require_admin(identity)
    with connection() as conn:
        return conn.execute(
            """SELECT f.id,u.email,f.question,f.rating,f.comment,f.created_at
               FROM feedback f LEFT JOIN app_user u ON u.id=f.user_id
               ORDER BY f.created_at DESC LIMIT %s""",
            (limit,),
        ).fetchall()
