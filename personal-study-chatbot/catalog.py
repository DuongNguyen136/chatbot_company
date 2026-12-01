"""FAQ, SOP, feedback and admin-facing metadata operations."""

import json
from typing import Any

from access_control import Identity, _identity_predicate, allowed_document_ids
from db import connection


def search_faq(query: str, identity: Identity, limit: int = 3) -> list[dict]:
    """Search FAQ labels only; answers must be retrieved from active chunks."""
    allowed = allowed_document_ids(identity)
    if not allowed:
        return []
    with connection() as conn:
        return conn.execute(
            """SELECT id,question,document_id::text,
                      similarity(question,%s) AS score
               FROM faq WHERE active
                 AND document_id::text = ANY(%s)
               ORDER BY score DESC LIMIT %s""",
            (query, list(allowed), limit),
        ).fetchall()


def list_sops(identity: Identity) -> list[dict]:
    """List SOP metadata; SOP body is served through document chunks."""
    allowed = allowed_document_ids(identity)
    if not allowed:
        return []
    with connection() as conn:
        return conn.execute(
            """SELECT id,title,document_id::text FROM sop
               WHERE active AND document_id::text = ANY(%s)
               ORDER BY title""",
            (list(allowed),),
        ).fetchall()


def save_feedback(
    identity: Identity,
    question: str,
    answer: str,
    rating: int,
    citations: list[dict[str, Any]],
    comment: str = "",
) -> None:
    with connection() as conn, conn.transaction():
        conn.execute(
            """INSERT INTO feedback
               (user_id,question,answer,rating,comment,citations)
               VALUES (%s,%s,%s,%s,%s,%s::jsonb)""",
            (
                identity.user_id,
                question,
                answer,
                rating,
                comment,
                json.dumps(citations, ensure_ascii=False),
            ),
        )


def require_admin(identity: Identity) -> None:
    predicate, values = _identity_predicate(identity)
    with connection() as conn:
        row = conn.execute(
            f"SELECT is_admin FROM app_user WHERE {predicate}",
            values,
        ).fetchone()
    if not row or not row["is_admin"]:
        raise PermissionError("Chức năng này chỉ dành cho quản trị viên.")


def list_sources(identity: Identity) -> list[dict]:
    allowed = allowed_document_ids(identity)
    if not allowed:
        return []
    with connection() as conn:
        return conn.execute(
            """SELECT d.id::text,d.source_key,d.title,d.confidentiality,
                      v.version_no,v.content_hash,v.created_at,
                      COALESCE(array_agg(a.group_id) FILTER
                        (WHERE a.group_id IS NOT NULL),'{}') AS group_ids
               FROM document d JOIN document_version v
                 ON v.id=d.active_version_id
               LEFT JOIN document_acl a ON a.document_id=d.id
               WHERE d.id::text = ANY(%s)
               GROUP BY d.id,v.id ORDER BY d.title""",
            (list(allowed),),
        ).fetchall()


def get_source_chunks(identity: Identity, document_id: str) -> list[dict]:
    if document_id not in allowed_document_ids(identity):
        raise PermissionError("Bạn không còn quyền xem nguồn này.")
    with connection() as conn:
        rows = conn.execute(
            """SELECT id::text,page,ordinal,content FROM chunk
               WHERE document_id=%s AND active ORDER BY page,ordinal""",
            (document_id,),
        ).fetchall()
    if document_id not in allowed_document_ids(identity):
        raise PermissionError("Quyền truy cập nguồn đã thay đổi.")
    return rows


def list_catalog_items(identity: Identity, kind: str) -> list[dict]:
    require_admin(identity)
    with connection() as conn:
        if kind == "faq":
            return conn.execute(
                """SELECT f.id,f.question AS title,f.answer AS body,
                   COALESCE(array_agg(a.group_id) FILTER
                     (WHERE a.group_id IS NOT NULL),'{}') AS group_ids
                   FROM faq f LEFT JOIN document_acl a ON a.document_id=f.document_id
                   GROUP BY f.id ORDER BY f.id"""
            ).fetchall()
        return conn.execute(
            """SELECT s.id,s.title,s.body,
               COALESCE(array_agg(a.group_id) FILTER
                 (WHERE a.group_id IS NOT NULL),'{}') AS group_ids
               FROM sop s LEFT JOIN document_acl a ON a.document_id=s.document_id
               GROUP BY s.id ORDER BY s.id"""
        ).fetchall()


def replace_document_groups(
    identity: Identity,
    document_id: str,
    group_ids: list[int],
) -> None:
    require_admin(identity)
    with connection() as conn, conn.transaction():
        conn.execute(
            "DELETE FROM document_acl WHERE document_id=%s",
            (document_id,),
        )
        conn.cursor().executemany(
            "INSERT INTO document_acl(document_id,group_id) VALUES (%s,%s)",
            [(document_id, group_id) for group_id in group_ids],
        )
