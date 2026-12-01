"""ACL-safe reciprocal-rank fusion over PostgreSQL trigram and Chroma."""

from typing import Any

from access_control import Identity, allowed_document_ids
from db import connection
from ollama_client import create_embeddings
from vector_store import get_collection


def _lexical(query: str, allowed: set[str], limit: int) -> list[dict]:
    if not allowed:
        return []
    with connection() as conn:
        return conn.execute(
            """SELECT c.id::text AS id,c.document_id::text,c.content,c.page,
                      d.title AS source,1 - (c.content <-> %s) AS score
               FROM chunk c JOIN document d ON d.id=c.document_id
               WHERE c.active AND c.document_id::text = ANY(%s)
               ORDER BY c.content <-> %s LIMIT %s""",
            (query, list(allowed), query, limit),
        ).fetchall()


def _vector(query: str, allowed: set[str], limit: int) -> list[dict]:
    if not allowed:
        return []
    result = get_collection().query(
        query_embeddings=[create_embeddings([query])[0]],
        n_results=limit,
        where={"document_id": {"$in": sorted(allowed)}},
        include=["documents", "metadatas", "distances"],
    )
    rows: list[dict[str, Any]] = []
    for chunk_id, content, metadata, distance in zip(
        result.get("ids", [[]])[0],
        result.get("documents", [[]])[0],
        result.get("metadatas", [[]])[0],
        result.get("distances", [[]])[0],
    ):
        rows.append(
            {
                "id": chunk_id,
                "document_id": str(metadata.get("document_id", "")),
                "content": content,
                "page": metadata.get("page", 0),
                "source": metadata.get("source", "Không rõ"),
                "score": -float(distance),
            }
        )
    return rows


def retrieve_hybrid(
    query: str,
    identity: Identity,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Pre-filter both stores, fuse ranks, then enforce ACL once more."""

    allowed = allowed_document_ids(identity)
    candidate_limit = max(top_k * 3, 12)
    lexical = _lexical(query, allowed, candidate_limit)
    vector = _vector(query, allowed, candidate_limit)
    by_id: dict[str, dict[str, Any]] = {}
    scores: dict[str, float] = {}
    for rows in (lexical, vector):
        for rank, row in enumerate(rows, 1):
            if row["document_id"] not in allowed:
                continue
            chunk_id = row["id"]
            by_id.setdefault(chunk_id, row)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (60 + rank)
    if not scores:
        return []
    # Group membership may have been revoked while retrieval was running.
    final_allowed = allowed_document_ids(identity)
    if not final_allowed:
        return []
    with connection() as conn:
        active_rows = conn.execute(
            """SELECT c.id::text AS id,c.document_id::text,c.content,c.page,
                      d.title AS source
               FROM chunk c JOIN document d ON d.id=c.document_id
               WHERE c.active AND c.id::text = ANY(%s)
                 AND c.document_id::text = ANY(%s)""",
            (list(scores), list(final_allowed)),
        ).fetchall()
    hydrated = {row["id"]: dict(row) for row in active_rows}
    ranked = [
        chunk_id
        for chunk_id in sorted(scores, key=scores.get, reverse=True)
        if chunk_id in hydrated
    ]
    return [
        {**hydrated[chunk_id], "fusion_score": scores[chunk_id]}
        for chunk_id in ranked[:top_k]
    ]
