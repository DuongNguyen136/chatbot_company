"""Incremental, versioned ingestion without replacing the active version early."""

import hashlib
import json
import mimetypes
import time
import uuid
from pathlib import Path

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    GENERATED_FOLDER,
    INGEST_BATCH_SIZE,
    WORKER_POLL_SECONDS,
    ensure_v2_vector_target,
)
from db import connection, migrate
from document_loader import load_document
from ingest import find_documents
from ollama_client import create_embeddings
from text_splitter import split_text
from vector_store import get_collection


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ingest_file(
    path: Path,
    source_name: str | None = None,
    logical_source_key: str | None = None,
    group_ids: list[int] | None = None,
) -> str:
    """Stage a version, index vectors, then atomically activate metadata."""

    source_key = logical_source_key or str(path.resolve())
    content_hash = file_hash(path)
    document_id = uuid.uuid5(uuid.NAMESPACE_URL, source_key)
    version_id = uuid.uuid5(document_id, content_hash)
    source_name = source_name or path.name
    mime_type = mimetypes.guess_type(source_name)[0] or "application/octet-stream"

    with connection() as conn, conn.transaction():
        existing = conn.execute(
            """SELECT id,status FROM document_version
               WHERE document_id=%s AND content_hash=%s""",
            (document_id, content_hash),
        ).fetchone()
        if existing and existing["status"] == "active":
            conn.execute(
                """UPDATE document SET title=%s,mime_type=%s,updated_at=now()
                   WHERE id=%s""",
                (source_name, mime_type, document_id),
            )
            if group_ids is not None:
                conn.execute(
                    "DELETE FROM document_acl WHERE document_id=%s",
                    (document_id,),
                )
                conn.cursor().executemany(
                    "INSERT INTO document_acl(document_id,group_id) VALUES (%s,%s)",
                    [(document_id, group_id) for group_id in group_ids],
                )
            return "skipped"
        conn.execute(
            """INSERT INTO document(id,source_key,title,mime_type)
               VALUES (%s,%s,%s,%s)
               ON CONFLICT(source_key) DO NOTHING""",
            (document_id, source_key, source_name, mime_type),
        )
        if existing and existing["status"] == "superseded":
            old_version_id = existing["id"]
            conn.execute(
                "UPDATE chunk SET active=FALSE WHERE document_id=%s",
                (document_id,),
            )
            conn.execute(
                "UPDATE chunk SET active=TRUE WHERE version_id=%s",
                (old_version_id,),
            )
            conn.execute(
                """UPDATE document_version SET status='superseded'
                   WHERE document_id=%s AND status='active'""",
                (document_id,),
            )
            conn.execute(
                "UPDATE document_version SET status='active' WHERE id=%s",
                (old_version_id,),
            )
            conn.execute(
                """UPDATE document SET active_version_id=%s,title=%s,mime_type=%s,
                   updated_at=now() WHERE id=%s""",
                (old_version_id, source_name, mime_type, document_id),
            )
            if group_ids is not None:
                conn.execute(
                    "DELETE FROM document_acl WHERE document_id=%s",
                    (document_id,),
                )
                conn.cursor().executemany(
                    "INSERT INTO document_acl(document_id,group_id) VALUES (%s,%s)",
                    [(document_id, group_id) for group_id in group_ids],
                )
            return "reactivated"
        version_no = conn.execute(
            "SELECT COALESCE(MAX(version_no),0)+1 AS n FROM document_version WHERE document_id=%s",
            (document_id,),
        ).fetchone()["n"]
        conn.execute(
            """INSERT INTO document_version
               (id,document_id,content_hash,version_no,status)
               VALUES (%s,%s,%s,%s,'pending')
               ON CONFLICT(document_id,content_hash) DO UPDATE SET
                 status='pending',error=NULL""",
            (version_id, document_id, content_hash, version_no),
        )

    vector_ids: list[str] = []
    try:
        chunks: list[dict] = []
        for section in load_document(path):
            for ordinal, content in enumerate(
                split_text(section["text"], CHUNK_SIZE, CHUNK_OVERLAP)
            ):
                chunk_id = str(
                    uuid.uuid5(
                        version_id,
                        f"{section['page']}:{ordinal}",
                    )
                )
                chunks.append(
                    {
                        "id": chunk_id,
                        "content": content,
                        "page": section["page"],
                        "ordinal": ordinal,
                    }
                )
        if not chunks:
            raise ValueError("Tài liệu không có nội dung để lập chỉ mục.")
        vector_ids = [row["id"] for row in chunks]
        if INGEST_BATCH_SIZE <= 0:
            raise ValueError("INGEST_BATCH_SIZE phải lớn hơn 0.")
        for start in range(0, len(chunks), INGEST_BATCH_SIZE):
            batch = chunks[start : start + INGEST_BATCH_SIZE]
            embeddings = create_embeddings(
                [row["content"] for row in batch]
            )
            get_collection().upsert(
                ids=[row["id"] for row in batch],
                documents=[row["content"] for row in batch],
                embeddings=embeddings,
                metadatas=[
                    {
                        "document_id": str(document_id),
                        "version_id": str(version_id),
                        "source": source_name,
                        "page": row["page"],
                        "active": False,
                    }
                    for row in batch
                ],
            )
        with connection() as conn, conn.transaction():
            conn.cursor().executemany(
                """INSERT INTO chunk
                   (id,version_id,document_id,page,ordinal,content,active)
                   VALUES (%s,%s,%s,%s,%s,%s,FALSE)
                   ON CONFLICT(id) DO NOTHING""",
                [
                    (
                        row["id"], version_id, document_id, row["page"],
                        row["ordinal"], row["content"],
                    )
                    for row in chunks
                ],
            )
            conn.execute(
                "UPDATE chunk SET active=FALSE WHERE document_id=%s",
                (document_id,),
            )
            conn.execute(
                "UPDATE chunk SET active=TRUE WHERE version_id=%s",
                (version_id,),
            )
            conn.execute(
                """UPDATE document_version SET status='superseded'
                   WHERE document_id=%s AND status='active' AND id<>%s""",
                (document_id, version_id),
            )
            conn.execute(
                "UPDATE document_version SET status='active' WHERE id=%s",
                (version_id,),
            )
            conn.execute(
                """UPDATE document SET active_version_id=%s,title=%s,mime_type=%s,
                   updated_at=now() WHERE id=%s""",
                (version_id, source_name, mime_type, document_id),
            )
            if group_ids is not None:
                conn.execute(
                    "DELETE FROM document_acl WHERE document_id=%s",
                    (document_id,),
                )
                conn.cursor().executemany(
                    "INSERT INTO document_acl(document_id,group_id) VALUES (%s,%s)",
                    [(document_id, group_id) for group_id in group_ids],
                )
        return "indexed"
    except Exception as error:
        if vector_ids:
            get_collection().delete(ids=vector_ids)
        with connection() as conn, conn.transaction():
            conn.execute(
                """UPDATE document_version SET status='failed',error=%s
                   WHERE id=%s AND status='pending'""",
                (str(error), version_id),
            )
        raise


def enqueue_file(
    path: Path,
    group_ids: list[int] | None = None,
    source_name: str | None = None,
    logical_source_key: str | None = None,
) -> bool:
    digest = file_hash(path)
    source_key = logical_source_key or str(path.resolve())
    with connection() as conn, conn.transaction():
        conn.execute(
            "SELECT pg_advisory_xact_lock(hashtext(%s))",
            (source_key,),
        )
        exists = conn.execute(
            """SELECT 1 FROM ingest_job WHERE source_key=%s
               AND status IN ('queued','running') LIMIT 1""",
            (source_key,),
        ).fetchone()
        if exists:
            return False
        conn.execute(
            """INSERT INTO ingest_job
               (id,source_key,content_hash,status,job_type,payload)
               VALUES (%s,%s,%s,'queued','file',
                 jsonb_build_object('path',%s::text,'group_ids',%s::jsonb,
                                    'source_name',%s::text,
                                    'logical_source_key',%s::text))""",
            (
                uuid.uuid4(), source_key, digest, str(path.resolve()),
                json.dumps(group_ids), source_name or path.name, source_key,
            ),
        )
    return True


def enqueue_folder(folder: Path) -> int:
    return sum(enqueue_file(path) for path in find_documents(folder))


def claim_job() -> dict | None:
    with connection() as conn, conn.transaction():
        row = conn.execute(
            """SELECT id,job_type,payload FROM ingest_job
               WHERE status='queued' ORDER BY created_at
               FOR UPDATE SKIP LOCKED LIMIT 1"""
        ).fetchone()
        if not row:
            return None
        conn.execute(
            """UPDATE ingest_job SET status='running',error=NULL,started_at=now()
               WHERE id=%s""",
            (row["id"],),
        )
        return dict(row)


def finish_job(job_id: uuid.UUID, status: str, error: str | None = None) -> None:
    with connection() as conn, conn.transaction():
        conn.execute(
            """UPDATE ingest_job SET status=%s,error=%s,finished_at=now()
               WHERE id=%s""",
            (status, error, job_id),
        )


def reclaim_stale_jobs() -> int:
    with connection() as conn, conn.transaction():
        result = conn.execute(
            """UPDATE ingest_job SET status='queued',error='Worker interrupted; reclaimed'
               WHERE status='running'
                 AND started_at < now() - interval '2 hours'"""
        )
        return result.rowcount


def _process_catalog_job(job: dict) -> str:
    payload = job["payload"]
    GENERATED_FOLDER.mkdir(parents=True, exist_ok=True)
    catalog_id = int(payload["catalog_id"])
    path = GENERATED_FOLDER / (
        f"{job['job_type']}-{catalog_id}-{job['id']}.txt"
    )
    title = str(payload["title"]).strip()
    body = str(payload["body"]).strip()
    path.write_text(f"{title}\n\n{body}", encoding="utf-8")
    logical_source_key = f"catalog:{job['job_type']}:{catalog_id}"
    groups = [int(value) for value in payload.get("group_ids", [])]
    result = ingest_file(path, title, logical_source_key, groups)
    document_id = uuid.uuid5(uuid.NAMESPACE_URL, logical_source_key)
    with connection() as conn, conn.transaction():
        conn.execute("UPDATE document SET title=%s WHERE id=%s", (title, document_id))
        if job["job_type"] == "faq":
            conn.execute(
                """UPDATE faq SET question=%s,answer=%s,document_id=%s,
                   active=TRUE,updated_at=now() WHERE id=%s""",
                (title, body, document_id, catalog_id),
            )
        else:
            conn.execute(
                """UPDATE sop SET title=%s,body=%s,document_id=%s,
                   active=TRUE,updated_at=now() WHERE id=%s""",
                (title, body, document_id, catalog_id),
            )
    return result


def run_worker(folder: Path, once: bool = False) -> None:
    ensure_v2_vector_target()
    migrate()
    reclaim_stale_jobs()
    enqueue_folder(folder)
    while True:
        job = claim_job()
        if not job:
            if once:
                return
            time.sleep(WORKER_POLL_SECONDS)
            continue
        try:
            if job["job_type"] == "file":
                path = Path(job["payload"]["path"])
                logical_source_key = job["payload"].get("logical_source_key")
                requested_groups = job["payload"].get("group_ids")
                result = ingest_file(
                    path,
                    job["payload"].get("source_name"),
                    logical_source_key,
                    (
                        [int(value) for value in requested_groups]
                        if requested_groups is not None
                        else None
                    ),
                )
            elif job["job_type"] in {"faq", "sop"}:
                result = _process_catalog_job(job)
            else:
                raise ValueError(f"Job type chưa hỗ trợ: {job['job_type']}")
            finish_job(
                job["id"],
                "skipped" if result == "skipped" else "done",
            )
        except Exception as error:
            finish_job(job["id"], "failed", str(error))
            if once:
                raise


def main(folder: Path) -> None:
    run_worker(folder, once=False)


if __name__ == "__main__":
    from config import DOCUMENT_FOLDER

    main(DOCUMENT_FOLDER)
