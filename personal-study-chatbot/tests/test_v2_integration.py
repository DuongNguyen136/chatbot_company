"""Integration tests; run only against a disposable database ending in _test."""

import uuid

import pytest

import ingest_worker
import hybrid_retrieval
from admin_service import queue_catalog_item
from access_control import Identity, allowed_document_ids
from catalog import list_sops, replace_document_groups, search_faq
from db import connection, migrate


class FakeCollection:
    def __init__(self):
        self.rows = {}
        self.fail = False

    def upsert(self, ids, documents, embeddings, metadatas):
        if self.fail:
            raise RuntimeError("forced vector failure")
        for values in zip(ids, documents, embeddings, metadatas):
            self.rows[values[0]] = values[1:]

    def delete(self, ids):
        for chunk_id in ids:
            self.rows.pop(chunk_id, None)


@pytest.fixture(scope="module", autouse=True)
def disposable_database():
    with connection() as conn:
        name = conn.execute("SELECT current_database() AS name").fetchone()["name"]
    if not name.endswith("_test"):
        pytest.skip("DATABASE_URL must point to a disposable *_test database")
    migrate()
    with connection() as conn, conn.transaction():
        conn.execute(
            """TRUNCATE local_login_attempt,feedback,faq,sop,ingest_job,chunk,document_acl,
               document_version,document,user_group_member,user_group,app_user
               RESTART IDENTITY CASCADE"""
        )


@pytest.fixture
def fake_vector(monkeypatch):
    collection = FakeCollection()
    monkeypatch.setattr(ingest_worker, "get_collection", lambda: collection)
    monkeypatch.setattr(
        ingest_worker,
        "create_embeddings",
        lambda texts: [[float(len(text))] for text in texts],
    )
    return collection


def test_group_isolation_and_live_revocation():
    with connection() as conn, conn.transaction():
        users = []
        groups = []
        for index in (1, 2):
            users.append(conn.execute(
                """INSERT INTO app_user(oidc_subject,email) VALUES (%s,%s)
                   RETURNING id""", (f"s{index}", f"u{index}@test.local")
            ).fetchone()["id"])
            groups.append(conn.execute(
                "INSERT INTO user_group(slug,name) VALUES (%s,%s) RETURNING id",
                (f"g{index}", f"Group {index}"),
            ).fetchone()["id"])
            conn.execute(
                "INSERT INTO user_group_member(user_id,group_id) VALUES (%s,%s)",
                (users[-1], groups[-1]),
            )
        documents = []
        for index in (1, 2):
            document_id, version_id = uuid.uuid4(), uuid.uuid4()
            documents.append(str(document_id))
            conn.execute(
                "INSERT INTO document(id,source_key,title,mime_type) VALUES (%s,%s,%s,'text/plain')",
                (document_id, f"d{index}", f"Doc {index}"),
            )
            conn.execute(
                """INSERT INTO document_version
                   (id,document_id,content_hash,version_no,status)
                   VALUES (%s,%s,%s,1,'active')""",
                (version_id, document_id, f"h{index}"),
            )
            conn.execute("UPDATE document SET active_version_id=%s WHERE id=%s", (version_id, document_id))
            conn.execute("INSERT INTO document_acl VALUES (%s,%s)", (document_id, groups[index - 1]))
    identity = Identity("s1", "u1@test.local", "U1", users[0], False, ())
    assert allowed_document_ids(identity) == {documents[0]}
    with connection() as conn, conn.transaction():
        conn.execute("DELETE FROM user_group_member WHERE user_id=%s", (users[0],))
    assert allowed_document_ids(identity) == set()


def test_admin_can_grant_and_revoke_existing_source_without_reindexing():
    with connection() as conn, conn.transaction():
        admin_id = conn.execute(
            """INSERT INTO app_user(oidc_subject,email,is_admin)
               VALUES ('acl-admin','acl-admin@test.local',TRUE) RETURNING id"""
        ).fetchone()["id"]
        member_id = conn.execute(
            """INSERT INTO app_user(oidc_subject,email)
               VALUES ('acl-member','acl-member@test.local') RETURNING id"""
        ).fetchone()["id"]
        group_id = conn.execute(
            "INSERT INTO user_group(slug,name) VALUES ('acl-ui','ACL UI') RETURNING id"
        ).fetchone()["id"]
        conn.execute("INSERT INTO user_group_member VALUES (%s,%s)", (member_id, group_id))
        document_id, version_id = uuid.uuid4(), uuid.uuid4()
        conn.execute(
            "INSERT INTO document(id,source_key,title,mime_type) VALUES (%s,'acl-source','ACL Source','text/plain')",
            (document_id,),
        )
        conn.execute(
            """INSERT INTO document_version(id,document_id,content_hash,version_no,status)
               VALUES (%s,%s,'acl-hash',1,'active')""",
            (version_id, document_id),
        )
        conn.execute("UPDATE document SET active_version_id=%s WHERE id=%s", (version_id, document_id))
    admin = Identity("acl-admin", "acl-admin@test.local", "Admin", admin_id, True, ())
    member = Identity("acl-member", "acl-member@test.local", "Member", member_id, False, ())
    assert allowed_document_ids(member) == set()
    replace_document_groups(admin, str(document_id), [group_id])
    assert allowed_document_ids(member) == {str(document_id)}
    replace_document_groups(admin, str(document_id), [])
    assert allowed_document_ids(member) == set()


def test_ingest_versions_reactivate_and_failure_preserves_active(tmp_path, fake_vector):
    path = tmp_path / "policy.txt"
    path.write_text("version one", encoding="utf-8")
    assert ingest_worker.ingest_file(path) == "indexed"
    assert ingest_worker.ingest_file(path) == "skipped"
    path.write_text("version two", encoding="utf-8")
    assert ingest_worker.ingest_file(path) == "indexed"
    document_id = uuid.uuid5(uuid.NAMESPACE_URL, str(path.resolve()))
    with connection() as conn:
        before_failure = conn.execute(
            "SELECT active_version_id FROM document WHERE id=%s", (document_id,)
        ).fetchone()["active_version_id"]
    path.write_text("version three", encoding="utf-8")
    fake_vector.fail = True
    with pytest.raises(RuntimeError, match="forced vector failure"):
        ingest_worker.ingest_file(path)
    with connection() as conn:
        after_failure = conn.execute(
            "SELECT active_version_id FROM document WHERE id=%s", (document_id,)
        ).fetchone()["active_version_id"]
    assert after_failure == before_failure
    fake_vector.fail = False
    path.write_text("version one", encoding="utf-8")
    assert ingest_worker.ingest_file(path) == "reactivated"


def test_folder_queue_does_not_request_acl_replacement(tmp_path):
    path = tmp_path / "scan.txt"
    path.write_text("scan", encoding="utf-8")
    assert ingest_worker.enqueue_file(path) is True
    with connection() as conn:
        payload = conn.execute(
            "SELECT payload FROM ingest_job WHERE source_key=%s ORDER BY created_at DESC LIMIT 1",
            (str(path.resolve()),),
        ).fetchone()["payload"]
    assert payload["group_ids"] is None
    with connection() as conn, conn.transaction():
        conn.execute("DELETE FROM ingest_job WHERE source_key=%s", (str(path.resolve()),))


def test_upload_job_keeps_physical_path_and_logical_source(tmp_path):
    path = tmp_path / "immutable-upload.docx"
    path.write_bytes(b"test bytes")
    logical = f"upload:{uuid.uuid4()}"
    assert ingest_worker.enqueue_file(
        path, [123], "original.docx", logical
    ) is True
    job = ingest_worker.claim_job()
    assert job is not None
    assert job["payload"]["path"] == str(path.resolve())
    assert job["payload"]["logical_source_key"] == logical
    assert job["payload"]["source_name"] == "original.docx"
    ingest_worker.finish_job(job["id"], "failed", "test cleanup")


def test_same_hash_can_change_acl_without_reembedding(tmp_path, fake_vector):
    path = tmp_path / "same.txt"
    path.write_text("same content", encoding="utf-8")
    with connection() as conn, conn.transaction():
        first = conn.execute(
            "INSERT INTO user_group(slug,name) VALUES ('same-1','Same 1') RETURNING id"
        ).fetchone()["id"]
        second = conn.execute(
            "INSERT INTO user_group(slug,name) VALUES ('same-2','Same 2') RETURNING id"
        ).fetchone()["id"]
    logical = f"upload:{uuid.uuid4()}"
    assert ingest_worker.ingest_file(path, "same.txt", logical, [first]) == "indexed"
    assert ingest_worker.ingest_file(path, "renamed.txt", logical, [second]) == "skipped"
    document_id = uuid.uuid5(uuid.NAMESPACE_URL, logical)
    with connection() as conn:
        row = conn.execute(
            """SELECT d.title,array_agg(a.group_id) AS groups
               FROM document d JOIN document_acl a ON a.document_id=d.id
               WHERE d.id=%s GROUP BY d.id""",
            (document_id,),
        ).fetchone()
    assert row["title"] == "renamed.txt"
    assert row["groups"] == [second]


def test_faq_and_sop_materialize_as_acl_documents(
    tmp_path, fake_vector, monkeypatch
):
    monkeypatch.setattr(ingest_worker, "GENERATED_FOLDER", tmp_path / "generated")
    with connection() as conn, conn.transaction():
        admin_id = conn.execute(
            """INSERT INTO app_user(oidc_subject,email,is_admin)
               VALUES ('admin-catalog','admin@test.local',TRUE) RETURNING id"""
        ).fetchone()["id"]
        member_id = conn.execute(
            """INSERT INTO app_user(oidc_subject,email)
               VALUES ('member-catalog','member@test.local') RETURNING id"""
        ).fetchone()["id"]
        outsider_id = conn.execute(
            """INSERT INTO app_user(oidc_subject,email)
               VALUES ('outsider-catalog','outsider@test.local') RETURNING id"""
        ).fetchone()["id"]
        group_id = conn.execute(
            "INSERT INTO user_group(slug,name) VALUES ('catalog','Catalog') RETURNING id"
        ).fetchone()["id"]
        conn.execute(
            "INSERT INTO user_group_member(user_id,group_id) VALUES (%s,%s)",
            (member_id, group_id),
        )
    admin = Identity("admin-catalog", "admin@test.local", "Admin", admin_id, True, ())
    member = Identity("member-catalog", "member@test.local", "Member", member_id, False, ())
    outsider = Identity("outsider-catalog", "outsider@test.local", "Out", outsider_id, False, ())
    queue_catalog_item(admin, "faq", "Nghỉ phép?", "Theo quy định nội bộ.", [group_id])
    queue_catalog_item(admin, "sop", "Quy trình A", "Bước một và bước hai.", [group_id])
    for _ in range(2):
        job = ingest_worker.claim_job()
        assert job is not None
        ingest_worker._process_catalog_job(job)
        ingest_worker.finish_job(job["id"], "done")
    assert search_faq("Nghỉ phép", member)
    assert list_sops(member)
    assert search_faq("Nghỉ phép", outsider) == []
    assert list_sops(outsider) == []


def test_hybrid_retrieval_drops_out_of_group_and_inactive_vectors(monkeypatch):
    with connection() as conn, conn.transaction():
        user_id = conn.execute(
            """INSERT INTO app_user(oidc_subject,email)
               VALUES ('hybrid-user','hybrid@test.local') RETURNING id"""
        ).fetchone()["id"]
        group_id = conn.execute(
            "INSERT INTO user_group(slug,name) VALUES ('hybrid','Hybrid') RETURNING id"
        ).fetchone()["id"]
        conn.execute("INSERT INTO user_group_member VALUES (%s,%s)", (user_id, group_id))
        ids = {}
        for label, grant, active in (
            ("valid", True, True),
            ("old", True, False),
            ("outside", False, True),
        ):
            document_id, version_id, chunk_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
            ids[label] = (str(document_id), str(chunk_id))
            conn.execute(
                "INSERT INTO document(id,source_key,title,mime_type) VALUES (%s,%s,%s,'text/plain')",
                (document_id, f"hybrid-{label}", label),
            )
            conn.execute(
                """INSERT INTO document_version
                   (id,document_id,content_hash,version_no,status)
                   VALUES (%s,%s,%s,1,'active')""",
                (version_id, document_id, f"hash-{label}"),
            )
            conn.execute("UPDATE document SET active_version_id=%s WHERE id=%s", (version_id, document_id))
            conn.execute(
                """INSERT INTO chunk(id,version_id,document_id,page,ordinal,content,active)
                   VALUES (%s,%s,%s,1,0,%s,%s)""",
                (chunk_id, version_id, document_id, label, active),
            )
            if grant:
                conn.execute("INSERT INTO document_acl VALUES (%s,%s)", (document_id, group_id))

    class LeakyVector:
        def query(self, **kwargs):
            labels = ["outside", "old", "valid"]
            return {
                "ids": [[ids[label][1] for label in labels]],
                "documents": [[label for label in labels]],
                "metadatas": [[
                    {"document_id": ids[label][0], "source": label, "page": 1}
                    for label in labels
                ]],
                "distances": [[0.1, 0.2, 0.3]],
            }

    monkeypatch.setattr(hybrid_retrieval, "get_collection", lambda: LeakyVector())
    monkeypatch.setattr(hybrid_retrieval, "create_embeddings", lambda texts: [[1.0]])
    monkeypatch.setattr(hybrid_retrieval, "_lexical", lambda *args: [])
    identity = Identity("hybrid-user", "hybrid@test.local", "Hybrid", user_id, False, ())
    rows = hybrid_retrieval.retrieve_hybrid("query", identity, top_k=5)
    assert [row["source"] for row in rows] == ["valid"]
