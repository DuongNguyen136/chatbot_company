"""Small PostgreSQL boundary shared by the UI and worker."""

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from config import BASE_DIR, DATABASE_URL


pool = ConnectionPool(
    conninfo=DATABASE_URL,
    kwargs={"row_factory": dict_row},
    min_size=1,
    max_size=8,
    open=False,
)


def open_pool() -> None:
    if pool.closed:
        pool.open()


@contextmanager
def connection() -> Iterator[Connection]:
    open_pool()
    with pool.connection() as conn:
        yield conn


def migrate() -> None:
    migrations = sorted((BASE_DIR / "sql").glob("[0-9][0-9][0-9]_*.sql"))
    if not migrations:
        raise RuntimeError("Không tìm thấy migration SQL.")
    with connection() as conn, conn.transaction():
        conn.execute(
            "SELECT pg_advisory_xact_lock(hashtext('study_chatbot_schema'))"
        )
        for migration in migrations:
            conn.execute(migration.read_text(encoding="utf-8"))
