from pathlib import Path
import os


BASE_DIR = Path(__file__).resolve().parent

DOCUMENT_FOLDER = BASE_DIR / "company_documents"
UPLOAD_FOLDER = Path(
    os.getenv("UPLOAD_FOLDER", str(BASE_DIR / "uploaded_documents"))
).expanduser()
GENERATED_FOLDER = Path(
    os.getenv("GENERATED_FOLDER", str(BASE_DIR / "generated_documents"))
).expanduser()
CHROMA_PATH = Path(
    os.getenv("CHROMA_PATH", str(BASE_DIR / "chroma_db"))
).expanduser()
CHROMA_HOST = os.getenv("CHROMA_HOST", "").strip()
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
CHROMA_SSL = os.getenv("CHROMA_SSL", "false").lower() == "true"
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://study:study@localhost:5432/study_chatbot",
)
OIDC_PROVIDER = os.getenv("OIDC_PROVIDER", "oidc")
AUTH_MODE = os.getenv("AUTH_MODE", "local").strip().lower()
if AUTH_MODE not in {"local", "oidc", "both"}:
    raise RuntimeError("AUTH_MODE phải là local, oidc hoặc both.")

CHAT_MODEL = "qwen3:4b"
EMBEDDING_MODEL = "embeddinggemma"

OLLAMA_CHAT_URL = os.getenv(
    "OLLAMA_CHAT_URL",
    "http://localhost:11434/api/chat",
)
OLLAMA_EMBED_URL = os.getenv(
    "OLLAMA_EMBED_URL",
    "http://localhost:11434/api/embed",
)

COLLECTION_NAME = "company_knowledge"

DEFAULT_TOP_K = 4

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
INGEST_BATCH_SIZE = int(os.getenv("INGEST_BATCH_SIZE", "48"))
WORKER_POLL_SECONDS = float(os.getenv("WORKER_POLL_SECONDS", "2"))


def ensure_v2_vector_target() -> None:
    """Prevent v2 from mutating the legacy local Chroma directory."""

    legacy_path = (BASE_DIR / "chroma_db").resolve()
    if not CHROMA_HOST and CHROMA_PATH.resolve() == legacy_path:
        raise RuntimeError(
            "Study Chatbot 2.0 từ chối dùng Chroma legacy tại "
            f"{legacy_path}. Hãy đặt CHROMA_HOST hoặc CHROMA_PATH "
            "sang một thư mục riêng."
        )
