from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

DOCUMENT_FOLDER = BASE_DIR / "company_documents"
CHROMA_PATH = BASE_DIR / "chroma_db"

CHAT_MODEL = "qwen3:4b"
EMBEDDING_MODEL = "embeddinggemma"

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"

COLLECTION_NAME = "company_knowledge"

DEFAULT_TOP_K = 4

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150