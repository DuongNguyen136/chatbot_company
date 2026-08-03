from typing import Any

import chromadb

from config import (
    CHROMA_PATH,
    COLLECTION_NAME,
)


def get_chroma_client():
    """
    Khởi tạo ChromaDB lưu trên ổ đĩa.
    """

    return chromadb.PersistentClient(
        path=str(CHROMA_PATH),
    )


def get_collection():
    """
    Lấy hoặc tạo collection chứa tài liệu công ty.
    """

    client = get_chroma_client()

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
    )


def reset_collection():
    """
    Xóa toàn bộ collection và tạo lại.

    Chỉ dùng khi re-index toàn bộ dữ liệu.
    """

    client = get_chroma_client()

    try:
        client.delete_collection(
            name=COLLECTION_NAME,
        )
    except Exception:
        pass

    return client.create_collection(
        name=COLLECTION_NAME,
    )


def add_documents(
    ids: list[str],
    documents: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict[str, Any]],
) -> None:
    """
    Thêm chunks vào ChromaDB.
    """

    if not ids:
        return

    collection = get_collection()

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )