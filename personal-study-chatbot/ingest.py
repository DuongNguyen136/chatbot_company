import hashlib
from pathlib import Path

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCUMENT_FOLDER,
)
from document_loader import load_document
from ollama_client import create_embeddings
from text_splitter import split_text
from vector_store import reset_collection


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
}


def create_chunk_id(
    file_path: Path,
    page: int,
    chunk_index: int,
) -> str:
    """
    Tạo ID duy nhất cho mỗi chunk.
    """

    raw_id = (
        f"{file_path.resolve()}"
        f"-page-{page}"
        f"-chunk-{chunk_index}"
    )

    return hashlib.sha256(
        raw_id.encode("utf-8")
    ).hexdigest()


def find_documents(
    folder: Path,
) -> list[Path]:
    """
    Tìm tất cả tài liệu được hỗ trợ.
    """

    return [
        path
        for path in folder.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower()
            in SUPPORTED_EXTENSIONS
        )
    ]


def main() -> None:
    DOCUMENT_FOLDER.mkdir(
        parents=True,
        exist_ok=True,
    )

    files = find_documents(
        DOCUMENT_FOLDER
    )

    if not files:
        print(
            "Không tìm thấy tài liệu trong "
            f"{DOCUMENT_FOLDER}"
        )
        return

    prepared = {}
    for file_path in files:
        try:
            sections = load_document(file_path)
        except Exception as error:
            raise SystemExit(f"Không thể đọc {file_path.name}: {error}") from error
        if not sections:
            raise SystemExit(f"{file_path.name}: 0 phần có văn bản. Giữ chỉ mục cũ.")
        prepared[file_path] = sections

    collection = reset_collection()
    total_chunks = 0
    for file_path, document_sections in prepared.items():
        before = total_chunks
        for section in document_sections:
            chunks = split_text(
                text=section["text"],
                chunk_size=CHUNK_SIZE,
                overlap=CHUNK_OVERLAP,
            )

            if not chunks:
                continue

            try:
                embeddings = create_embeddings(
                    chunks
                )

            except RuntimeError as error:
                print(
                    f"Không thể tạo embedding: "
                    f"{error}"
                )
                raise

            ids: list[str] = []
            metadatas: list[dict] = []

            for chunk_index, _ in enumerate(
                chunks
            ):
                chunk_id = create_chunk_id(
                    file_path=file_path,
                    page=section["page"],
                    chunk_index=chunk_index,
                )

                ids.append(chunk_id)

                metadatas.append(
                    {
                        "source": section["source"],
                        "file_path": section[
                            "file_path"
                        ],
                        "file_type": section[
                            "file_type"
                        ],
                        "page": section["page"],
                        "chunk_index": chunk_index,
                        "status": "active",
                        "confidentiality": "internal",
                    }
                )

            collection.add(
                ids=ids,
                documents=chunks,
                embeddings=embeddings,
                metadatas=metadatas,
            )

            total_chunks += len(chunks)

            print(
                f"Đã lưu {len(chunks)} chunks "
                f"từ trang {section['page']}."
            )

        print(f"{file_path.name}: {len(document_sections)} phần có văn bản, "
              f"{total_chunks - before} chunks đã lưu.")

    print(
        f"\nHoàn thành indexing. "
        f"Tổng số chunks: {total_chunks}"
    )


if __name__ == "__main__":
    main()