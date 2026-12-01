from typing import Any

from config import DEFAULT_TOP_K
from ollama_client import create_embeddings
from vector_store import get_collection


def retrieve_documents(
    question: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """
    Tìm các chunks gần nghĩa nhất với câu hỏi.
    """

    if not question.strip():
        return []

    collection = get_collection()

    if collection.count() == 0:
        return []

    question_embedding = create_embeddings(
        [question]
    )[0]

    results = collection.query(
        query_embeddings=[
            question_embedding
        ],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    documents = (
        results.get("documents", [[]])[0]
    )

    metadatas = (
        results.get("metadatas", [[]])[0]
    )

    distances = (
        results.get("distances", [[]])[0]
    )

    retrieved_items: list[
        dict[str, Any]
    ] = []

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances,
    ):
        retrieved_items.append(
            {
                "content": document,
                "source": metadata.get(
                    "source",
                    "Không rõ",
                ),
                "page": metadata.get(
                    "page",
                    0,
                ),
                "chunk_index": metadata.get(
                    "chunk_index",
                    0,
                ),
                "distance": distance,
            }
        )

    return retrieved_items


def build_context(
    retrieved_items: list[
        dict[str, Any]
    ],
) -> str:
    """
    Ghép các chunks thành context gửi cho LLM.
    """

    if not retrieved_items:
        return ""

    context_parts: list[str] = []

    for index, item in enumerate(
        retrieved_items,
        start=1,
    ):
        source_label = item["source"]

        if item["page"]:
            source_label += (
                f", trang {item['page']}"
            )

        context_parts.append(
            f"""
[TÀI LIỆU {index}]
Nguồn: {source_label}

Nội dung:
{item["content"]}
""".strip()
        )

    return "\n\n".join(
        context_parts
    )


def build_rag_prompt(
    question: str,
    context: str,
) -> str:
    """
    Tạo prompt RAG.
    """

    if not context:
        return f"""
Không tìm thấy tài liệu nội bộ liên quan.

Câu hỏi của người dùng:
{question}

Hãy nói rõ rằng chưa tìm thấy thông tin
trong kho tài liệu và không được tự suy đoán.
""".strip()

    return f"""
Bạn được cung cấp một số đoạn trích từ
tài liệu nội bộ của công ty.

QUY TẮC BẮT BUỘC:

1. Chỉ trả lời dựa trên nội dung trong
   phần TÀI LIỆU THAM KHẢO.
2. Không được tự tạo chính sách, số liệu,
   thời hạn hoặc quy trình.
3. Nếu tài liệu không đủ để trả lời,
   hãy nói rõ:
   "Tôi chưa tìm thấy thông tin đầy đủ
   trong kho tài liệu."
4. Khi trình bày quy trình, hãy sắp xếp
   thành các bước rõ ràng.
5. Chỉ dẫn tên file và trang khi đoạn trích trực tiếp hỗ trợ câu trả lời.
   Nếu thiếu căn cứ, chỉ nêu thông tin còn thiếu và bỏ mục nguồn.
6. Không nói rằng bạn đã đọc toàn bộ tài liệu,
   vì bạn chỉ được cung cấp các đoạn trích.

TÀI LIỆU THAM KHẢO:

{context}

CÂU HỎI CỦA NGƯỜI DÙNG:

{question}
""".strip()