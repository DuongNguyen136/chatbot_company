import streamlit as st

from config import (
    CHAT_MODEL,
    DEFAULT_TOP_K,
)
from ollama_client import stream_ollama
from rag import (
    build_context,
    build_rag_prompt,
    retrieve_documents,
)
from vector_store import get_collection


SYSTEM_PROMPT = """
Bạn là trợ lý tri thức nội bộ của công ty.

Nhiệm vụ:
- Hỗ trợ nhân viên tra cứu tài liệu nội bộ.
- Giải thích quy trình và chính sách.
- Trình bày nội dung rõ ràng, chuyên nghiệp.

Quy tắc:
1. Sử dụng tiếng Việt là chính.
2. Giữ nguyên thuật ngữ chuyên ngành tiếng Anh.
3. Không tự tạo chính sách hoặc số liệu.
4. Khi không đủ thông tin, phải nói rõ.
5. Khi là quy trình, trình bày theo từng bước.
6. Không tiết lộ dữ liệu nhạy cảm.
7. Không khẳng định nội dung ngoài tài liệu
   là chính sách chính thức của công ty.
""".strip()


def initialize_session_state() -> None:
    """
    Khởi tạo dữ liệu của phiên chat.
    """

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Xin chào! Tôi là trợ lý "
                    "tri thức nội bộ. "
                    "Bạn muốn tra cứu nội dung nào?"
                ),
            }
        ]


def reset_conversation() -> None:
    """
    Xóa lịch sử hội thoại.
    """

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Cuộc hội thoại đã được làm mới. "
                "Bạn muốn tra cứu nội dung nào?"
            ),
        }
    ]


def build_chat_history(
    max_messages: int = 6,
) -> list[dict[str, str]]:
    """
    Chỉ lấy một phần lịch sử gần nhất.

    Không gửi toàn bộ lịch sử để tránh prompt quá dài.
    """

    history = (
        st.session_state.messages[
            -max_messages:
        ]
    )

    return [
        message
        for message in history
        if message["role"]
        in {"user", "assistant"}
    ]


st.set_page_config(
    page_title="Company Knowledge Chatbot",
    page_icon="🏢",
    layout="centered",
)

initialize_session_state()

st.title("🏢 Company Knowledge Chatbot")

st.caption(
    "Chatbot nội bộ sử dụng "
    "Ollama + Streamlit + ChromaDB"
)

with st.sidebar:
    st.header("Cấu hình")

    selected_model = st.text_input(
        "Chat model",
        value=CHAT_MODEL,
    )

    top_k = st.slider(
        "Số đoạn tài liệu truy xuất",
        min_value=1,
        max_value=10,
        value=DEFAULT_TOP_K,
        step=1,
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.1,
    )

    try:
        collection = get_collection()
        document_chunk_count = (
            collection.count()
        )

        st.metric(
            "Số chunks trong kho",
            document_chunk_count,
        )

    except Exception:
        st.warning(
            "Không thể kết nối ChromaDB."
        )

    if st.button(
        "Xóa lịch sử hội thoại",
        use_container_width=True,
    ):
        reset_conversation()
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(
        message["role"]
    ):
        st.markdown(
            message["content"]
        )

user_prompt = st.chat_input(
    "Nhập câu hỏi về tài liệu công ty..."
)

if user_prompt:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_prompt,
        }
    )

    with st.chat_message("user"):
        st.markdown(user_prompt)

    try:
        retrieved_items = (
            retrieve_documents(
                question=user_prompt,
                top_k=top_k,
            )
        )

        context = build_context(
            retrieved_items
        )

        rag_prompt = build_rag_prompt(
            question=user_prompt,
            context=context,
        )

        chat_history = build_chat_history(
            max_messages=6
        )

        model_messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            *chat_history[:-1],
            {
                "role": "user",
                "content": rag_prompt,
            },
        ]

        with st.chat_message(
            "assistant"
        ):
            assistant_response = (
                st.write_stream(
                    stream_ollama(
                        messages=model_messages,
                        model=(
                            selected_model.strip()
                        ),
                        temperature=temperature,
                    )
                )
            )

            if retrieved_items:
                with st.expander(
                    "Nguồn tài liệu được truy xuất"
                ):
                    for index, item in enumerate(
                        retrieved_items,
                        start=1,
                    ):
                        source_title = (
                            f"{index}. "
                            f"{item['source']}"
                        )

                        if item["page"]:
                            source_title += (
                                f" — trang "
                                f"{item['page']}"
                            )

                        st.markdown(
                            f"**{source_title}**"
                        )

                        preview = (
                            item["content"][:700]
                        )

                        st.text(preview)

                        st.caption(
                            "Khoảng cách vector: "
                            f"{item['distance']}"
                        )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": (
                    assistant_response
                ),
            }
        )

    except Exception as error:
        error_message = (
            "Không thể xử lý câu hỏi.\n\n"
            f"Chi tiết lỗi: {error}"
        )

        with st.chat_message(
            "assistant"
        ):
            st.error(error_message)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": error_message,
            }
        )