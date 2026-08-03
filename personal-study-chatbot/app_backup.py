import json
from collections.abc import Generator
from typing import Any

import requests
import streamlit as st


OLLAMA_API_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen3:4b"

SYSTEM_PROMPT = """
Bạn là trợ lý học tập cá nhân dành cho sinh viên cao học Computer Science.

Quy tắc trả lời:
1. Sử dụng tiếng Việt là chính.
2. Giữ tiếng Anh cho các thuật ngữ chuyên ngành quan trọng.
3. Giải thích bản chất trước, sau đó mới đi vào chi tiết.
4. Nếu có công thức, giải thích từng biến và từng phép tính.
5. Đưa ra ví dụ cụ thể khi phù hợp.
6. Không bịa thông tin hoặc nguồn tham khảo.
7. Khi câu hỏi chưa rõ, hãy nêu giả định đang sử dụng.
8. Trình bày có cấu trúc nhưng không lạm dụng danh sách.
""".strip()


def stream_ollama(
    messages: list[dict[str, str]],
    model: str,
    temperature: float,
) -> Generator[str, None, None]:
    """Gửi lịch sử hội thoại đến Ollama và nhận phản hồi streaming."""

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": temperature,
        },
    }

    try:
        with requests.post(
            OLLAMA_API_URL,
            json=payload,
            stream=True,
            timeout=300,
        ) as response:
            response.raise_for_status()

            for line in response.iter_lines():
                if not line:
                    continue

                data = json.loads(line.decode("utf-8"))

                content = data.get("message", {}).get("content", "")
                if content:
                    yield content

                if data.get("done", False):
                    break

    except requests.exceptions.ConnectionError:
        yield (
            "Không thể kết nối đến Ollama. "
            "Hãy kiểm tra ứng dụng Ollama và tên mô hình."
        )

    except requests.exceptions.Timeout:
        yield (
            "Mô hình phản hồi quá lâu. "
            "Hãy thử mô hình nhỏ hơn hoặc câu hỏi ngắn hơn."
        )

    except requests.exceptions.HTTPError as error:
        yield f"Ollama trả về lỗi HTTP: {error}"

    except requests.exceptions.RequestException as error:
        yield f"Lỗi kết nối đến Ollama: {error}"

    except json.JSONDecodeError:
        yield "Không thể đọc dữ liệu phản hồi từ Ollama."


def initialize_session_state() -> None:
    """Khởi tạo trạng thái của ứng dụng."""

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Xin chào! Tôi là trợ lý học tập chạy trực tiếp "
                    "trên máy của bạn. Bạn muốn học chủ đề nào?"
                ),
            }
        ]


def build_messages_for_model() -> list[dict[str, str]]:
    """Tạo danh sách message gửi đến mô hình."""

    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        *st.session_state.messages,
    ]


def reset_conversation() -> None:
    """Xóa lịch sử hội thoại."""

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Cuộc hội thoại đã được làm mới. Bạn muốn học gì?",
        }
    ]


st.set_page_config(
    page_title="Personal Study Chatbot",
    page_icon="🎓",
    layout="centered",
)

initialize_session_state()

st.title("🎓 Personal Study Chatbot")
st.caption("Python + Streamlit + Ollama — không sử dụng API thương mại")

with st.sidebar:
    st.header("Cấu hình chatbot")

    selected_model = st.text_input(
        "Tên mô hình Ollama",
        value=DEFAULT_MODEL,
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.5,
        value=0.3,
        step=0.1,
    )

    st.info(
        "Temperature thấp phù hợp với giải thích học thuật. "
        "Bạn nên sử dụng khoảng 0.2–0.4."
    )

    if st.button(
        "Xóa lịch sử",
        use_container_width=True,
    ):
        reset_conversation()
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_prompt = st.chat_input(
    "Ví dụ: Hãy giải thích kiến trúc của Graph Neural Network..."
)

if user_prompt:
    user_message = {
        "role": "user",
        "content": user_prompt,
    }

    st.session_state.messages.append(user_message)

    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        messages_for_model = build_messages_for_model()

        assistant_response = st.write_stream(
            stream_ollama(
                messages=messages_for_model,
                model=selected_model.strip(),
                temperature=temperature,
            )
        )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": assistant_response,
        }
    )