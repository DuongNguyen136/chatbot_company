import json
from collections.abc import Generator
from typing import Any

import requests

from config import (
    EMBEDDING_MODEL,
    OLLAMA_CHAT_URL,
    OLLAMA_EMBED_URL,
)


def create_embeddings(
    texts: list[str],
) -> list[list[float]]:
    """
    Chuyển danh sách văn bản thành danh sách vector embedding.
    """

    if not texts:
        return []

    payload: dict[str, Any] = {
        "model": EMBEDDING_MODEL,
        "input": texts,
    }

    try:
        response = requests.post(
            OLLAMA_EMBED_URL,
            json=payload,
            timeout=300,
        )

        response.raise_for_status()

        data = response.json()
        embeddings = data.get("embeddings")

        if not isinstance(embeddings, list):
            raise ValueError(
                "Phản hồi embedding không đúng định dạng."
            )

        return embeddings

    except requests.exceptions.ConnectionError as error:
        raise RuntimeError(
            "Không thể kết nối đến Ollama. "
            "Hãy kiểm tra Ollama đang chạy."
        ) from error

    except requests.exceptions.Timeout as error:
        raise RuntimeError(
            "Ollama phản hồi quá lâu khi tạo embedding."
        ) from error

    except requests.exceptions.RequestException as error:
        raise RuntimeError(
            f"Lỗi khi tạo embedding: {error}"
        ) from error


def stream_ollama(
    messages: list[dict[str, str]],
    model: str,
    temperature: float = 0.2,
) -> Generator[str, None, None]:
    """
    Gửi hội thoại đến Ollama và nhận phản hồi streaming.
    """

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
            OLLAMA_CHAT_URL,
            json=payload,
            stream=True,
            timeout=300,
        ) as response:
            response.raise_for_status()

            for line in response.iter_lines():
                if not line:
                    continue

                data = json.loads(
                    line.decode("utf-8")
                )

                content = (
                    data
                    .get("message", {})
                    .get("content", "")
                )

                if content:
                    yield content

                if data.get("done", False):
                    break

    except requests.exceptions.ConnectionError:
        yield (
            "Không thể kết nối đến Ollama. "
            "Hãy kiểm tra ứng dụng Ollama đang chạy."
        )

    except requests.exceptions.Timeout:
        yield (
            "Mô hình phản hồi quá lâu. "
            "Hãy thử lại hoặc sử dụng mô hình nhỏ hơn."
        )

    except requests.exceptions.RequestException as error:
        yield f"Lỗi khi gọi Ollama: {error}"

    except json.JSONDecodeError:
        yield "Không thể đọc dữ liệu streaming từ Ollama."