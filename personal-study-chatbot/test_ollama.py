import requests


OLLAMA_API_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen3:4b"


def chat_with_ollama(user_message: str) -> str:
    """Gửi một câu hỏi đến mô hình Ollama và trả về nội dung phản hồi."""

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Bạn là trợ lý học tập cá nhân. "
                    "Hãy giải thích bằng tiếng Việt rõ ràng, chính xác và có ví dụ."
                ),
            },
            {
                "role": "user",
                "content": user_message,
            },
        ],
        "stream": False,
    }

    try:
        response = requests.post(
            OLLAMA_API_URL,
            json=payload,
            timeout=300,
        )

        response.raise_for_status()

        data = response.json()
        return data["message"]["content"]

    except requests.exceptions.ConnectionError:
        return (
            "Không thể kết nối đến Ollama. "
            "Hãy kiểm tra xem ứng dụng Ollama có đang chạy hay không."
        )

    except requests.exceptions.Timeout:
        return "Mô hình phản hồi quá lâu. Hãy thử lại hoặc dùng mô hình nhỏ hơn."

    except requests.exceptions.RequestException as error:
        return f"Lỗi khi gửi yêu cầu đến Ollama: {error}"

    except KeyError:
        return "Phản hồi từ Ollama không có định dạng mong đợi."


if __name__ == "__main__":
    question = input("Bạn: ")
    answer = chat_with_ollama(question)

    print("\nChatbot:")
    print(answer)