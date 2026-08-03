import re


def clean_text(text: str) -> str:
    """
    Làm sạch văn bản nhưng vẫn giữ cấu trúc đoạn.
    """

    text = text.replace("\x00", " ")

    text = re.sub(
        r"[ \t]+",
        " ",
        text,
    )

    text = re.sub(
        r"\n[ \t]+",
        "\n",
        text,
    )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    return text.strip()


def split_text(
    text: str,
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[str]:
    """
    Chia văn bản thành các đoạn có overlap.
    """

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size phải lớn hơn 0."
        )

    if overlap < 0:
        raise ValueError(
            "overlap không được âm."
        )

    if overlap >= chunk_size:
        raise ValueError(
            "overlap phải nhỏ hơn chunk_size."
        )

    cleaned_text = clean_text(text)

    if not cleaned_text:
        return []

    chunks: list[str] = []
    start = 0

    while start < len(cleaned_text):
        end = start + chunk_size

        chunk = cleaned_text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(cleaned_text):
            break

        start = end - overlap

    return chunks