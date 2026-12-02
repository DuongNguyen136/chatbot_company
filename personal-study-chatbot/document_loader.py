import subprocess
import tempfile
from pathlib import Path

from docx import Document
from pypdf import PdfReader


def ocr_page(file_path: Path, page_number: int) -> str:
    """Rasterize one scanned page and recognize Vietnamese locally."""
    with tempfile.TemporaryDirectory() as folder:
        prefix = Path(folder) / "page"
        commands = [
            ["pdftoppm", "-f", str(page_number), "-l", str(page_number),
             "-r", "300", "-png", "-singlefile", str(file_path), str(prefix)],
            ["tesseract", str(prefix.with_suffix(".png")), "stdout", "-l", "vie"],
        ]
        try:
            for command in commands:
                result = subprocess.run(command, check=True, capture_output=True,
                                        text=True, timeout=120)
        except (OSError, subprocess.SubprocessError) as error:
            detail = getattr(error, "stderr", None) or str(error)
            raise RuntimeError(
                f"OCR trang {page_number} thất bại. Kiểm tra Poppler, Tesseract "
                f"và gói tiếng Việt (vie.traineddata). {detail}"
            ) from error
        return result.stdout.strip()


def read_pdf(file_path: Path) -> list[dict]:
    """
    Đọc PDF theo từng trang.

    Trả về danh sách:
    [
        {
            "text": "...",
            "page": 1,
            "source": "file.pdf"
        }
    ]
    """

    reader = PdfReader(str(file_path))
    pages: list[dict] = []

    for page_number, page in enumerate(
        reader.pages,
        start=1,
    ):
        text = page.extract_text() or ""
        text = text.strip() or ocr_page(file_path, page_number)

        if not text:
            continue

        pages.append(
            {
                "text": text,
                "page": page_number,
                "source": file_path.name,
                "file_path": str(file_path),
                "file_type": "pdf",
            }
        )

    return pages


def read_docx(file_path: Path) -> list[dict]:
    """
    Đọc nội dung DOCX.
    """

    document = Document(str(file_path))

    paragraphs = [
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    text = "\n".join(paragraphs)

    if not text:
        return []

    return [
        {
            "text": text,
            "page": 0,
            "source": file_path.name,
            "file_path": str(file_path),
            "file_type": "docx",
        }
    ]


def read_txt(file_path: Path) -> list[dict]:
    """
    Đọc file TXT.
    """

    text = file_path.read_text(
        encoding="utf-8",
        errors="ignore",
    ).strip()

    if not text:
        return []

    return [
        {
            "text": text,
            "page": 0,
            "source": file_path.name,
            "file_path": str(file_path),
            "file_type": "txt",
        }
    ]


def load_document(file_path: Path) -> list[dict]:
    """
    Chọn bộ đọc tương ứng với loại file.
    """

    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return read_pdf(file_path)

    if suffix == ".docx":
        return read_docx(file_path)

    if suffix == ".txt":
        return read_txt(file_path)

    raise ValueError(
        f"Chưa hỗ trợ loại file: {suffix}"
    )