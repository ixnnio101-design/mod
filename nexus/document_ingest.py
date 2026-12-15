from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_EXTRACTED_CHARS = 100_000
ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


def extract_document(filename: str, data: bytes) -> tuple[str, str]:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Поддерживаются только TXT, MD, PDF и DOCX.")
    if not data or len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Файл пустой или превышает лимит 10 МБ.")

    if suffix in {".txt", ".md"}:
        text = data.decode("utf-8-sig", errors="replace")
    elif suffix == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(BytesIO(data), strict=False)
            if len(reader.pages) > 100:
                raise ValueError("PDF содержит больше 100 страниц.")
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Не удалось прочитать PDF: {exc}") from exc
    else:
        try:
            with ZipFile(BytesIO(data)) as archive:
                members = archive.infolist()
                if len(members) > 2000 or sum(item.file_size for item in members) > 50 * 1024 * 1024:
                    raise ValueError("DOCX распаковывается в слишком большой объём данных.")
            from docx import Document
            document = Document(BytesIO(data))
            parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
            for table in document.tables:
                for row in table.rows:
                    parts.append(" | ".join(cell.text for cell in row.cells))
            text = "\n".join(parts)
        except Exception as exc:
            raise ValueError(f"Не удалось прочитать DOCX: {exc}") from exc

    text = text.strip()[:MAX_EXTRACTED_CHARS]
    if len(text) < 20:
        raise ValueError("В документе не найдено достаточно извлекаемого текста.")
    title = Path(filename).name[:200]
    return title, text
