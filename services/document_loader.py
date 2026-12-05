"""Read supported documents without retaining the original upload."""
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
import unicodedata

from pypdf import PdfReader

MAX_BYTES = 5 * 1024 * 1024
MAX_PAGES = 100
MAX_CHARACTERS = 250_000


class DocumentError(ValueError):
    pass


@dataclass(frozen=True)
class Section:
    text: str
    page: int | None = None


@dataclass(frozen=True)
class Document:
    name: str
    sections: list[Section]
    pages: int | None
    skipped_pages: list[int]


def load_document(filename: str, data: bytes) -> Document:
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(char for char in name if not unicodedata.category(char).startswith("C")).strip()
    extension = PurePosixPath(name).suffix.lower()
    if extension not in {".pdf", ".txt", ".md", ".markdown"}:
        raise DocumentError("Choose a PDF, TXT or Markdown file.")
    name = name[:140]
    if len(data) > MAX_BYTES:
        raise DocumentError("Files must be 5 MiB or smaller.")
    if not data:
        raise DocumentError("This file is empty.")
    if extension != ".pdf":
        try:
            content = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError as error:
            raise DocumentError("Save text documents as UTF-8 and try again.") from error
        if "\x00" in content or not content.strip():
            raise DocumentError("This file has no readable text.")
        if len(content) > MAX_CHARACTERS:
            raise DocumentError("Extracted text exceeds 250,000 characters.")
        return Document(name, [Section(content)], None, [])

    if not data.startswith(b"%PDF-"):
        raise DocumentError("This file is not a readable PDF.")
    sections = []
    skipped = []
    characters = 0
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise DocumentError("Password-protected PDFs are unsupported.")
        pages = len(reader.pages)
        if pages > MAX_PAGES:
            raise DocumentError("PDFs must have 100 pages or fewer.")
        for number, page in enumerate(reader.pages, start=1):
            # Bound the decoded page stream before triggering layout extraction.
            contents = page.get_contents()
            if contents is not None and len(contents.get_data()) > MAX_BYTES:
                raise DocumentError("A decoded PDF page exceeds the 5 MiB processing limit.")
            text = page.extract_text() or ""
            if not text.strip():
                skipped.append(number)
                continue
            characters += len(text)
            if characters > MAX_CHARACTERS:
                raise DocumentError("Extracted text exceeds 250,000 characters.")
            sections.append(Section(text, number))
    except DocumentError:
        raise
    except Exception as error:
        raise DocumentError("This PDF is corrupt or unsupported.") from error
    if not sections:
        raise DocumentError("No selectable text was found. Scanned PDFs require OCR.")
    return Document(name, sections, pages, skipped)
