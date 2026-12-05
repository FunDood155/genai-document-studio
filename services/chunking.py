"""Tokenize with the embedding model and preserve original passage boundaries."""
from bisect import bisect_right
from dataclasses import dataclass
import re

from services.document_loader import Document, DocumentError

TARGET = 190
OVERLAP = 35
MAX_CHUNKS = 500
MAX_TOKENS = 256
MAX_PASSAGE_CHARACTERS = 4_000


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    page: int | None
    line_start: int | None
    line_end: int | None


def chunk_document(document: Document, tokenizer, target=TARGET, overlap=OVERLAP) -> list[Chunk]:
    if not 0 <= overlap < target <= MAX_TOKENS - 2:
        raise ValueError("Invalid chunk size or overlap.")
    chunks = []
    for section in document.sections:
        text = section.text
        offsets = tokenizer.encode(text, add_special_tokens=False).offsets
        breaks = [match.start() for match in re.finditer("\n", text)]
        start = 0
        while start < len(offsets):
            end = min(start + target, len(offsets))
            if end < len(offsets):
                floor = start + max(overlap + 1, target * 3 // 4)
                for boundary in range(end, floor - 1, -1):
                    prev_end = offsets[boundary - 1][1]
                    gap = text[prev_end:offsets[boundary][0]]
                    if "\n" in gap or (gap and text[prev_end - 1:prev_end] in {".", "!", "?"}):
                        end = boundary
                        break

            while True:
                first, last = offsets[start][0], offsets[end - 1][1]
                if start == 0:
                    first = 0
                if end == len(offsets):
                    last = len(text)
                raw = text[first:last]
                passage = raw.strip()
                if len(passage) <= MAX_PASSAGE_CHARACTERS and len(tokenizer.encode(passage).ids) <= MAX_TOKENS:
                    break
                end -= 1
                if end <= start:
                    raise DocumentError("One unbroken text segment exceeds the passage limit. Split it and re-upload.")
            if passage:
                if len(chunks) == MAX_CHUNKS:
                    raise DocumentError("This file exceeds the 500-chunk limit.")
                first += len(raw) - len(raw.lstrip())
                last -= len(raw) - len(raw.rstrip())
                line_start = bisect_right(breaks, first) + 1 if section.page is None else None
                line_end = bisect_right(breaks, last - 1) + 1 if section.page is None else None
                chunks.append(Chunk(len(chunks) + 1, passage, section.page, line_start, line_end))
            if end == len(offsets):
                break
            start = max(start + 1, end - overlap)
    if not chunks:
        raise DocumentError("This file has no text the embedding model can index.")
    return chunks
