import re
from dataclasses import dataclass

@dataclass
class Chunk:
    text: str
    section: str
    position: int

def split_into_chunks(text: str, size: int = 900, overlap: int = 120) -> list[Chunk]:
    """Paragraph-aware character chunker. Size/overlap are characters, documented as such."""
    if size < 100 or overlap < 0 or overlap >= size:
        raise ValueError("Require size >= 100 and 0 <= overlap < size")
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
    chunks, current, section = [], "", "General"
    for paragraph in paragraphs:
        if len(paragraph) < 120 and (paragraph.isupper() or paragraph.startswith("#")):
            section = paragraph.lstrip("# ")[:120]
        pieces = [paragraph[i:i+size] for i in range(0, len(paragraph), size)] if len(paragraph) > size else [paragraph]
        for piece in pieces:
            if current and len(current) + len(piece) + 2 > size:
                chunks.append(Chunk(current.strip(), section, len(chunks)))
                tail = current[-overlap:] if overlap else ""
                current = (tail + " " + piece).strip()
            else:
                current = (current + "\n\n" + piece).strip()
    if current:
        chunks.append(Chunk(current.strip(), section, len(chunks)))
    return chunks
