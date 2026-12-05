"""Chunking strategies. Add a new one by writing a function and registering it in CHUNKERS."""
import re

from rag.config import CHUNK_OVERLAP, CHUNK_SIZE


def chunk_fixed(text: str):
    text = " ".join(text.split())
    step = CHUNK_SIZE - CHUNK_OVERLAP
    return [text[i : i + CHUNK_SIZE] for i in range(0, len(text), step) if text[i : i + CHUNK_SIZE].strip()]


def _split_long(block: str):
    out, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+", block):
        while len(s) > CHUNK_SIZE:
            out.append(s[:CHUNK_SIZE])
            s = s[CHUNK_SIZE:]
        if cur and len(cur) + len(s) + 1 > CHUNK_SIZE:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out


def chunk_structured(text: str):
    """Heading/paragraph-aware chunks, each prefixed with its section heading."""
    units, heading = [], ""
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        first, _, rest = block.partition("\n")
        first = first.strip()
        if first.startswith("#") or (3 < len(first) < 80 and first.isupper()):
            heading = first.lstrip("# ").strip()
            block = rest.strip()
            if not block:
                continue
        block = " ".join(block.split())
        for piece in ([block] if len(block) <= CHUNK_SIZE else _split_long(block)):
            units.append((heading, piece))

    chunks, cur, cur_head = [], [], None

    def flush():
        if cur:
            prefix = f"[{cur_head}]\n" if cur_head else ""
            chunks.append(prefix + "\n\n".join(cur))

    for head, piece in units:
        if cur and (head != cur_head or sum(len(c) for c in cur) + len(piece) > CHUNK_SIZE):
            flush()
            cur = []
        cur_head = head
        cur.append(piece)
    flush()
    return chunks


CHUNKERS = {
    "Fixed size": chunk_fixed,
    "Structure-aware (headings/paragraphs)": chunk_structured,
}

# Short keys used by the API
CHUNKER_KEYS = {
    "fixed": "Fixed size",
    "structured": "Structure-aware (headings/paragraphs)",
}
