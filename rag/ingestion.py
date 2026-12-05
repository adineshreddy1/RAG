"""File reading and indexing (works with bytes, so Streamlit and the API can share it)."""
import hashlib
import io

from pypdf import PdfReader

from rag import llm, store
from rag.chunking import CHUNKERS
from rag.embeddings import embed


def read_bytes(name: str, data: bytes) -> str:
    if name.lower().endswith(".pdf"):
        return "\n\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="ignore")


def ingest_bytes(name: str, data: bytes, chunk_mode: str, contextual: bool) -> int:
    text = read_bytes(name, data)
    chunks = CHUNKERS[chunk_mode](text)
    if not chunks:
        return 0
    if contextual:
        summary = llm.doc_summary(text)
        to_embed = [f"Document: {name}. {summary}\n\n{c}" for c in chunks]
    else:
        to_embed = chunks
    store.delete_source(name)  # re-uploading a file replaces its old chunks
    ids = [hashlib.md5(f"{name}-{i}-{c}".encode()).hexdigest() for i, c in enumerate(chunks)]
    store.get_collection().upsert(
        ids=ids,
        documents=chunks,
        embeddings=embed(to_embed),
        metadatas=[{"source": name, "chunk": i} for i in range(len(chunks))],
    )
    store.invalidate_index()
    return len(chunks)


def ingest(file, chunk_mode: str, contextual: bool) -> int:
    """Streamlit UploadedFile wrapper."""
    return ingest_bytes(file.name, file.read(), chunk_mode, contextual)
