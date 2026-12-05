import threading

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from api.deps import require_key
from rag import store
from rag.chunking import CHUNKER_KEYS
from rag.ingestion import ingest_bytes

router = APIRouter(prefix="/documents", tags=["documents"], dependencies=[Depends(require_key)])
_write_lock = threading.Lock()  # one indexing job at a time
ALLOWED = (".pdf", ".txt", ".md")


@router.post("")
def upload_documents(
    files: list[UploadFile] = File(...),
    chunking: str = Form("structured", description="fixed | structured"),
    contextual: bool = Form(True),
):
    if chunking not in CHUNKER_KEYS:
        raise HTTPException(422, f"chunking must be one of {list(CHUNKER_KEYS)}")
    results = []
    with _write_lock:
        for f in files:
            if not f.filename.lower().endswith(ALLOWED):
                raise HTTPException(415, f"Unsupported file type: {f.filename} (allowed: {ALLOWED})")
            n = ingest_bytes(f.filename, f.file.read(), CHUNKER_KEYS[chunking], contextual)
            results.append({"file": f.filename, "chunks": n})
    return {"indexed": results, "total_chunks": sum(r["chunks"] for r in results)}


@router.get("")
def list_documents():
    return {"documents": store.list_sources(), "total_chunks": store.get_collection().count()}


@router.delete("/{source}")
def delete_document(source: str):
    with _write_lock:
        removed = store.delete_source(source)
    if removed == 0:
        raise HTTPException(404, f"No document named {source}")
    return {"deleted": source, "chunks_removed": removed}


@router.delete("")
def clear_documents():
    with _write_lock:
        store.clear_collection()
    return {"status": "cleared"}
