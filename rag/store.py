"""Vector store (ChromaDB) access and the cached BM25 keyword index."""
import re

import chromadb
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from rag.config import COLLECTION_NAME, DB_PATH

_client = chromadb.PersistentClient(path=DB_PATH, settings=Settings(anonymized_telemetry=False))
_index_cache = {"count": None, "value": None}


def get_collection():
    return _client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


def clear_collection():
    try:
        _client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    invalidate_index()


def tokenize(text: str):
    return re.findall(r"\w+", text.lower())


def invalidate_index():
    _index_cache["count"] = None
    _index_cache["value"] = None


def get_index():
    """Returns (bm25, ids, lookup) where lookup maps id -> (text, metadata)."""
    col = get_collection()
    n = col.count()
    if _index_cache["count"] != n or _index_cache["value"] is None:
        data = col.get(include=["documents", "metadatas"])
        bm25 = BM25Okapi([tokenize(d) for d in data["documents"]])
        lookup = {i: (d, m) for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])}
        _index_cache["count"], _index_cache["value"] = n, (bm25, data["ids"], lookup)
    return _index_cache["value"]


def list_sources():
    """[{'source': name, 'chunks': n}] for every indexed file."""
    data = get_collection().get(include=["metadatas"])
    counts = {}
    for m in data["metadatas"]:
        counts[m["source"]] = counts.get(m["source"], 0) + 1
    return [{"source": s, "chunks": n} for s, n in sorted(counts.items())]


def delete_source(name: str) -> int:
    col = get_collection()
    before = col.count()
    col.delete(where={"source": name})
    invalidate_index()
    return before - col.count()
