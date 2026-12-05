"""Retrieval pipeline: vector -> (optional BM25 + RRF) -> (optional rerank) -> top-k."""
import numpy as np
from sentence_transformers import CrossEncoder

from rag import store
from rag.config import CANDIDATES, RERANK_MODEL, RRF_K
from rag.embeddings import embed

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def retrieve(query: str, cfg: dict):
    """cfg keys: hybrid, rerank, top_k.
    Returns [{'text','meta','score'}]. score = reranker relevance (0-1) if rerank is on, else cosine similarity."""
    col = store.get_collection()
    n = col.count()
    if n == 0:
        return []
    qv = np.array(embed([query])[0])
    bm25, all_ids, lookup = store.get_index()

    v = col.query(query_embeddings=[qv.tolist()], n_results=min(CANDIDATES, n))
    fused = {id_: 1 / (RRF_K + rank) for rank, id_ in enumerate(v["ids"][0])}

    if cfg["hybrid"]:
        scores = bm25.get_scores(store.tokenize(query))
        top = sorted(range(len(all_ids)), key=lambda i: scores[i], reverse=True)[:CANDIDATES]
        for rank, i in enumerate(top):
            if scores[i] > 0:
                fused[all_ids[i]] = fused.get(all_ids[i], 0) + 1 / (RRF_K + rank)

    cands = [c for c in sorted(fused, key=fused.get, reverse=True)[:CANDIDATES] if c in lookup]

    if cfg["rerank"]:
        logits = get_reranker().predict([(query, lookup[c][0]) for c in cands])
        sc = 1 / (1 + np.exp(-np.array(logits)))
        order = np.argsort(-sc)[: cfg["top_k"]]
        return [{"text": lookup[cands[i]][0], "meta": lookup[cands[i]][1], "score": float(sc[i])} for i in order]

    got = col.get(ids=cands, include=["embeddings"])
    embs = np.array(got["embeddings"])
    cos = embs @ qv / (np.linalg.norm(embs, axis=1) * np.linalg.norm(qv) + 1e-9)
    cos_by_id = dict(zip(got["ids"], cos))
    return [{"text": lookup[c][0], "meta": lookup[c][1], "score": float(cos_by_id[c])} for c in cands[: cfg["top_k"]]]
