"""Retrieval evaluation: Hit@k, MRR, speed, and auto-generated test sets."""
import random
import time

import numpy as np
import pandas as pd

from rag import llm, store
from rag.retrieval import retrieve

COMPARE_PRESETS = {
    "Vector only": (False, False),
    "Hybrid": (True, False),
    "Vector + rerank": (False, True),
    "Hybrid + rerank": (True, True),
}


def _blank(x):
    return x is None or (isinstance(x, float) and np.isnan(x)) or str(x).strip() == ""


def is_match(row, hit) -> bool:
    m = hit["meta"]
    if not _blank(row.get("source")) and m["source"] != str(row["source"]).strip():
        return False
    if not _blank(row.get("chunk")):
        return m["chunk"] == int(row["chunk"])
    if not _blank(row.get("snippet")) and str(row["snippet"]).lower() not in hit["text"].lower():
        return False
    return not (_blank(row.get("source")) and _blank(row.get("snippet")))


def run_eval(df: pd.DataFrame, cfg: dict):
    rows, rr_sum, hits_n, t0 = [], 0.0, 0, time.time()
    for _, r in df.iterrows():
        res = retrieve(str(r["question"]), cfg)
        rank = next((i + 1 for i, h in enumerate(res) if is_match(r, h)), None)
        rr_sum += 1 / rank if rank else 0
        hits_n += 1 if rank else 0
        rows.append({"question": r["question"], "hit": bool(rank), "rank": rank,
                     "top1_score": round(res[0]["score"], 3) if res else None})
    n = max(len(df), 1)
    metrics = {"Hit@k": round(hits_n / n, 3), "MRR": round(rr_sum / n, 3),
               "sec/query": round((time.time() - t0) / n, 2)}
    return metrics, pd.DataFrame(rows)


def compare_modes(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    table = {}
    for name, (hy, rr) in COMPARE_PRESETS.items():
        table[name], _ = run_eval(df, {**cfg, "hybrid": hy, "rerank": rr})
    return pd.DataFrame(table).T


def generate_eval_set(n: int) -> pd.DataFrame:
    data = store.get_collection().get(include=["documents", "metadatas"])
    idx = random.sample(range(len(data["ids"])), min(n, len(data["ids"])))
    rows = []
    for i in idx:
        m = data["metadatas"][i]
        rows.append({"question": llm.generate_question(data["documents"][i]),
                     "source": m["source"], "chunk": m["chunk"], "snippet": ""})
    return pd.DataFrame(rows)
