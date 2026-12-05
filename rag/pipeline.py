"""Shared question-answering flow used by both the Streamlit UI and the API."""
from rag import llm
from rag.retrieval import retrieve


def prepare(question: str, history, settings: dict) -> dict:
    """settings: retrieval{hybrid,rerank,top_k}, rewrite, use_threshold, threshold.
    Returns {search_query, hits, kept}."""
    search_q = llm.condense_question(question, history) if settings["rewrite"] else question
    hits = retrieve(search_q, settings["retrieval"])
    kept = [h for h in hits if h["score"] >= settings["threshold"]] if settings["use_threshold"] else hits
    return {"search_query": search_q, "hits": hits, "kept": kept}


def decline_message(hits) -> str:
    best = f"{hits[0]['score']:.2f}" if hits else "n/a"
    return f"I couldn't find this in your documents. (Best match score {best} is below the threshold.)"
