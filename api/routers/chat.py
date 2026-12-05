import json

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from api.deps import require_key
from api.schemas import ChatRequest, ChatResponse, SearchRequest, Source
from rag import llm, store
from rag.pipeline import decline_message, prepare
from rag.retrieval import retrieve

router = APIRouter(tags=["chat"], dependencies=[Depends(require_key)])


def _sources(p) -> list[Source]:
    return [Source(source=h["meta"]["source"], chunk=h["meta"]["chunk"], score=round(h["score"], 4),
                   text=h["text"], used=h in p["kept"]) for h in p["hits"]]


def _require_docs():
    if store.get_collection().count() == 0:
        raise HTTPException(409, "No documents indexed. POST files to /documents first.")


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    _require_docs()
    history = [m.model_dump() for m in req.history]
    p = prepare(req.question, history, req.to_settings())
    if not p["kept"]:
        return ChatResponse(answer=decline_message(p["hits"]), answered=False,
                            search_query=p["search_query"], sources=_sources(p))
    answer = "".join(llm.answer_stream(req.question, history, p["kept"]))
    return ChatResponse(answer=answer, answered=True, search_query=p["search_query"], sources=_sources(p))


@router.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """Server-sent events: `sources` event first, then `token` events, then `done`."""
    _require_docs()
    history = [m.model_dump() for m in req.history]
    p = prepare(req.question, history, req.to_settings())

    def sse(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    def gen():
        meta = {"search_query": p["search_query"], "answered": bool(p["kept"]),
                "sources": [s.model_dump() for s in _sources(p)]}
        yield sse("sources", meta)
        if not p["kept"]:
            yield sse("token", {"token": decline_message(p["hits"])})
        else:
            for token in llm.answer_stream(req.question, history, p["kept"]):
                yield sse("token", {"token": token})
        yield sse("done", {})

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/search")
def search(req: SearchRequest):
    """Retrieval only (no LLM answer)."""
    _require_docs()
    hits = retrieve(req.query, req.retrieval.model_dump())
    return {"results": [{"source": h["meta"]["source"], "chunk": h["meta"]["chunk"],
                         "score": round(h["score"], 4), "text": h["text"]} for h in hits]}
