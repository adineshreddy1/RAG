import os

from dotenv import load_dotenv

load_dotenv()  # read .env before rag.config reads env vars

from fastapi import FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from api.routers import chat, documents, evaluation, whatsapp  # noqa: E402
from rag import store  # noqa: E402
from rag.config import EMBED_MODEL, LLM_MODEL  # noqa: E402

app = FastAPI(title="Local RAG API", version="1.1.0",
              description="Fully local RAG: Ollama + ChromaDB. Interactive docs at /docs.")

origins = [o.strip() for o in os.getenv("RAG_CORS_ORIGINS", "").split(",") if o.strip()]
if origins:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])

app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(evaluation.router)
app.include_router(whatsapp.router)  # protected by Meta signature + allowlist, not X-API-Key


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok", "llm_model": LLM_MODEL, "embed_model": EMBED_MODEL,
            "chunks": store.get_collection().count(), "auth_enabled": bool(os.getenv("RAG_API_KEY"))}
