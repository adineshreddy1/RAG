# Local RAG (UI + API)

Fully local RAG: Ollama (LLM + embeddings) + ChromaDB. Two front doors over the same `rag/` core:
a Streamlit UI and a FastAPI REST API.

## Structure
```
rag_app/
├── app.py                  # Streamlit entry
├── requirements.txt
├── .streamlit/config.toml
├── rag/                    # core logic (no UI/web imports)
│   ├── config.py  store.py  embeddings.py  llm.py
│   ├── chunking.py  ingestion.py  retrieval.py
│   ├── pipeline.py         # shared ask flow (rewrite -> retrieve -> threshold)
│   └── evaluation.py
├── ui/                     # Streamlit components
│   ├── sidebar.py  chat_tab.py  eval_tab.py
├── docs/WHATSAPP_SETUP.md
└── api/                    # FastAPI
    ├── main.py  deps.py  schemas.py
    └── routers/  documents.py  chat.py  evaluation.py  whatsapp.py
```

## Run
```
ollama pull llama3.2 && ollama pull nomic-embed-text
pip install -r requirements.txt

streamlit run app.py                                  # UI  -> http://localhost:8501
uvicorn api.main:app --host 127.0.0.1 --port 8000     # API -> http://localhost:8000/docs
```
Both use the same `./chroma_db`. Run the API from the project root.

## Env vars
LLM_MODEL, EMBED_MODEL, RERANK_MODEL, DB_PATH,
RAG_API_KEY (if set, send header `X-API-Key`), RAG_CORS_ORIGINS (comma-separated, e.g. http://localhost:3000)

## Endpoints
| Method | Path | Purpose |
|---|---|---|
| GET | /health | status, models, chunk count |
| POST | /documents | upload + index (multipart: files, chunking=fixed\|structured, contextual) |
| GET | /documents | list indexed files |
| DELETE | /documents/{name} | delete one file |
| DELETE | /documents | clear everything |
| POST | /search | retrieval only |
| POST | /chat | answer + sources (JSON) |
| POST | /chat/stream | same, streamed (SSE) |
| POST | /evaluate/generate?n=20 | auto-generate test questions |
| POST | /evaluate | Hit@k, MRR, speed |
| POST | /evaluate/compare | compare 4 retrieval modes |

## Examples
```
curl -F "files=@report.pdf" -F chunking=structured http://localhost:8000/documents

curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"question":"What is the refund policy?","retrieval":{"hybrid":true,"rerank":true,"top_k":4}}'

curl -N -X POST http://localhost:8000/chat/stream -H "Content-Type: application/json" \
  -d '{"question":"Summarize chapter 2"}'
```

## WhatsApp bot
See `docs/WHATSAPP_SETUP.md`. Webhook: `GET/POST /whatsapp`. Needs `.env` (copy `.env.example`).
