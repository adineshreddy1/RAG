import os

LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

DB_PATH = os.getenv("DB_PATH", "./chroma_db")
COLLECTION_NAME = "docs"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
CANDIDATES = 20   # chunks fetched before reranking / cutting to top-k
RRF_K = 60        # reciprocal rank fusion constant
