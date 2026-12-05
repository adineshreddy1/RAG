import ollama

from rag.config import EMBED_MODEL


def embed(texts):
    return [ollama.embeddings(model=EMBED_MODEL, prompt=t)["embedding"] for t in texts]
