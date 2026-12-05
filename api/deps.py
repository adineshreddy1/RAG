import os
import secrets

from fastapi import Header, HTTPException


def require_key(x_api_key: str | None = Header(default=None)):
    """If RAG_API_KEY is set, every request must send it in the X-API-Key header."""
    expected = os.getenv("RAG_API_KEY")
    if expected and not secrets.compare_digest(x_api_key or "", expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
