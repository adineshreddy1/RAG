from typing import Literal, Optional

from pydantic import BaseModel, Field


class RetrievalOptions(BaseModel):
    hybrid: bool = True
    rerank: bool = True
    top_k: int = Field(4, ge=1, le=20)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    history: list[Message] = []
    rewrite: bool = True
    use_threshold: bool = True
    threshold: float = Field(0.30, ge=0, le=1)
    retrieval: RetrievalOptions = RetrievalOptions()

    def to_settings(self) -> dict:
        return {"retrieval": self.retrieval.model_dump(), "rewrite": self.rewrite,
                "use_threshold": self.use_threshold, "threshold": self.threshold}


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    retrieval: RetrievalOptions = RetrievalOptions()


class Source(BaseModel):
    source: str
    chunk: int
    score: float
    text: str
    used: bool = True


class ChatResponse(BaseModel):
    answer: str
    answered: bool
    search_query: str
    sources: list[Source]


class EvalItem(BaseModel):
    question: str
    source: Optional[str] = None
    chunk: Optional[int] = None
    snippet: Optional[str] = None


class EvalRequest(BaseModel):
    items: list[EvalItem] = Field(..., min_length=1)
    retrieval: RetrievalOptions = RetrievalOptions()
