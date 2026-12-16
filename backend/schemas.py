from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .transformations import Strategy


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]
    method: Literal["dense", "bm25", "bm25_lemma", "hybrid", "hybrid_lemma"] = "hybrid_lemma"
    strategy: Strategy = "original"
    rerank: bool = True
    depth: Literal[3, 5, 8, 12] = 5
    backend: Literal["numpy", "faiss", "qdrant"] = "numpy"
    category: str | None = Field(default=None, max_length=50)
    max_level: int | None = Field(default=None, ge=1, le=5)
