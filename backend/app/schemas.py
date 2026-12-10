from pydantic import BaseModel, Field
from typing import Optional

class IngestRequest(BaseModel):
    text: str = Field(min_length=20, max_length=500_000)
    title: str = Field(default="Pasted text", max_length=200)

class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2_000)

class Source(BaseModel):
    citation_id: int
    title: str
    section: str
    position: int
    text: str
    score: float

class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    latency_ms: int
    input_tokens_estimate: int
    output_tokens_estimate: int
    cost_estimate_usd: float
    retrieved_count: int
    reranked_count: int
    abstained: bool
