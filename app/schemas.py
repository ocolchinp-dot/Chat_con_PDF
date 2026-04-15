from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    openai_configured: bool


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    pages: int
    chunks: int
    message: str


class ChatRequest(BaseModel):
    document_id: str = Field(min_length=1)
    question: str = Field(min_length=3, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=8)


class RetrievedChunk(BaseModel):
    chunk_id: int
    page_number: int
    score: float
    text: str


class ChatResponse(BaseModel):
    answer: str
    used_context: bool
    warning: str | None = None
    retrieved_chunks: list[RetrievedChunk]
