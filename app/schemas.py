from pydantic import BaseModel, Field
from typing import List, Optional, Any


class DocumentOut(BaseModel):
    id: str
    name: str
    status: str
    page_count: int


class UploadResponse(BaseModel):
    document: DocumentOut
    job_id: str
    duplicate: bool = False


class StatusResponse(BaseModel):
    document_id: str
    status: str
    page_count: int
    chunk_count: int
    error: Optional[str] = None


class QueryRequest(BaseModel):
    document_id: str
    question: str = Field(min_length=1)
    top_k: Optional[int] = None


class Citation(BaseModel):
    source_id: str
    document_id: str
    document_name: str
    page_start: int
    page_end: int
    chunk_id: str
    snippet: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    confidence: float
    citations: List[Citation]
    retrieved: List[dict[str, Any]] = []
