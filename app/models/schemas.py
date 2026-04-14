from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class QueryRequest(BaseModel):
    query: str = Field(..., description="The user's search query")
    top_k: int = Field(5, description="Number of documents to retrieve initially")
    rerank_k: int = Field(3, description="Number of documents after reranking")
    hybrid_alpha: float = Field(0.5, description="Weight between dense (1.0) and sparse (0.0)")

class SourceDocument(BaseModel):
    id: str
    content: str
    metadata: Dict[str, Any]
    score: float

class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceDocument]

class IngestResponse(BaseModel):
    status: str
    message: str
    total_chunks: int
