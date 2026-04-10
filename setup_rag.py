import os

base_dir = "c:/Users/Aniket/Rag"
os.makedirs(base_dir, exist_ok=True)

files = {
    "requirements.txt": """fastapi>=0.103.0
uvicorn>=0.23.2
pydantic>=2.3.0
pydantic-settings>=2.0.3
openai>=1.3.0
pinecone-client>=3.0.0
langsmith>=0.0.63
sentence-transformers>=2.2.2
rank_bm25>=0.2.2
nltk>=3.8.1
PyMuPDF>=1.23.6
tqdm>=4.66.1
python-multipart>=0.0.6
python-dotenv>=1.0.0
sse-starlette>=1.6.5
scikit-learn>=1.3.0""",

    "app/__init__.py": "",
    "app/config.py": """import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "RAG System API"
    OPENAI_API_KEY: str = ""
    PINECONE_API_KEY: str = ""
    PINECONE_ENVIRONMENT: str = "us-east-1"
    PINECONE_INDEX_NAME: str = "rag-index"
    LANGCHAIN_TRACING_V2: str = "true"
    LANGCHAIN_ENDPOINT: str = "https://api.smith.langchain.com"
    LANGCHAIN_API_KEY: str = ""
    LANGCHAIN_PROJECT: str = "rag-production"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    LLM_MODEL: str = "gpt-4-turbo-preview"
    CROSS_ENCODER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    
    class Config:
        env_file = ".env"

settings = Settings()
""",
    "app/models/__init__.py": "",
    "app/models/schemas.py": """from pydantic import BaseModel, Field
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
""",
    "app/services/__init__.py": "",
    "app/services/observability.py": """import os
from langsmith import Client

def setup_langsmith():
    if os.environ.get("LANGCHAIN_API_KEY"):
        return Client()
    return None

client = setup_langsmith()
""",
    "app/services/llm.py": """from openai import AsyncOpenAI
from app.config import settings
from typing import List, Dict, AsyncGenerator
import json
from langsmith import traceable

client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

class LLMService:
    @staticmethod
    @traceable(name="rag_answer_generation")
    async def generate_streaming_response(query: str, context_docs: List[Dict]) -> AsyncGenerator[str, None]:
        context_str = "\\n\\n".join([f"Document {i+1}:\\n{doc['content']}" for i, doc in enumerate(context_docs)])
        system_prompt = (
            "You are a helpful and intelligent AI assistant. Use the following pieces of retrieved "
            "context to answer the user's question. If the answer is not in the context, say "
            "that you don't know, don't try to make up an answer."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\\n{context_str}\\n\\nQuestion: {query}"}
        ]
        
        sources_meta = [{"id": doc["id"], "score": doc.get("cross_encoder_score", doc.get("score")), "metadata": doc.get("metadata", {})} for doc in context_docs]
        yield f"data: {json.dumps({'type': 'sources', 'data': sources_meta})}\\n\\n"
        
        response = await client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=messages,
            stream=True,
            temperature=0.3
        )
        
        async for chunk in response:
            if chunk.choices[0].delta.content is not None:
                yield f"data: {json.dumps({'type': 'token', 'data': chunk.choices[0].delta.content})}\\n\\n"
                
        yield f"data: {json.dumps({'type': 'done'})}\\n\\n"
""",
    "ingestion/__init__.py": "",
    "ingestion/loader.py": """import fitz
from typing import List, Dict

class DocumentLoader:
    @staticmethod
    def load_pdf(file_path: str) -> str:
        text = ""
        try:
            with fitz.open(file_path) as doc:
                for page in doc:
                    text += page.get_text()
        except Exception as e:
            print(f"Error reading PDF {file_path}: {e}")
        return text

    @staticmethod
    def load_text(file_path: str) -> str:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
""",
    "ingestion/chunker.py": """import re
from typing import List

class TextChunker:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str) -> List[str]:
        words = text.split()
        chunks = []
        if not words: return chunks
        
        i = 0
        while i < len(words):
            chunk = " ".join(words[i:i + self.chunk_size])
            chunks.append(chunk)
            i += (self.chunk_size - self.chunk_overlap)
        return chunks
""",
    "ingestion/embedder.py": """from openai import AsyncOpenAI
from app.config import settings
from typing import List

client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

class Embedder:
    @staticmethod
    async def generate_embeddings(texts: List[str]) -> List[List[float]]:
        response = await client.embeddings.create(
            input=texts,
            model=settings.EMBEDDING_MODEL
        )
        return [data.embedding for data in response.data]
""",
    "retrieval/__init__.py": "",
    "retrieval/bm25_search.py": """from rank_bm25 import BM25Okapi
import pickle
import os
from typing import List, Dict, Any

class BM25Retriever:
    def __init__(self, index_path: str = "bm25_index.pkl"):
        self.index_path = index_path
        self.corpus: List[Dict[str, Any]] = []
        self.bm25 = None
        self._load_index()

    def _load_index(self):
        if os.path.exists(self.index_path):
            with open(self.index_path, "rb") as f:
                data = pickle.load(f)
                self.corpus = data["corpus"]
                self.bm25 = data["bm25"]

    def _save_index(self):
        with open(self.index_path, "wb") as f:
            pickle.dump({"corpus": self.corpus, "bm25": self.bm25}, f)

    def add_documents(self, documents: List[Dict[str, Any]]):
        self.corpus.extend(documents)
        tokenized_corpus = [doc["content"].lower().split() for doc in self.corpus]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self._save_index()

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.bm25: return []
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        top_n_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        results = []
        for idx in top_n_indices:
            doc = self.corpus[idx].copy()
            doc["score"] = scores[idx]
            results.append(doc)
        return results
""",
    "retrieval/vector_search.py": """from pinecone import Pinecone, ServerlessSpec
from app.config import settings
from typing import List, Dict, Any
from ingestion.embedder import Embedder

# Initialize safely to avoid import errors when api key is empty
pc = None
if settings.PINECONE_API_KEY:
    pc = Pinecone(api_key=settings.PINECONE_API_KEY)

class VectorRetriever:
    def __init__(self):
        self.index_name = settings.PINECONE_INDEX_NAME
        self.index = None
        if pc:
            self._ensure_index()
            self.index = pc.Index(self.index_name)

    def _ensure_index(self):
        if self.index_name not in pc.list_indexes().names():
            pc.create_index(
                name=self.index_name,
                dimension=1536,
                metric='cosine',
                spec=ServerlessSpec(
                    cloud='aws',
                    region=settings.PINECONE_ENVIRONMENT
                )
            )

    async def add_documents(self, ids: List[str], texts: List[str], metadata: List[Dict[str, Any]]):
        if not self.index: return
        embeddings = await Embedder.generate_embeddings(texts)
        vectors = []
        for id_, emb, meta, text in zip(ids, embeddings, metadata, texts):
            meta["text"] = text
            vectors.append({"id": id_, "values": emb, "metadata": meta})
            
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            self.index.upsert(vectors=vectors[i:i+batch_size])

    async def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.index: return []
        query_embedding = (await Embedder.generate_embeddings([query]))[0]
        result = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True
        )
        
        docs = []
        for match in result.matches:
            docs.append({
                "id": match.id,
                "score": match.score,
                "content": match.metadata.get("text", ""),
                "metadata": match.metadata
            })
        return docs
""",
    "retrieval/reranker.py": """from sentence_transformers import CrossEncoder
from app.config import settings
from typing import List, Dict, Any

class Reranker:
    def __init__(self):
        self.model = None

    def _load_model(self):
        if self.model is None:
            self.model = CrossEncoder(settings.CROSS_ENCODER_MODEL)

    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 3) -> List[Dict[str, Any]]:
        if not documents: return []
        self._load_model()
        pairs = [[query, doc["content"]] for doc in documents]
        scores = self.model.predict(pairs)
        
        for doc, score in zip(documents, scores):
            doc["cross_encoder_score"] = float(score)
            
        reranked_docs = sorted(documents, key=lambda x: x["cross_encoder_score"], reverse=True)
        return reranked_docs[:top_k]
""",
    "retrieval/hybrid.py": """from retrieval.bm25_search import BM25Retriever
from retrieval.vector_search import VectorRetriever
from retrieval.reranker import Reranker
from typing import List, Dict, Any

class HybridRetriever:
    def __init__(self):
        self.vector_retriever = VectorRetriever()
        self.bm25_retriever = BM25Retriever()
        self.reranker = Reranker()

    async def search(self, query: str, top_k: int = 10, rerank_k: int = 5, alpha: float = 0.5) -> List[Dict[str, Any]]:
        vector_results = await self.vector_retriever.search(query, top_k=top_k)
        bm25_results = self.bm25_retriever.search(query, top_k=top_k)

        def normalize(results, score_key="score"):
            if not results: return []
            scores = [r[score_key] for r in results]
            min_score, max_score = min(scores), max(scores)
            if max_score == min_score:
                for r in results: r["norm_score"] = 1.0
            else:
                for r in results: r["norm_score"] = (r[score_key] - min_score) / (max_score - min_score)
            return results

        vector_results = normalize(vector_results)
        bm25_results = normalize(bm25_results)

        merged_docs = {}
        for r in vector_results:
            merged_docs[r["id"]] = r
            merged_docs[r["id"]]["hybrid_score"] = r["norm_score"] * alpha

        for r in bm25_results:
            if r["id"] in merged_docs:
                merged_docs[r["id"]]["hybrid_score"] += r["norm_score"] * (1 - alpha)
            else:
                merged_docs[r["id"]] = r
                merged_docs[r["id"]]["hybrid_score"] = r["norm_score"] * (1 - alpha)

        hybrid_sorted = sorted(list(merged_docs.values()), key=lambda x: x["hybrid_score"], reverse=True)[:top_k]
        final_results = self.reranker.rerank(query, hybrid_sorted, top_k=rerank_k)
        
        for doc in final_results:
            if "metadata" not in doc:
                doc["metadata"] = {}
        return final_results
""",
    "ingestion/pipeline.py": """from ingestion.loader import DocumentLoader
from ingestion.chunker import TextChunker
from retrieval.vector_search import VectorRetriever
from retrieval.bm25_search import BM25Retriever
from app.config import settings
import os
import uuid

class IngestionPipeline:
    def __init__(self):
        self.chunker = TextChunker(chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP)
        self.vector_retriever = VectorRetriever()
        self.bm25_retriever = BM25Retriever()

    async def process_file(self, file_path: str, source_metadata: dict):
        if file_path.endswith(".pdf"):
            text = DocumentLoader.load_pdf(file_path)
        else:
            text = DocumentLoader.load_text(file_path)
            
        chunks = self.chunker.chunk_text(text)
        if not chunks: return 0
            
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadata = [{"source": source_metadata.get("filename", file_path), "chunk_index": i} for i in range(len(chunks))]
        
        await self.vector_retriever.add_documents(ids, chunks, metadata)
        
        bm25_docs = [{"id": id_, "content": chunk, "metadata": meta} for id_, chunk, meta in zip(ids, chunks, metadata)]
        self.bm25_retriever.add_documents(bm25_docs)
        
        return len(chunks)
""",
    "app/routes/__init__.py": "",
    "app/routes/query.py": """from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from app.models.schemas import QueryRequest
from retrieval.hybrid import HybridRetriever
from app.services.llm import LLMService
import time
from langsmith import traceable

router = APIRouter()
hybrid_retriever = HybridRetriever()

@router.post("/query")
@traceable(name="rag_query_endpoint")
async def handle_query(request: QueryRequest):
    try:
        start_time = time.time()
        results = await hybrid_retriever.search(
            query=request.query, 
            top_k=request.top_k, 
            rerank_k=request.rerank_k,
            alpha=request.hybrid_alpha
        )
        print(f"Retrieval took {time.time() - start_time:.2f}s")
        
        generator = LLMService.generate_streaming_response(request.query, results)
        return StreamingResponse(generator, media_type="text/event-stream")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
""",
    "app/routes/ingest.py": """from fastapi import APIRouter, UploadFile, File, BackgroundTasks, HTTPException
from app.models.schemas import IngestResponse
from ingestion.pipeline import IngestionPipeline
import os
import shutil

router = APIRouter()
pipeline = IngestionPipeline()
UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

async def process_upload_background(file_path: str, filename: str):
    try:
        await pipeline.process_file(file_path, {"filename": filename})
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

@router.post("/ingest", response_model=IngestResponse)
async def ingest_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not file.filename.endswith(('.txt', '.pdf')):
        raise HTTPException(status_code=400, detail="Only .txt and .pdf files are supported")
        
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    background_tasks.add_task(process_upload_background, file_path, file.filename)
    
    return IngestResponse(
        status="processing",
        message=f"Document {file.filename} queued for ingestion.",
        total_chunks=0
    )
""",
    "app/main.py": """from fastapi import FastAPI
from app.routes import query, ingest
from app.config import settings

app = FastAPI(
    title=settings.PROJECT_NAME,
    description="A Production-ready RAG API using Pinecone, FastAPI, and OpenAI.",
    version="1.0.0"
)

app.include_router(query.router, tags=["Query"])
app.include_router(ingest.router, tags=["Ingestion"])

@app.get("/health")
def health_check():
    return {"status": "healthy"}
""",
    "evaluation/__init__.py": "",
    "evaluation/metrics.py": """from typing import List

def calculate_recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    if not relevant_ids: return 0.0
    retrieved_k = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    intersection = retrieved_k.intersection(relevant_set)
    return len(intersection) / len(relevant_set)

def calculate_mrr(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    relevant_set = set(relevant_ids)
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_set:
            return 1.0 / (i + 1)
    return 0.0
""",
    "evaluation/eval_script.py": """import asyncio
from retrieval.hybrid import HybridRetriever
from evaluation.metrics import calculate_recall_at_k, calculate_mrr

async def evaluate():
    retriever = HybridRetriever()
    dataset = [
        {"query": "What is the core architecture?", "relevant_ids": ["doc_1", "doc_2"]}
    ]
    
    total_recall = 0
    total_mrr = 0
    
    print(f"Evaluating {len(dataset)} queries...")
    for idx, data in enumerate(dataset):
        query = data["query"]
        relevant_ids = data["relevant_ids"]
        
        results = await retriever.search(query, top_k=10, rerank_k=5)
        retrieved_ids = [doc["id"] for doc in results]
        
        recall = calculate_recall_at_k(retrieved_ids, relevant_ids, k=5)
        mrr = calculate_mrr(retrieved_ids, relevant_ids)
        
        total_recall += recall
        total_mrr += mrr
        print(f"Query {idx+1}: Recall@5={recall:.2f}, MRR={mrr:.2f}")
        
    print(f"Average Recall@5: {total_recall / len(dataset):.4f}")
    print(f"Average MRR: {total_mrr / len(dataset):.4f}")

if __name__ == "__main__":
    asyncio.run(evaluate())
""",
    ".env.example": """OPENAI_API_KEY=your_openai_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_ENVIRONMENT=us-east-1
PINECONE_INDEX_NAME=rag-index
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=rag-production
""",
    "Dockerfile": """FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y build-essential curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
""",
    "README.md": """# Scalable RAG Document Search System

A production-ready RAG system with FastAPI, Pinecone, and OpenAI.

## Features
- **Hybrid Retrieval**: BM25 + Pinecone Vector Search.
- **Reranking**: Cross-Encoder (`ms-marco-MiniLM-L-6-v2`).
- **Streaming**: Server-Sent Events (SSE).
- **Observability**: LangSmith integration.

## Setup
1. `python -m venv venv`
2. `source venv/bin/activate` (or `venv\\Scripts\\activate` on Windows)
3. `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and configure keys.
5. `uvicorn app.main:app --reload`
"""
}

for rel_path, content in files.items():
    abs_path = os.path.join(base_dir, rel_path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with open(abs_path, "w", encoding="utf-8") as f:
        f.write(content)
print("Project structure generated successfully!")
