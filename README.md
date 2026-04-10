# Scalable RAG Document Search System

A production-ready RAG system with FastAPI, Pinecone, and OpenAI.

## Features
- **Hybrid Retrieval**: BM25 + Pinecone Vector Search.
- **Reranking**: Cross-Encoder (`ms-marco-MiniLM-L-6-v2`).
- **Streaming**: Server-Sent Events (SSE).
- **Observability**: LangSmith integration.

## Setup
1. `python -m venv venv`
2. `source venv/bin/activate` (or `venv\Scripts\activate` on Windows)
3. `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and configure keys.
5. `uvicorn app.main:app --reload`
