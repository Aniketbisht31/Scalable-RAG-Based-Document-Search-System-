from fastapi import FastAPI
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
