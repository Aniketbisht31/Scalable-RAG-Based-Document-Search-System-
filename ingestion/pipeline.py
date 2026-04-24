from ingestion.loader import DocumentLoader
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
