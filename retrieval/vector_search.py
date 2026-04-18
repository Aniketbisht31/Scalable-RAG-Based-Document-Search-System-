from pinecone import Pinecone, ServerlessSpec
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
