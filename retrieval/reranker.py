from sentence_transformers import CrossEncoder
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
