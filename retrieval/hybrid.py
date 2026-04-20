from retrieval.bm25_search import BM25Retriever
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
