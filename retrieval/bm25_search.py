from rank_bm25 import BM25Okapi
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
