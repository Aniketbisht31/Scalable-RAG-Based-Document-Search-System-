import asyncio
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
