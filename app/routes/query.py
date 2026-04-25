from fastapi import APIRouter, HTTPException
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
