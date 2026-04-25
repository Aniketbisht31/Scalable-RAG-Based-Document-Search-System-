from openai import AsyncOpenAI
from app.config import settings
from typing import List, Dict, AsyncGenerator
import json
from langsmith import traceable

client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

class LLMService:
    @staticmethod
    @traceable(name="rag_answer_generation")
    async def generate_streaming_response(query: str, context_docs: List[Dict]) -> AsyncGenerator[str, None]:
        context_str = "\n\n".join([f"Document {i+1}:\n{doc['content']}" for i, doc in enumerate(context_docs)])
        system_prompt = (
            "You are a helpful and intelligent AI assistant. Use the following pieces of retrieved "
            "context to answer the user's question. If the answer is not in the context, say "
            "that you don't know, don't try to make up an answer."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Context:\n{context_str}\n\nQuestion: {query}"}
        ]
        
        sources_meta = [{"id": doc["id"], "score": doc.get("cross_encoder_score", doc.get("score")), "metadata": doc.get("metadata", {})} for doc in context_docs]
        yield f"data: {json.dumps({'type': 'sources', 'data': sources_meta})}\n\n"
        
        response = await client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=messages,
            stream=True,
            temperature=0.3
        )
        
        async for chunk in response:
            if chunk.choices[0].delta.content is not None:
                yield f"data: {json.dumps({'type': 'token', 'data': chunk.choices[0].delta.content})}\n\n"
                
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
