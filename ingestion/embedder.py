from openai import AsyncOpenAI
from app.config import settings
from typing import List

client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

class Embedder:
    @staticmethod
    async def generate_embeddings(texts: List[str]) -> List[List[float]]:
        response = await client.embeddings.create(
            input=texts,
            model=settings.EMBEDDING_MODEL
        )
        return [data.embedding for data in response.data]
