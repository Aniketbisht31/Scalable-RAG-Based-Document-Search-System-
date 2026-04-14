import os
from langsmith import Client

def setup_langsmith():
    if os.environ.get("LANGCHAIN_API_KEY"):
        return Client()
    return None

client = setup_langsmith()
