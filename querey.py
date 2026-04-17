"""
RAG Query Pipeline.

This script performs the query phase of a Retrieval-Augmented Generation (RAG)
system. It retrieves relevant document chunks from a Qdrant vector database
and uses an Ollama LLM to generate answers based on that context.

Pipeline Steps:
1. Load configuration.
2. Convert user question into embedding.
3. Perform similarity search in Qdrant.
4. Retrieve relevant chunks as context.
5. Send context + question to LLM.
6. Generate final answer.
"""

from typing import Dict, List
import yaml
import requests
from qdrant_client import QdrantClient


# Ollama API endpoints
OLLAMA_URL = "http://localhost:11434/api/generate"
EMBED_URL = "http://localhost:11434/api/embeddings"


def load_config() -> Dict:
    """
    Load configuration values from YAML file.

    Returns:
        Dict: Dictionary containing configuration for Qdrant and Ollama.
    """
    with open("config.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def embed_query(query: str, model: str) -> List[float]:
    """
    Convert a user query into an embedding vector.

    Args:
        query (str): User question.
        model (str): Embedding model name.

    Returns:
        List[float]: Embedding vector representation of the query.
    """

    response = requests.post(
        EMBED_URL,
        json={
            "model": model,
            "prompt": query
        },
        timeout=30
    )

    data = response.json()

    if "embedding" not in data:
        raise Exception(f"Ollama embedding error: {data}")

    return data["embedding"]


def ask_llm(context: str, question: str, model: str) -> str:
    """
    Send retrieved context and user question to the LLM.

    Args:
        context (str): Retrieved document chunks.
        question (str): User question.
        model (str): LLM model name.

    Returns:
        str: Generated answer from the LLM.
    """

    prompt = f"""
You are an HR assistant.

Use the provided context to answer the question.

Context:
{context}

Question:
{question}

Instructions:
- Answer only using the information present in the context.
- Do not add unrelated information.
- Respond clearly and concisely.
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False
        },
        timeout=60
    )

    data = response.json()

    if "response" not in data:
        raise Exception(f"Ollama generation error: {data}")

    return data["response"]


def main() -> None:
    """
    Execute the RAG query workflow.

    Steps:
    1. Load configuration
    2. Accept user question
    3. Generate query embedding
    4. Perform vector similarity search
    5. Retrieve relevant chunks
    6. Generate final answer via LLM
    """

    config = load_config()

    # Connect to Qdrant vector database
    client = QdrantClient(
        host=config["qdrant"]["host"],
        port=config["qdrant"]["port"]
    )

    # Accept user question
    question = input("\nAsk a question: ")

    # Convert question into embedding vector
    query_vector = embed_query(
        question,
        config["ollama"]["embedding_model"]
    )

    print("conversion done # 3")
    print("#################################################")
    print(query_vector)
    print("##################################################") 
    
    # Perform similarity search in Qdrant
    results = client.query_points(
        collection_name=config["qdrant"]["collection_name"],
        query=query_vector,
        limit=3
    )

    # Extract retrieved document chunks
    context = "\n".join(
        point.payload["text"] for point in results.points
    )

    print("\nRetrieved Context:\n")
    print(context)

    # Generate answer using LLM
    answer = ask_llm(
        context,
        question,
        config["ollama"]["llm_model"]
    )

    print("\nAnswer:\n")
    print(answer)


if __name__ == "__main__":
    main()