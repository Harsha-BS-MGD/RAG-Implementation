"""
Embedding generation module for RAG pipeline.

This module communicates with the Ollama embedding API to convert
text chunks into numerical vector representations. These vectors
are later stored in a vector database (e.g., Qdrant) for semantic search.
"""

from typing import List
import requests

# Ollama embedding API endpoint
OLLAMA_URL = "http://localhost:11434/api/embeddings"


def generate_embeddings(chunks: List[str], model: str) -> List[List[float]]:
    """
    Generate embedding vectors for a list of text chunks.

    Args:
        chunks (List[str]):
            List of text segments obtained after document chunking.

        model (str):
            Name of the embedding model used by Ollama
            (example: "nomic-embed-text").

    Returns:
        List[List[float]]:
            List of embedding vectors corresponding to each chunk.

    Raises:
        Exception:
            If the Ollama API fails to return an embedding.

    Description:
        Sends each text chunk to the Ollama embeddings API
        and retrieves its vector representation.
    """

    vectors: List[List[float]] = []

    for chunk in chunks:

        # Send chunk to Ollama embedding API
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": chunk
            },
            timeout=30
        )

        # Convert API response to JSON
        data = response.json()

        # Validate that embedding exists in response
        if "embedding" not in data:
            print("Ollama response error:", data)
            raise Exception("Embedding not returned from Ollama API")

        # Append embedding vector to list
        vectors.append(data["embedding"])

    return vectors


# if __name__ == "__main__":
#     SAMPLE_CHUNKS = [
#         "Artificial Intelligence is transforming industries.",
#         "Machine learning enables systems to learn from data."
#     ]

#     MODEL_NAME = "nomic-embed-text"

#     EMBEDDINGS = generate_embeddings(SAMPLE_CHUNKS, MODEL_NAME)

#     print("Generated Embeddings Count:", len(EMBEDDINGS))



#Embedding model = nomic-embed-text    
#1. Integrity – We act with honesty and transparency in all professional dealings, 0.324
#2. Ownership – Employees are encouraged to take responsibility beyond assigned tasks.