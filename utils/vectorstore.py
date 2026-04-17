"""
Qdrant Vector Database Utility Module.

This module provides helper functions for:
1. Creating or recreating a Qdrant collection.
2. Inserting document chunks with their embedding vectors.

These vectors are used for semantic similarity search in a
Retrieval-Augmented Generation (RAG) pipeline.
"""

import uuid
from typing import List

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct


def setup_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int
) -> None:
    """
    Create or recreate a vector collection in Qdrant.

    Args:
        client (QdrantClient):
            Active Qdrant client connection.

        collection_name (str):
            Name of the collection where embeddings will be stored.

        vector_size (int):
            Dimension of the embedding vectors
            (example: 768 for nomic-embed-text).

    Returns:
        None

    Description:
        This function initializes a collection in Qdrant with a
        specific vector size and similarity metric.
    """

    client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE
        )
    )


def ingest_chunks(
    client: QdrantClient,
    collection_name: str,
    chunks: List[str],
    embeddings: List[List[float]]
) -> None:
    """
    Insert document chunks and their embeddings into Qdrant.

    Args:
        client (QdrantClient):
            Active Qdrant client connection.

        collection_name (str):
            Target collection name.

        chunks (List[str]):
            List of document chunks generated during the chunking stage.

        embeddings (List[List[float]]):
            List of embedding vectors corresponding to each chunk.

    Returns:
        None

    Description:
        Each chunk is stored as a vector point in Qdrant with:
        - Unique ID
        - Embedding vector
        - Payload metadata (original text chunk)

        These stored vectors enable semantic similarity search.
    """

    points: List[PointStruct] = []

    for chunk, vector in zip(chunks, embeddings):

        point = PointStruct(
            id=str(uuid.uuid4()),   # Generate unique identifier
            vector=vector,          # Embedding vector representation
            payload={"text": chunk} # Store original text as metadata
        )

        points.append(point)

    # Insert vectors into Qdrant collection
    client.upsert(
        collection_name=collection_name,
        points=points
    )


     # (1234,Integrity – We act with honesty and transparency in all professional dealings,0.324)
    # Based on the cosine simalirity the chunks will be picked up
    #768 dimnesions refer to defining your chunks in 768d