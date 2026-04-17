"""
RAG Data Ingestion Pipeline.

This script performs the end-to-end data ingestion process for a
Retrieval-Augmented Generation (RAG) system.

Pipeline Steps:
1. Load configuration from YAML.
2. Load the source PDF document.
3. Preprocess the text.
4. Split the text into chunks.
5. Generate embeddings using Ollama.
6. Store embeddings in Qdrant vector database.

The stored vectors enable semantic search for downstream
LLM question answering.
"""

import yaml
from qdrant_client import QdrantClient

from utils.loader import load_pdf
from utils.preprocessing import preprocess
from utils.chunking import chunk_text
from utils.embedding import generate_embeddings
from utils.vectorstore import setup_collection, ingest_chunks


# Path to the source document
PDF_PATH = "/Users/pranav/Documents/GenAI Feb/Rag/hr_policy_detailed_5_pages.pdf"
PDF_PATH = "C:\\Users\\Harsha\\OneDrive\\Desktop\\Harsha Workspace\\Micro Degree Practicals\\RAG Impli\\hr_policy_detailed_5_pages.pdf"


def load_config() -> dict:
    """
    Load configuration parameters from YAML file.

    Returns:
        dict: Configuration dictionary containing
              Qdrant and Ollama settings.
    """

    with open("config.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def main() -> None:
    """
    Execute the RAG ingestion workflow.

    Steps performed:
    1. Load configuration
    2. Read the PDF document
    3. Clean and preprocess text
    4. Split text into chunks
    5. Generate embeddings
    6. Store vectors in Qdrant
    """

    # Load project configuration
    config = load_config()

    print("Loading PDF...")
    raw_text = load_pdf(PDF_PATH)

    print("Preprocessing text...")
    cleaned_text = preprocess(raw_text)

    print("Chunking document...")
    chunks = chunk_text(cleaned_text)

    print("Total chunks generated:", len(chunks))

    print("Generating embeddings using Ollama...")
    embeddings = generate_embeddings(
        chunks,
        config["ollama"]["embedding_model"]
    )

    print("Connecting to Qdrant vector database...")
    client = QdrantClient(
        host=config["qdrant"]["host"],
        port=config["qdrant"]["port"]
    )

    # Create or recreate the vector collection
    setup_collection(
        client,
        config["qdrant"]["collection_name"],
        config["qdrant"]["vector_size"]
    )

    print("Ingesting vectors into Qdrant...")
    ingest_chunks(
        client,
        config["qdrant"]["collection_name"],
        chunks,
        embeddings
    )

    print("Ingestion completed successfully.")


if __name__ == "__main__":
    main()