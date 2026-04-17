"""
Text chunking utility for RAG pipelines.
This module splits large text into smaller overlapping chunks
for better embedding and retrieval.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_text(text: str) -> list[str]:
    """
    Split a large text into smaller overlapping chunks.

    Chunking is necessary for LLM and embedding models because
    they have token limits and work better with smaller text segments.

    Args:
        text (str): The input text that needs to be split.

    Returns:
        list[str]: A list containing smaller text chunks.
    """

    # Initialize the recursive text splitter with configuration
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,      # Maximum number of characters in each chunk
        chunk_overlap=100    # Number of overlapping characters between chunks
    )

    # Split the text into chunks
    chunks = splitter.split_text(text)

    # Return the generated chunks
    return chunks


if __name__ == "__main__":
    SAMPLE_TEXT = (
        "Artificial Intelligence is transforming industries by enabling "
        "machines to learn from data and perform tasks that previously "
        "required human intelligence."
    )

    RESULT = chunk_text(SAMPLE_TEXT)

    print("Generated Chunks:")
    for i, chunk  in enumerate (RESULT):
        print(i)
        print(chunk)



#Kubernetes is a container orchestration platform widely used in cloud native applications.
#It helps automate deployment, scaling and management of containers.

#chunk1 = Kubernetes is a container orchestration platform
#chunk2 = orchestration platform widely used in cloud native
#chunk3 = in cloud native applications.It helps automate


#first breakdown with Recursive text splitter and then apply the concept of slidng window

#Kubernetes is a container orchestration platform,

# widely used in cloud native applications.

#It helps automate deployment, scaling and management of containers.