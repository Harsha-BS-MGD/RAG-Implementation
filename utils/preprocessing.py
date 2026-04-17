"""
Text preprocessing utilities for RAG / embedding pipelines.
"""

import re


def preprocess(text: str) -> str:
    """
    Clean and normalize text for better embeddings.

    Steps performed:
    1. Replace newline characters with spaces.
    2. Remove extra whitespace.
    3. Strip leading and trailing spaces.

    Args:
        text (str): Raw input text.

    Returns:
        str: Cleaned and normalized text.
    """
    # Replace newline characters with a single space
    text = text.replace("\n", " ")

    # Replace multiple whitespace characters with a single space
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing whitespace
    text = text.strip()

    return text


# if __name__ == "__main__":
#     SAMPLE_TEXT = "This is a\n\nsample     text.   "

#     CLEANED_TEXT = preprocess(SAMPLE_TEXT)

#     print("Original:", SAMPLE_TEXT)
#     print("Cleaned :", CLEANED_TEXT)








#i/p
#Hello
#World from Microdegree

#o/p
#Hello world from Microdegree

#i/p
#Hello    World from Microdegree
#0/p 
#Hello World from Microdegree


#i/p
#    Hello world from Microdegree    This starts a new paragraph
#o/p 
#Hello world from Microdegree