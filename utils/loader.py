"""
Utility to load and extract text from a PDF file.
"""

from pypdf import PdfReader


def load_pdf(file_path: str) -> str:
    """
    Reads a PDF file and extracts text from all pages.

    Args:
        file_path (str): Absolute or relative path to the PDF file.

    Returns:
        str: Combined extracted text from all pages.
    """
    # Create a PdfReader object to read the file
    reader = PdfReader(file_path)

    # Initialize an empty string to store extracted text
    text = ""

    # Iterate through each page in the PDF
    for page_num, page in enumerate(reader.pages, start=1):

        # Extract text from the current page
        extracted = page.extract_text()

        # Only add text if extraction was successful
        if extracted:
            text += f"\n--- Page {page_num} ---\n"
            text += extracted

    # Return the full combined text
    return text


# if __name__ == "__main__":
#     # Provide the correct file path (use forward slashes or raw string)
#     FILE_PATH = (
#         "C:/Users/Harsha/Desktop/Harsha Workspace/"
#         "Micro Degree Practicals/RAG Impli/"
#         "hr_policy_detailed_5_pages.pdf"
#     )

#     # Load PDF and store extracted content
#     data = load_pdf(FILE_PATH)

#     # Print extracted content
#     print(data)

