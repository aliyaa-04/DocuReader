
from pypdf import PdfReader


def extract_pages(uploaded_file) -> list[dict]:
    """
    Extract text from a PDF while preserving page numbers.
    """

    pdf_reader = PdfReader(uploaded_file)
    pages = []

    for page_number, page in enumerate(
        pdf_reader.pages, start=1
    ):
        page_text = page.extract_text()

        if page_text and page_text.strip():
            pages.append({
                "page_number": page_number,
                "text": page_text
            })

    return pages
