
import pymupdf
from docx import Document
from io import BytesIO


def extract_text_from_pdf(file):
    """Extract text from an uploaded PDF resume."""
    try:
        pdf_bytes = file.read()
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")

        text = "\n".join(page.get_text() for page in document)
        document.close()

        return text.strip()

    except Exception as error:
        raise ValueError(f"Could not read PDF: {error}")


def extract_text_from_docx(file):
    """Extract text from an uploaded DOCX resume."""
    try:
        docx_bytes = BytesIO(file.read())
        document = Document(docx_bytes)

        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        return "\n".join(paragraphs).strip()

    except Exception as error:
        raise ValueError(f"Could not read DOCX: {error}")


def extract_resume_text(file):
    """Choose the correct extractor based on file type."""
    filename = file.name.lower()

    if filename.endswith(".pdf"):
        return extract_text_from_pdf(file)

    elif filename.endswith(".docx"):
        return extract_text_from_docx(file)

    else:
        raise ValueError("Unsupported file format. Please upload PDF or DOCX.")
