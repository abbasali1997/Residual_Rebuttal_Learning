import re
import fitz  # PyMuPDF
from numpy import number
import argparse
from pathlib import Path
import json
from tqdm import tqdm

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF using PyMuPDF."""
    doc = fitz.open(pdf_path)
    text = []
    for page in doc:
        text.append(page.get_text("text"))
    doc.close()
    return "\n".join(text)

def clean_text(text: str) -> str:
    """Basic cleanup for extracted PDF text."""
    text = text.replace("\r", "\n")
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text


def get_text_from_pdf(pdf_path: str, words_count: int) -> str:
    text = extract_text_from_pdf(pdf_path)
    text = clean_text(text)

    # Find the start of the abstract
    match = re.search(r'\babstract\b', text, re.IGNORECASE)
    if match:
        text = text[match.start():]

    return " ".join(text.split()[:words_count])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, help="train or test", default="test")
    args = parser.parse_args()

    split = args.split.lower()

    file_path = Path(f"data/{split}/papers_without_rebuttals.json")

    if file_path.exists():
        with file_path.open("r") as f:
            review_data = json.load(f)
    else:
        raise FileNotFoundError(f"File not found: {file_path}")

    download_path = Path(f"data/papers_pdfs/{split}")

    if not download_path.exists():
        download_path.mkdir()

    for i, paper in enumerate(tqdm(review_data, desc="Processing PDFs")):
        forum_id = paper["paper_id"]
        if not forum_id:
            print(f"Skipping item {i}: missing paper_id")
            review_data[i]["content"] = ""
            continue

        paper_pdf_path = download_path / f"{forum_id}.pdf"

        if not paper_pdf_path.exists():
            print(f"Missing PDF: {paper_pdf_path}")
            review_data[i]["content"] = ""
            continue

        try:
            pdf_text = get_text_from_pdf(str(paper_pdf_path), 1000)
            review_data[i]["content"] = pdf_text if pdf_text is not None else ""
        except Exception as e:
            print(f"Error reading {paper_pdf_path}: {e}")
            review_data[i]["content"] = ""

    # Update json
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(review_data, file, ensure_ascii=False, indent=2)

