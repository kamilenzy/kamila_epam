
from pathlib import Path
import pymupdf


BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = BASE_DIR / "data" / "regulations"


def extract_documents():
    documents = []

    pdf_files = sorted(PDF_DIR.glob("*.pdf"))

    for pdf_path in pdf_files:
        print(f"\nProcessing: {pdf_path.name}")

        with pymupdf.open(pdf_path) as pdf:
            print(f"Pages: {len(pdf)}")

            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text(sort=True).strip()

                if text:
                    documents.append({
                        "source": pdf_path.name,
                        "page": page_number,
                        "text": text
                    })
                else:
                    print(f"Warning: No text on page {page_number}")

    return documents


if __name__ == "__main__":
    documents = extract_documents()

    print("\n" + "=" * 50)
    print(f"PDF files found: {len(list(PDF_DIR.glob('*.pdf')))}")
    print(f"Pages extracted: {len(documents)}")
    print(f"Total characters: {sum(len(d['text']) for d in documents)}")

    if documents:
        print("\nSample extracted text:")
        print(f"Source: {documents[0]['source']}")
        print(f"Page: {documents[0]['page']}")
        print(documents[0]["text"][:1000])
