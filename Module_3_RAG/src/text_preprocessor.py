
import re
import json
from pathlib import Path
from pdf_parser import extract_documents


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "data" / "processed"


def clean_text(text):
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Replace non-breaking spaces
    text = text.replace("\u00a0", " ")

    # Remove excessive horizontal whitespace
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces around line breaks
    text = re.sub(r" *\n *", "\n", text)

    # Remove excessive empty lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def preprocess_documents(documents):
    processed_documents = []

    for document in documents:
        cleaned_text = clean_text(document["text"])

        if cleaned_text:
            processed_documents.append({
                **document,
                "text": cleaned_text
            })

    return processed_documents


if __name__ == "__main__":
    documents = extract_documents()
    processed = preprocess_documents(documents)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "cleaned_documents.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            processed,
            file,
            ensure_ascii=False,
            indent=2
        )

    original_chars = sum(len(d["text"]) for d in documents)
    cleaned_chars = sum(len(d["text"]) for d in processed)

    print("\n" + "=" * 50)
    print(f"Original pages: {len(documents)}")
    print(f"Processed pages: {len(processed)}")
    print(f"Original characters: {original_chars}")
    print(f"Cleaned characters: {cleaned_chars}")
    print(f"Removed characters: {original_chars - cleaned_chars}")
    print(f"Saved to: {output_file}")

    if processed:
        print("\nSample cleaned text:")
        print(processed[0]["text"][:1000])
