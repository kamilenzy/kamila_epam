
import json
import re
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


def split_text(text, chunk_size=CHUNK_SIZE,
               overlap=CHUNK_OVERLAP):

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk overlap")

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            # Prefer paragraph, sentence or word boundaries
            for separator in ["\n\n", "\n", ". ", "; ", " "]:
                split_point = text.rfind(
                    separator,
                    start + chunk_size // 2,
                    end
                )

                if split_point != -1:
                    end = split_point + len(separator)
                    break

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        # Preserve overlap without starting mid-word
        next_start = max(start + 1, end - overlap)

        while (
            next_start < end
            and not text[next_start - 1].isspace()
        ):
            next_start += 1

        start = next_start

    return chunks


def create_chunks(documents):
    all_chunks = []

    for document in documents:
        text_chunks = split_text(document["text"])

        for index, text in enumerate(text_chunks, start=1):

            chunk_id = (
                f"{document['source']}"
                f"_p{document['page']}"
                f"_c{index}"
            )

            all_chunks.append({
                "chunk_id": chunk_id,
                "source": document["source"],
                "page": document["page"],
                "chunk_index": index,
                "text": text
            })

    return all_chunks


if __name__ == "__main__":

    input_file = DATA_DIR / "cleaned_documents.json"

    with open(input_file, "r", encoding="utf-8") as file:
        documents = json.load(file)

    chunks = create_chunks(documents)

    output_file = DATA_DIR / "chunks.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    lengths = [len(c["text"]) for c in chunks]

    print("=" * 50)
    print(f"Input pages: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Chunk size: {CHUNK_SIZE}")
    print(f"Chunk overlap: {CHUNK_OVERLAP}")

    if lengths:
        print(f"Average chunk length: {sum(lengths)/len(lengths):.1f}")
        print(f"Minimum chunk length: {min(lengths)}")
        print(f"Maximum chunk length: {max(lengths)}")

    print(f"Saved to: {output_file}")

    if chunks:
        print("\nSample chunk:")
        print(json.dumps(
            chunks[len(chunks) // 2],
            ensure_ascii=False,
            indent=2
        ))
