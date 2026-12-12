import json
import shutil
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR.parent / "Module_3_RAG"

EXPECTED_DOCUMENTS = 8
EXPECTED_CHUNKS = 353


def copy_directory(name):

    source = SOURCE_DIR / name
    destination = BASE_DIR / name

    if destination.exists():
        print(f"[SKIP] {name} already exists")
        return

    if not source.is_dir():
        raise FileNotFoundError(
            f"Source directory not found: {source}"
        )

    shutil.copytree(source, destination)

    print(f"[OK] Copied {name}")


def verify_knowledge_base():

    pdf_dir = BASE_DIR / "data" / "regulations"

    pdf_files = list(pdf_dir.glob("*.pdf"))

    chunks_path = (
        BASE_DIR / "data" / "processed" / "chunks.json"
    )

    with open(chunks_path, encoding="utf-8") as file:
        chunks = json.load(file)

    print(f"PDF documents: {len(pdf_files)}")
    print(f"JSON chunks: {len(chunks)}")

    if len(pdf_files) != EXPECTED_DOCUMENTS:
        raise RuntimeError("Unexpected PDF document count")

    if len(chunks) != EXPECTED_CHUNKS:
        raise RuntimeError("Unexpected JSON chunk count")

    sys.path.insert(0, str(BASE_DIR / "src"))

    from vector_store import VectorStore

    store = VectorStore()

    stored = store.collection.get(
        include=["documents"]
    )

    expected = {
        chunk["chunk_id"]: chunk["text"]
        for chunk in chunks
    }

    actual = dict(zip(
        stored["ids"],
        stored["documents"]
    ))

    print(f"Vector database chunks: {len(actual)}")

    if expected != actual:
        raise RuntimeError(
            "Vector database and JSON chunks do not match"
        )

    print("Chunk IDs and content: IDENTICAL")


def main():

    print("=" * 60)
    print("SDU AI ACADEMIC ADVISOR")
    print("MODULE 4 — PROJECT SETUP")
    print("=" * 60)

    copy_directory("data")
    copy_directory("chroma_db")

    print("\nVerifying knowledge base...")

    verify_knowledge_base()

    print("\n" + "=" * 60)
    print("PROJECT SETUP COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nRun the application:")
    print("python -m streamlit run app.py")

    print("\nRun the caching benchmark:")
    print("python evaluation/evaluate_cache.py")


if __name__ == "__main__":
    main()