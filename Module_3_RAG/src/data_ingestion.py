
import time
from collections import Counter

from pdf_parser import extract_documents
from text_preprocessor import preprocess_documents
from chunker import create_chunks
from embedding_client import EmbeddingClient
from vector_store import VectorStore


def ingest_data():

    start_time = time.perf_counter()

    # Step 1: Extract PDF documents
    print("\n[1/5] Extracting PDF documents...")
    documents = extract_documents()

    if not documents:
        raise ValueError("No documents found")

    # Step 2: Clean extracted text
    print("\n[2/5] Preprocessing documents...")
    processed = preprocess_documents(documents)

    # Step 3: Create chunks
    print("\n[3/5] Creating chunks...")
    chunks = create_chunks(processed)

    if not chunks:
        raise ValueError("No chunks created")

    print(f"Total chunks: {len(chunks)}")

    # Step 4: Generate embeddings
    print("\n[4/5] Generating embeddings...")
    embedding_client = EmbeddingClient()

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_client.embed_documents(texts)

    print(f"Embeddings generated: {len(embeddings)}")
    print(f"Embedding dimensions: {len(embeddings[0])}")

    # Step 5: Store data in ChromaDB
    print("\n[5/5] Storing chunks in ChromaDB...")
    store = VectorStore()

    # Rebuild the collection to avoid outdated chunks
    store.reset()

    batch_size = 100

    for start in range(0, len(chunks), batch_size):
        end = start + batch_size

        store.add_chunks(
            chunks[start:end],
            embeddings[start:end]
        )

    elapsed_time = time.perf_counter() - start_time

    # Print ingestion statistics
    print("\n" + "=" * 60)
    print("DATA INGESTION REPORT")
    print("=" * 60)

    sources = Counter(c["source"] for c in chunks)

    print(f"PDF documents: {len(sources)}")
    print(f"Extracted pages: {len(documents)}")
    print(f"Processed pages: {len(processed)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Stored chunks: {store.count()}")
    print(f"Embedding dimensions: {len(embeddings[0])}")
    print(f"Execution time: {elapsed_time:.2f} seconds")

    print("\nChunks per document:")

    for source, count in sorted(sources.items()):
        print(f"  {source}: {count}")

    if store.count() != len(chunks):
        raise RuntimeError("Stored chunks count mismatch")

    print("\nData ingestion completed successfully!")


if __name__ == "__main__":
    ingest_data()
