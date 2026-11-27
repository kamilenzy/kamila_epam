
from pathlib import Path
import chromadb


BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "sdu_regulations"


class VectorStore:

    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=str(DB_DIR)
        )

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None
        )

    def add_chunks(self, chunks, embeddings):

        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count mismatch")

        self.collection.upsert(
            ids=[c["chunk_id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            embeddings=embeddings,
            metadatas=[
                {
                    "source": c["source"],
                    "page": c["page"],
                    "chunk_index": c["chunk_index"]
                }
                for c in chunks
            ]
        )

    def search(self, query_embedding, top_k=5):

        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

    def count(self):
        return self.collection.count()

    def get_statistics(self):
        data = self.collection.get(
            include=["metadatas"]
        )

        metadatas = data["metadatas"] or []

        documents = set()
        pages = set()

        for metadata in metadatas:
            source = metadata["source"]
            page = metadata["page"]

            documents.add(source)
            pages.add((source, page))

        return {
            "documents": len(documents),
            "pages": len(pages),
            "chunks": self.collection.count()
        }
    
    def reset(self):
        self.client.delete_collection(COLLECTION_NAME)

        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None
        )


if __name__ == "__main__":

    store = VectorStore()

    print(f"Database path: {DB_DIR}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Stored chunks: {store.count()}")
    print("Vector store initialized successfully!")
