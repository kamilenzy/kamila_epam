
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingClient:

    def __init__(self, model_name=MODEL_NAME):
        print(f"Loading embedding model: {model_name}")

        self.model = SentenceTransformer(
            model_name,
            device="cpu"
        )

    def embed_text(self, text):
        embedding = self.model.encode(
            text,
            normalize_embeddings=True
        )

        return embedding.tolist()

    def embed_documents(self, texts):
        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        return embeddings.tolist()


if __name__ == "__main__":

    client = EmbeddingClient()

    sample_text = "Students can retake failed examinations."

    embedding = client.embed_text(sample_text)

    print("\n" + "=" * 50)
    print(f"Model: {MODEL_NAME}")
    print(f"Sample text: {sample_text}")
    print(f"Embedding dimensions: {len(embedding)}")

    print("\nFirst 10 values:")
    print(embedding[:10])

    print("\nEmbedding client works successfully!")
