
from embedding_client import EmbeddingClient
from vector_store import VectorStore
from query_expander import QueryExpander


class Retriever:

    def __init__(self):
        self.embedding_client = EmbeddingClient()
        self.vector_store = VectorStore()
        self.query_expander = QueryExpander()

    def retrieve(self, question, top_k=5):

        if not question.strip():
            raise ValueError("Question cannot be empty")

        if top_k < 1:
            raise ValueError("top_k must be positive")

        total_chunks = self.vector_store.count()

        if total_chunks == 0:
            raise ValueError("Vector database is empty")

        expanded_question = self.query_expander.expand(question)

        print("Original query:", question)
        print("Expanded query:", expanded_question)

        query_embedding = self.embedding_client.embed_text(
            expanded_question
            )

        candidate_k = min(top_k * 4, total_chunks)

        results = self.vector_store.search(
            query_embedding,
            top_k=candidate_k
        )

        retrieved_chunks = []

        for i in range(len(results["ids"][0])):

            metadata = results["metadatas"][0][i]
            distance = results["distances"][0][i]

            retrieved_chunks.append({
                "chunk_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "source": metadata["source"],
                "page": metadata["page"],
                "chunk_index": metadata["chunk_index"],
                "distance": float(distance),
                "similarity": 1.0 - float(distance)
            })

        filtered_chunks = [
            chunk for chunk in retrieved_chunks
            if not chunk["text"].strip().upper().startswith("CONTENT")
            and not (
                chunk["page"] == 1
                and "AMENDMENT" in chunk["text"].upper()
            )
        ]

        return filtered_chunks[:top_k]


if __name__ == "__main__":

    retriever = Retriever()

    question = "What happens if I receive an FX grade?"

    print("\n" + "=" * 60)
    print("SEMANTIC SEARCH TEST")
    print("=" * 60)

    print(f"\nQuestion: {question}")

    results = retriever.retrieve(question, top_k=5)

    for rank, result in enumerate(results, start=1):

        print("\n" + "-" * 60)
        print(f"Result #{rank}")
        print(f"Source: {result['source']}")
        print(f"Page: {result['page']}")
        print(f"Chunk: {result['chunk_index']}")
        print(f"Distance: {result['distance']:.4f}")
        print(f"Similarity: {result['similarity']:.4f}")
        print("\nText:")
        print(result["text"])

    print("\nSemantic search completed successfully!")
