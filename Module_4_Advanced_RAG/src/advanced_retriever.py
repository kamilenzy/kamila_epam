
import re
from collections import defaultdict

from rank_bm25 import BM25Okapi

from retriever import Retriever


class AdvancedRetriever(Retriever):

    def __init__(
        self,
        candidate_k=20,
        rrf_k=60,
        dense_weight=1.0,
        bm25_weight=1.0
    ):
        super().__init__()

        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

        print("Initializing BM25 index...")

        self.chunks = self.load_chunks()

        if not self.chunks:
            raise ValueError("No chunks available for BM25.")

        self.chunk_map = {
            chunk["chunk_id"]: chunk
            for chunk in self.chunks
        }

        tokenized_corpus = [
            self.tokenize(chunk["text"])
            for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(tokenized_corpus)

        print(
            f"BM25 index initialized: "
            f"{len(self.chunks)} chunks"
        )

    @staticmethod
    def tokenize(text):
        return re.findall(
            r"\b\w+\b",
            text.lower()
        )

    def load_chunks(self):
        data = self.vector_store.collection.get(
            include=["documents", "metadatas"]
        )

        chunks = []

        for chunk_id, text, metadata in zip(
            data["ids"],
            data["documents"],
            data["metadatas"]
        ):
            metadata = metadata or {}

            page = int(metadata.get("page", 0))

            # Preserve baseline noise filtering.
            if text.strip().upper().startswith("CONTENT"):
                continue

            if page == 1 and "AMENDMENT" in text.upper():
                continue

            chunks.append({
                "chunk_id": chunk_id,
                "text": text,
                "source": metadata.get("source", ""),
                "page": page,
                "chunk_index": metadata.get(
                    "chunk_index", 0
                )
            })

        return sorted(
            chunks,
            key=lambda chunk: chunk["chunk_id"]
        )

    def lexical_search(self, question, top_k):
        tokens = self.tokenize(question)

        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: (
                -float(scores[i]),
                self.chunks[i]["chunk_id"]
            )
        )

        results = []

        for index in ranked_indices[:top_k]:

            if scores[index] <= 0:
                continue

            chunk = dict(self.chunks[index])

            chunk["bm25_score"] = float(scores[index])

            results.append(chunk)

        return results

    def reciprocal_rank_fusion(
        self,
        dense_results,
        lexical_results
    ):
        scores = defaultdict(float)
        details = {}

        for rank, chunk in enumerate(
            dense_results, start=1
        ):
            chunk_id = chunk["chunk_id"]

            scores[chunk_id] += (
                self.dense_weight /
                (self.rrf_k + rank)
            )

            details[chunk_id] = dict(chunk)
            details[chunk_id]["dense_rank"] = rank

        for rank, chunk in enumerate(
            lexical_results, start=1
        ):
            chunk_id = chunk["chunk_id"]

            scores[chunk_id] += (
                self.bm25_weight /
                (self.rrf_k + rank)
            )

            if chunk_id not in details:
                details[chunk_id] = dict(chunk)

            details[chunk_id]["bm25_rank"] = rank

            details[chunk_id]["bm25_score"] = (
                chunk["bm25_score"]
            )

        ranked_ids = sorted(
            scores,
            key=lambda chunk_id: (
                -scores[chunk_id],
                chunk_id
            )
        )

        fused_results = []

        for chunk_id in ranked_ids:
            chunk = details[chunk_id]

            chunk["rrf_score"] = scores[chunk_id]

            # RRF is not cosine similarity.
            chunk.setdefault("similarity", None)
            chunk.setdefault("distance", None)

            fused_results.append(chunk)

        return fused_results

    def retrieve(self, question, top_k=5):

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be positive.")

        candidate_k = max(
            self.candidate_k,
            top_k
        )

        # Existing dense retrieval with query expansion.
        dense_results = super().retrieve(
            question,
            top_k=candidate_k
        )

        # BM25 uses the original question.
        lexical_results = self.lexical_search(
            question,
            top_k=candidate_k
        )

        fused_results = self.reciprocal_rank_fusion(
            dense_results,
            lexical_results
        )

        return fused_results[:top_k]


if __name__ == "__main__":

    retriever = AdvancedRetriever()

    question = "What does VLE stand for?"

    print(f"\nQuestion: {question}\n")

    results = retriever.retrieve(
        question,
        top_k=5
    )

    for rank, chunk in enumerate(results, start=1):

        print(f"Rank: {rank}")
        print(f"Chunk: {chunk['chunk_id']}")
        print(f"RRF score: {chunk['rrf_score']:.6f}")
        print(f"Dense rank: {chunk.get('dense_rank')}")
        print(f"BM25 rank: {chunk.get('bm25_rank')}")
        print(f"Text: {chunk['text'][:250]}")
        print("-" * 60)
