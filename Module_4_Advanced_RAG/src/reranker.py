
from sentence_transformers import CrossEncoder

from advanced_retriever import AdvancedRetriever


class RerankedRetriever(AdvancedRetriever):

    def __init__(
        self,
        rerank_top_n=40,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size=16
    ):
        super().__init__(
            candidate_k=rerank_top_n
        )

        self.rerank_top_n = rerank_top_n
        self.batch_size = batch_size
        self.model_name = model_name

        print(f"Loading reranker: {model_name}")

        self.reranker = CrossEncoder(
            model_name,
            device="cpu",
            max_length=512
        )

        print("Cross-Encoder initialized.")

    def rerank(self, question, candidates):

        if not candidates:
            return []

        pairs = [
            (question, chunk["text"])
            for chunk in candidates
        ]

        scores = self.reranker.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False
        )

        reranked = []

        for rank, (chunk, score) in enumerate(
            zip(candidates, scores),
            start=1
        ):
            item = dict(chunk)

            item["original_rank"] = rank
            item["rerank_score"] = float(score)

            reranked.append(item)

        reranked.sort(
            key=lambda chunk: (
                -chunk["rerank_score"],
                chunk["original_rank"]
            )
        )

        for rank, chunk in enumerate(
            reranked,
            start=1
        ):
            chunk["reranked_rank"] = rank

        return reranked

    def retrieve(self, question, top_k=5):

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be positive.")

        candidate_count = max(
            self.rerank_top_n,
            top_k
        )

        candidates = super().retrieve(
            question,
            top_k=candidate_count
        )

        reranked = self.rerank(
            question,
            candidates
        )

        return reranked[:top_k]


if __name__ == "__main__":

    retriever = RerankedRetriever()

    questions = [
        "Can my friend sit an exam instead of me?",
        "What does MSHE RK stand for?"
    ]

    for question in questions:

        print("\n" + "=" * 60)
        print(f"Question: {question}")
        print("=" * 60)

        results = retriever.retrieve(
            question,
            top_k=5
        )

        for chunk in results:

            print(
                f"New rank: "
                f"{chunk['reranked_rank']}"
            )

            print(
                f"Original rank: "
                f"{chunk['original_rank']}"
            )

            print(
                f"Rerank score: "
                f"{chunk['rerank_score']:.4f}"
            )

            print(
                f"Chunk: "
                f"{chunk['chunk_id']}"
            )

            print(
                f"Text: "
                f"{chunk['text'][:250]}"
            )

            print("-" * 60)
