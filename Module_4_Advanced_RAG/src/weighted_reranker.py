
from sentence_transformers import CrossEncoder

from multi_query_retriever import MultiQueryRetriever


class WeightedRerankedRetriever(MultiQueryRetriever):

    def __init__(
        self,
        candidate_pool=40,
        retrieval_weight=1.0,
        reranker_weight=2.0,
        fusion_k=10,
        batch_size=16
    ):
        super().__init__(candidate_k=20)

        self.candidate_pool = candidate_pool
        self.retrieval_weight = retrieval_weight
        self.reranker_weight = reranker_weight
        self.fusion_k = fusion_k
        self.batch_size = batch_size

        self.model_name = (
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

        print(f"Loading reranker: {self.model_name}")

        self.reranker = CrossEncoder(
            self.model_name,
            device="cpu",
            max_length=512
        )

        print("Weighted Reranked Retriever initialized.")

    def retrieve(self, question, top_k=5):

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be positive.")

        candidate_count = max(
            self.candidate_pool,
            top_k
        )

        candidates = super().retrieve(
            question,
            top_k=candidate_count
        )

        if not candidates:
            return []

        queries = self.domain_expander.generate_queries(
            question
        )

        relevance_scores = [
            float("-inf")
            for _ in candidates
        ]

        # Evaluate both original and expanded queries.
        for query in queries:

            pairs = [
                (query, chunk["text"])
                for chunk in candidates
            ]

            scores = self.reranker.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False
            )

            for index, score in enumerate(scores):

                relevance_scores[index] = max(
                    relevance_scores[index],
                    float(score)
                )

        # Rank candidates by cross-encoder relevance.
        reranked_indices = sorted(
            range(len(candidates)),
            key=lambda index: (
                -relevance_scores[index],
                index
            )
        )

        reranker_ranks = {
            index: rank
            for rank, index in enumerate(
                reranked_indices,
                start=1
            )
        }

        fused_results = []

        for index, chunk in enumerate(candidates):

            retrieval_rank = index + 1
            reranker_rank = reranker_ranks[index]

            fusion_score = (
                self.retrieval_weight /
                (self.fusion_k + retrieval_rank)
                +
                self.reranker_weight /
                (self.fusion_k + reranker_rank)
            )

            item = dict(chunk)

            item["original_rank"] = retrieval_rank
            item["reranker_rank"] = reranker_rank
            item["rerank_score"] = relevance_scores[index]
            item["weighted_fusion_score"] = fusion_score
            item["query_variants"] = queries

            fused_results.append(item)

        fused_results.sort(
            key=lambda chunk: (
                -chunk["weighted_fusion_score"],
                chunk["original_rank"]
            )
        )

        for rank, chunk in enumerate(
            fused_results,
            start=1
        ):
            chunk["final_rank"] = rank

        return fused_results[:top_k]


if __name__ == "__main__":

    retriever = WeightedRerankedRetriever()

    questions = [
        "Can I hand in an essay I bought online as my own?",
        "Can my friend sit an exam instead of me?",
        "Can I chat with classmates while sitting an exam?",
        "What does MSHE RK stand for?"
    ]

    for question in questions:

        print("\n" + "=" * 60)
        print("Question:", question)
        print("=" * 60)

        results = retriever.retrieve(
            question,
            top_k=5
        )

        for chunk in results:

            print("\nFinal rank:", chunk["final_rank"])
            print("Original rank:", chunk["original_rank"])
            print("Reranker rank:", chunk["reranker_rank"])
            print("Chunk:", chunk["chunk_id"])

            print(
                "Fusion score:",
                round(chunk["weighted_fusion_score"], 6)
            )

            print("Text:", chunk["text"][:250])
