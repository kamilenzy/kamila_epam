
from collections import defaultdict

from advanced_retriever import AdvancedRetriever
from domain_query_expander import DomainQueryExpander


class MultiQueryRetriever(AdvancedRetriever):

    def __init__(
        self,
        candidate_k=20,
        query_rrf_k=60,
        original_weight=1.0,
        expanded_weight=1.5
    ):
        super().__init__(
            candidate_k=candidate_k
        )

        self.domain_expander = DomainQueryExpander()

        self.query_rrf_k = query_rrf_k
        self.original_weight = original_weight
        self.expanded_weight = expanded_weight

        print("Multi-Query Retriever initialized.")

    def retrieve(self, question, top_k=5):

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be positive.")

        queries = self.domain_expander.generate_queries(
            question
        )

        # Preserve the existing hybrid retrieval
        # for questions without domain expansion.
        if len(queries) == 1:
            return super().retrieve(
                question,
                top_k=top_k
            )

        candidate_count = max(
            self.candidate_k,
            top_k
        )

        scores = defaultdict(float)
        details = {}

        for query_index, query in enumerate(queries):

            weight = (
                self.original_weight
                if query_index == 0
                else self.expanded_weight
            )

            results = super().retrieve(
                query,
                top_k=candidate_count
            )

            for rank, chunk in enumerate(
                results,
                start=1
            ):
                chunk_id = chunk["chunk_id"]

                scores[chunk_id] += (
                    weight /
                    (self.query_rrf_k + rank)
                )

                if chunk_id not in details:
                    details[chunk_id] = dict(chunk)

                item = details[chunk_id]

                item.setdefault("query_ranks", {})

                query_name = (
                    "original"
                    if query_index == 0
                    else "expanded"
                )

                item["query_ranks"][query_name] = rank

        ranked_ids = sorted(
            scores,
            key=lambda chunk_id: (
                -scores[chunk_id],
                chunk_id
            )
        )

        results = []

        for rank, chunk_id in enumerate(
            ranked_ids[:top_k],
            start=1
        ):
            chunk = details[chunk_id]

            chunk["multi_query_score"] = scores[chunk_id]
            chunk["multi_query_rank"] = rank
            chunk["query_variants"] = queries

            results.append(chunk)

        return results


if __name__ == "__main__":

    retriever = MultiQueryRetriever()

    questions = [
        "Can I hand in an essay I bought online as my own?",
        "Can my friend sit an exam instead of me?",
        "Can I chat with classmates while sitting an exam?"
    ]

    for question in questions:

        print("\n" + "=" * 60)
        print("Question:", question)

        results = retriever.retrieve(
            question,
            top_k=5
        )

        for rank, chunk in enumerate(results, start=1):

            print(f"\nRank: {rank}")
            print("Chunk:", chunk["chunk_id"])
            print("Query ranks:", chunk.get("query_ranks"))
            print("Score:", chunk.get("multi_query_score"))
            print("Text:", chunk["text"][:250])
