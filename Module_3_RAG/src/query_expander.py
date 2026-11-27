import re


class QueryExpander:

    TERM_MAPPING = {
        "chatgpt": "artificial intelligence tools permitted and prohibited use",
        "ai": "artificial intelligence tools permitted and prohibited use",
        "grammar": "text editing",
        "assignment": "academic work",
        "cheating": "academic integrity violation",
        "expelled": "expulsion dismissal",
        "retake": "intermediate certification retake",
        "missed exam": "absence from final assessment",
        "sick": "illness medical certificate",
        "late": "late arrival for examination",
        "minor": "additional educational program",
        "major": "main educational program",
    }

    def expand(self, question):

        normalized_question = question.lower()
        additional_terms = []

        for term, expansion in self.TERM_MAPPING.items():

            pattern = r"\b" + re.escape(term) + r"\b"

            if re.search(pattern, normalized_question):

                if expansion not in additional_terms:
                    additional_terms.append(expansion)

        if not additional_terms:
            return question

        return question + " " + ", ".join(additional_terms) + "."


if __name__ == "__main__":

    expander = QueryExpander()

    questions = [
        "Can I use ChatGPT to improve the grammar of my assignment?",
        "What is the difference between a Major and a Minor?",
        "What happens if I am late for an exam?",
        "How much does parking cost at SDU University?"
    ]

    for question in questions:

        print("\nOriginal question:")
        print(question)

        print("\nExpanded question:")
        print(expander.expand(question))

        print("-" * 60)