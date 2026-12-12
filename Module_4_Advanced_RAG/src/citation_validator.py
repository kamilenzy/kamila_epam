
import re


class CitationValidator:

    def clean_answer(self, answer):
        pattern = (
            r"(?im)^\s*(?:#{1,6}\s*)?"
            r"(?:\*\*)?(?:References|Sources)"
            r":?(?:\*\*)?\s*:?\s*$"
        )

        match = re.search(pattern, answer)

        if match:
            answer = answer[:match.start()]

        return answer.strip()

    def validate(self, answer, source_count):
        answer = self.clean_answer(answer)

        pattern = r"\[(\d+(?:\s*,\s*\d+)*)\]"

        citations = set()

        for match in re.finditer(pattern, answer):
            numbers = match.group(1).split(",")

            for number in numbers:
                citations.add(int(number.strip()))

        valid_citations = sorted(
            number for number in citations
            if 1 <= number <= source_count
        )

        invalid_citations = sorted(
            number for number in citations
            if number < 1 or number > source_count
        )

        return {
            "answer": answer,
            "valid_citations": valid_citations,
            "invalid_citations": invalid_citations,
            "is_valid": not invalid_citations
        }


if __name__ == "__main__":

    validator = CitationValidator()

    answer = (
        "Students may use AI for text editing [1, 2]. "
        "AI is prohibited during exams [4].\n\n"
        "References:\n"
        "[1] Academic Regulations.pdf"
    )

    result = validator.validate(
        answer,
        source_count=3
    )

    for key, value in result.items():
        print(f"{key}: {value}")
