
import re


class DomainQueryExpander:

    RULES = [
        (
            r"\b(buy|buying|bought|purchase|purchased|"
            r"pay for|paid for|downloaded)\b",
            "commissioning work buying essays "
            "submitting work performed by someone else"
        ),
        (
            r"\b(instead of me|in my place|"
            r"on my behalf|take my exam|"
            r"take an exam for someone else)\b",
            "exam fraud by impersonation "
            "sending someone else to take an exam"
        ),
        (
            r"\b(chat|chatting|talk|talking|"
            r"communicate|communication|whisper)\b",
            "unauthorized communication talking "
            "during examination course teacher proctors"
        ),
        (
            r"\b(copy|copying|copied)\b",
            "plagiarism copying from another student "
            "academic integrity violation"
        ),
        (
            r"\b(group work|working together|"
            r"team assignment)\b",
            "collusion submitting group work "
            "as individual work"
        ),
        (
            r"\b(fake|invented|fabricated|"
            r"falsified)\b",
            "fabrication misrepresentation of data "
            "academic integrity"
        ),
        (
            r"\b(kicked out|dismissed|expelled|"
            r"expulsion)\b",
            "expulsion dismissal academic sanctions"
        ),
        (
            r"\b(retake|resit|take again|"
            r"repeat an exam)\b",
            "retake examination intermediate "
            "certification academic performance"
        ),
        (
            r"\b(missed exam|miss an exam|"
            r"absent from exam|could not attend)\b",
            "absence from examination final assessment "
            "request for deferral"
        ),
        (
            r"\b(chatgpt|generative ai|"
            r"artificial intelligence|llm)\b",
            "use of artificial intelligence tools "
            "academic activities permitted prohibited use"
        ),
        (
            r"\b(stand for|abbreviation|acronym|"
            r"short for)\b",
            "abbreviations full disclosure "
            "academic terminology"
        )
    ]

    def expand(self, question):

        expansions = []

        for pattern, academic_terms in self.RULES:

            if re.search(
                pattern,
                question,
                flags=re.IGNORECASE
            ):
                expansions.append(academic_terms)

        if not expansions:
            return question

        return (
            question
            + " "
            + " ".join(dict.fromkeys(expansions))
        )

    def generate_queries(self, question):

        original = question.strip()
        expanded = self.expand(original)

        if expanded == original:
            return [original]

        return [original, expanded]


if __name__ == "__main__":

    expander = DomainQueryExpander()

    questions = [
        "Is it acceptable to purchase coursework?",
        "Can someone take an exam on my behalf?",
        "May I talk to other students during an exam?",
        "What does GPA stand for?"
    ]

    for question in questions:

        print("\nOriginal:", question)

        for query in expander.generate_queries(question):
            print("Query:", query)
