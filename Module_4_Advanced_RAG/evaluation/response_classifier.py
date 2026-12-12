import re


ABSTENTION_PATTERNS = [
    r"could not find sufficient information",
    r"cannot find sufficient information",
    r"couldn't find sufficient information",
    r"not enough information",
    r"insufficient information",
    r"does not contain sufficient information",
    r"do not contain sufficient information",
    r"does not provide sufficient information",
    r"do not provide sufficient information",
    r"does not contain information",
    r"do not contain information",
    r"does not provide information",
    r"do not provide information",
    r"no information is available",
    r"no relevant information",
    r"no specific information",
    r"not specified in the",
    r"not mentioned in the",
    r"not covered by the",
    r"not addressed in the",
    r"cannot be determined from",
    r"cannot answer.*(?:context|regulations)",
    r"unable to answer.*(?:context|regulations)"
]


def classify_response(answer):

    if not answer or not answer.strip():
        raise ValueError("Empty LLM response")

    normalized = " ".join(answer.lower().split())

    for pattern in ABSTENTION_PATTERNS:

        if re.search(pattern, normalized):

            return {
                "abstained": True,
                "matched_pattern": pattern
            }

    return {
        "abstained": False,
        "matched_pattern": None
    }


if __name__ == "__main__":

    examples = [
        (
            "I could not find sufficient information "
            "in the available SDU regulations.",
            True
        ),
        (
            "The available regulations do not provide "
            "information about tuition fees.",
            True
        ),
        (
            "Students must present their ID before "
            "entering the examination room [1].",
            False
        ),
        (
            "No, students are not permitted to use "
            "mobile phones during examinations [1].",
            False
        )
    ]

    for answer, expected in examples:

        result = classify_response(answer)

        assert result["abstained"] == expected, answer

    print("All response classifier tests passed.")