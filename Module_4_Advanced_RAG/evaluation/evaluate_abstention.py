import argparse
import json
import statistics
import sys
from pathlib import Path

from abstention_metrics import calculate_metrics
from response_classifier import classify_response


BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR / "src"))

DATASET_PATH = (
    BASE_DIR / "datasets" / "abstention_dataset.json"
)

RESULTS_DIR = BASE_DIR / "results"


def create_pipeline(method):

    if method == "baseline":

        from rag_pipeline import RAGPipeline

        return RAGPipeline()

    if method == "advanced":

        from abstention_pipeline import AbstentionPipeline

        return AbstentionPipeline()

    raise ValueError(f"Unknown method: {method}")


def load_dataset(split):

    with open(DATASET_PATH, encoding="utf-8") as file:
        dataset = json.load(file)

    return [
        item for item in dataset
        if item["split"] == split
    ]


def save_results(results, path):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False
        )


def evaluate(method, split, runs):

    questions = load_dataset(split)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        RESULTS_DIR /
        f"abstention_{method}_{split}.json"
    )

    results = {
        "experiment": "E5",
        "method": method,
        "split": split,
        "number_of_questions": len(questions),
        "requested_runs": runs,
        "completed_runs": 0,
        "status": "in_progress",
        "runs": []
    }

    print("=" * 60)
    print("E5: EVIDENCE SUFFICIENCY EVALUATION")
    print("=" * 60)

    print("Method:", method)
    print("Split:", split)
    print("Questions:", len(questions))
    print("Runs:", runs)

    pipeline = create_pipeline(method)

    for run_index in range(1, runs + 1):

        print(f"\nRUN {run_index}/{runs}")

        run_data = {
            "run": run_index,
            "questions": [],
            "metrics": None
        }

        results["runs"].append(run_data)

        for index, item in enumerate(questions, start=1):

            question = item["question"]

            print(
                f"\n[{index}/{len(questions)}] "
                f"{item['question_id']}"
            )

            print("Question:", question)

            try:

                response = pipeline.ask(question)

                classification = classify_response(
                    response["answer"]
                )

                abstained = classification["abstained"]

                correct = (
                    abstained == (not item["answerable"])
                )

                record = {
                    "question_id": item["question_id"],
                    "question": question,
                    "category": item["category"],
                    "answerable": item["answerable"],
                    "expected_answer": item["expected_answer"],
                    "generated_answer": response["answer"],
                    "abstained": abstained,
                    "matched_pattern": classification[
                        "matched_pattern"
                    ],
                    "correct": correct,
                    "retrieval_time": response[
                        "retrieval_time"
                    ],
                    "generation_time": response[
                        "generation_time"
                    ],
                    "total_time": response["total_time"],
                    "sources": response["sources"],
                    "error": None
                }

                if "evidence_verification" in response:

                    record["evidence_verification"] = (
                        response["evidence_verification"]
                    )

                print("Expected answerable:", item["answerable"])
                print("Predicted abstention:", abstained)
                print("Correct classification:", correct)

                print(
                    f"Response time: "
                    f"{response['total_time']:.2f} s"
                )

            except Exception as error:

                record = {
                    "question_id": item["question_id"],
                    "question": question,
                    "category": item["category"],
                    "answerable": item["answerable"],
                    "error": str(error)
                }

                run_data["questions"].append(record)

                results["status"] = "failed"

                save_results(results, output_path)

                raise RuntimeError(
                    f"Evaluation stopped at "
                    f"{item['question_id']}: {error}"
                ) from error

            run_data["questions"].append(record)

            # Save progress after every question
            save_results(results, output_path)

        metrics = calculate_metrics(
            run_data["questions"]
        )

        metrics["mean_latency_seconds"] = statistics.mean(
            q["total_time"]
            for q in run_data["questions"]
        )

        run_data["metrics"] = metrics

        results["completed_runs"] = run_index

        save_results(results, output_path)

        print("\nRUN RESULTS")

        print(json.dumps(metrics, indent=2))

    metric_names = [
        "precision",
        "recall",
        "f1",
        "accuracy",
        "false_refusal_rate",
        "unsupported_answer_rate",
        "mean_latency_seconds"
    ]

    aggregate = {}

    for name in metric_names:

        values = [
            run["metrics"][name]
            for run in results["runs"]
        ]

        aggregate[name] = {
            "mean": statistics.mean(values),
            "std": (
                statistics.stdev(values)
                if len(values) > 1 else 0.0
            ),
            "min": min(values),
            "max": max(values)
        }

    results["aggregate_metrics"] = aggregate
    results["status"] = "completed"

    save_results(results, output_path)

    print("\n" + "=" * 60)
    print("AGGREGATE RESULTS")
    print("=" * 60)

    print(json.dumps(aggregate, indent=2))

    print("\nResults saved to:", output_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--method",
        choices=["baseline", "advanced"],
        required=True
    )

    parser.add_argument(
        "--split",
        choices=["development", "test"],
        default="development"
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=1
    )

    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")

    evaluate(
        method=args.method,
        split=args.split,
        runs=args.runs
    )