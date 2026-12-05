import json
from pathlib import Path
from collections import defaultdict

# Locate the main SiRax project folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Input files
GROUND_TRUTH_FILE = PROJECT_ROOT / "dataset" / "ground_truth.jsonl"

PREDICTIONS_FILE = (
    PROJECT_ROOT
    / "model_testing"
    / "predictions"
    / "moondream_predictions.jsonl"
)

# Output file
RESULTS_FILE = (
    PROJECT_ROOT
    / "evaluation"
    / "evaluation_results.json"
)


def load_jsonl(file_path):
    records = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def normalize(answer):
    return " ".join(str(answer).strip().lower().split())


def main():

    print("\n========== SiRax File Check ==========")
    print("Project folder:", PROJECT_ROOT)
    print("Ground truth path:", GROUND_TRUTH_FILE)
    print("Ground truth exists:", GROUND_TRUTH_FILE.exists())
    print("Predictions path:", PREDICTIONS_FILE)
    print("Predictions exist:", PREDICTIONS_FILE.exists())

    # Check input files
    if not GROUND_TRUTH_FILE.exists():
        print("\nERROR: Ground truth file not found!")
        return

    if not PREDICTIONS_FILE.exists():
        print("\nERROR: Prediction file not found!")
        return

    # Load datasets
    ground_truth = load_jsonl(GROUND_TRUTH_FILE)
    predictions = load_jsonl(PREDICTIONS_FILE)

    print("\nGround truth records:", len(ground_truth))
    print("Prediction records:", len(predictions))

    # Match records using question_id
    truth_by_id = {
        str(item["question_id"]): item
        for item in ground_truth
    }

    total = 0
    correct = 0
    errors = 0
    missing = 0

    capability_stats = defaultdict(
        lambda: {"total": 0, "correct": 0}
    )

    details = []

    for prediction in predictions:

        question_id = str(prediction.get("question_id"))

        if question_id not in truth_by_id:
            missing += 1
            continue

        truth = truth_by_id[question_id]

        expected = truth.get(
            "ground_truth",
            truth.get("answer")
        )

        predicted = prediction.get("prediction", "")

        capability = prediction.get(
            "capability",
            truth.get("capability", "unknown")
        )

        if expected is None:
            continue

        total += 1

        is_error = str(predicted).startswith("ERROR:")

        if is_error:
            errors += 1

        is_correct = (
            not is_error
            and normalize(predicted) == normalize(expected)
        )

        if is_correct:
            correct += 1

        capability_stats[capability]["total"] += 1

        if is_correct:
            capability_stats[capability]["correct"] += 1

        details.append({
            "question_id": question_id,
            "capability": capability,
            "expected": expected,
            "predicted": predicted,
            "correct": is_correct
        })

    # Calculate overall accuracy
    accuracy = (
        correct / total * 100
        if total > 0 else 0
    )

    # Calculate capability-wise accuracy
    capability_results = {}

    for capability, stats in capability_stats.items():

        capability_accuracy = (
            stats["correct"] / stats["total"] * 100
            if stats["total"] > 0 else 0
        )

        capability_results[capability] = {
            "total": stats["total"],
            "correct": stats["correct"],
            "accuracy_percent": round(
                capability_accuracy, 2
            )
        }

    # Prepare final results
    results = {
        "model": "moondream",
        "total_evaluated": total,
        "correct": correct,
        "incorrect": total - correct,
        "errors": errors,
        "missing_ground_truth": missing,
        "overall_accuracy_percent": round(accuracy, 2),
        "capability_results": capability_results,
        "details": details
    }

    # Save results
    RESULTS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    # Display report
    print("\n========== SiRax Evaluation ==========")
    print("Total evaluated:", total)
    print("Correct:", correct)
    print("Incorrect:", total - correct)
    print("Errors:", errors)
    print("Missing ground truth:", missing)
    print("Overall accuracy:", round(accuracy, 2), "%")

    print("\nCapability-wise accuracy:")

    for capability, stats in capability_results.items():
        print(
            capability,
            ":",
            stats["accuracy_percent"],
            "%"
        )

    print("\nResults saved to:")
    print(RESULTS_FILE)


if __name__ == "__main__":
    main()