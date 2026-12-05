import json
import re
import csv
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

GROUND_TRUTH_FILE = BASE_DIR / "dataset" / "ground_truth.jsonl"

PREDICTION_FILE = (
    BASE_DIR / "model_testing" / "predictions"
    / "qwen3vl_4b_50_predictions.jsonl"
)

RESULT_FILE = BASE_DIR / "evaluation" / "qwen3vl_4b_50_evaluation.csv"


def load_jsonl(file_path):
    records = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def normalize_text(value):
    return " ".join(str(value).lower().strip().split())


def extract_number(value):
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))

    if match:
        return float(match.group())

    return None


def compare_answers(expected, predicted):

    # Empty predictions are incorrect
    if predicted is None or str(predicted).strip() == "":
        return False

    # Numeric ground-truth answers
    if isinstance(expected, (int, float)):
        predicted_number = extract_number(predicted)

        if predicted_number is None:
            return False

        return predicted_number == float(expected)

    # Text answers
    return normalize_text(expected) == normalize_text(predicted)


def main():

    ground_truth = load_jsonl(GROUND_TRUTH_FILE)
    predictions = load_jsonl(PREDICTION_FILE)

    # Match ground truth using question_id
    truth_map = {
        item["question_id"]: item
        for item in ground_truth
    }

    results = []
    correct = 0
    incorrect = 0
    missing = 0

    for prediction in predictions:

        question_id = prediction.get("question_id")

        if question_id not in truth_map:
            missing += 1
            continue

        truth = truth_map[question_id]

        expected = truth.get("ground_truth")
        predicted = prediction.get("prediction", "")

        is_correct = compare_answers(expected, predicted)

        if is_correct:
            correct += 1
        else:
            incorrect += 1

        results.append({
            "question_id": question_id,
            "question": prediction.get("question", ""),
            "ground_truth": expected,
            "prediction": predicted,
            "result": "Correct" if is_correct else "Incorrect"
        })

    total = correct + incorrect

    accuracy = (correct / total * 100) if total else 0

    # Save detailed results
    with open(RESULT_FILE, "w", newline="", encoding="utf-8") as file:

        fieldnames = [
            "question_id",
            "question",
            "ground_truth",
            "prediction",
            "result"
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\n========== QWEN3-VL 4B EVALUATION ==========")
    print(f"Total predictions: {len(predictions)}")
    print(f"Matched questions: {total}")
    print(f"Correct answers:   {correct}")
    print(f"Incorrect answers: {incorrect}")
    print(f"Missing ground truth: {missing}")
    print(f"Accuracy:          {accuracy:.2f}%")
    print("============================================")
    print(f"\nDetailed results saved to:\n{RESULT_FILE}")


if __name__ == "__main__":
    main()