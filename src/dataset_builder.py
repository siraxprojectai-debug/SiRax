import json
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

QUESTIONS_FILE = PROJECT_ROOT / "dataset" / "questions.jsonl"

GROUND_TRUTH_FILE = PROJECT_ROOT / "dataset" / "ground_truth.jsonl"

OUTPUT_FILE = PROJECT_ROOT / "dataset" / "final_dataset.jsonl"

IMAGE_FOLDER = PROJECT_ROOT / "images" / "generated"


# ==========================================
# 2. LOAD JSONL FILE
# ==========================================

def load_jsonl(file_path):

    records = []

    if not file_path.exists():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number} "
                    f"in {file_path.name}"
                ) from error

    return records


# ==========================================
# 3. LOAD QUESTIONS AND ANSWERS
# ==========================================

def main():

    questions = load_jsonl(QUESTIONS_FILE)

    ground_truth = load_jsonl(GROUND_TRUTH_FILE)

    # ======================================
    # 4. CREATE ANSWER LOOKUP
    # ======================================

    answer_dictionary = {}

    for answer in ground_truth:

        question_id = answer["question_id"]

        if question_id in answer_dictionary:
            raise ValueError(
                f"Duplicate ground-truth ID: {question_id}"
            )

        answer_dictionary[question_id] = answer

    # ======================================
    # 5. MATCH QUESTIONS WITH ANSWERS
    # ======================================

    final_records = []

    seen_question_ids = set()

    for question in questions:

        question_id = question["question_id"]

        if question_id in seen_question_ids:
            raise ValueError(
                f"Duplicate question ID: {question_id}"
            )

        seen_question_ids.add(question_id)

        if question_id not in answer_dictionary:
            raise ValueError(
                f"Ground truth missing for {question_id}"
            )

        answer = answer_dictionary[question_id]

        if answer["status"] != "valid":
            continue

        if answer["image_id"] != question["image_id"]:
            raise ValueError(
                f"Image ID mismatch for {question_id}"
            )

        image_path = PROJECT_ROOT / question["image_path"]

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image missing: {image_path}"
            )

        record = {
            "question_id": question_id,
            "image_id": question["image_id"],
            "image_path": question["image_path"],
            "capability": question["capability"],
            "question": question["question"],
            "ground_truth": answer["ground_truth"]
        }

        final_records.append(record)

    # ======================================
    # 6. SAVE FINAL DATASET
    # ======================================

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        for record in final_records:

            file.write(
                json.dumps(record) + "\n"
            )

    # ======================================
    # 7. DISPLAY DATASET SUMMARY
    # ======================================

    capability_counts = {}

    for record in final_records:

        capability = record["capability"]

        capability_counts[capability] = (
            capability_counts.get(capability, 0) + 1
        )

    print("\nDATASET BUILD COMPLETED")

    print("Total questions:", len(questions))

    print("Valid dataset records:", len(final_records))

    print(
        "Excluded ambiguous records:",
        len(questions) - len(final_records)
    )

    print("\nQuestions by capability:")

    for capability, count in capability_counts.items():

        print(capability, ":", count)

    print("\nDataset saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    main()