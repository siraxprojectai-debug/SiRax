import json
import time
from pathlib import Path

from model_api import predict


# Locate the main SiRax project folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Input dataset
INPUT_FILE = PROJECT_ROOT / "dataset" / "final_dataset.jsonl"

# Output predictions
OUTPUT_DIR = PROJECT_ROOT / "model_testing" / "predictions"
OUTPUT_FILE = OUTPUT_DIR / "moondream_predictions.jsonl"


def main():

    if not INPUT_FILE.exists():
        print("ERROR: final_dataset.jsonl not found!")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]

    if not records:
        print("Dataset is empty!")
        return

    print(f"Total questions: {len(records)}")

    # Start with just one question
    test_records = records

    with open(OUTPUT_FILE, "w", encoding="utf-8") as output:

        for index, record in enumerate(test_records, start=1):

            image_path = PROJECT_ROOT / record["image_path"]
            question = record["question"]

            print(f"\nProcessing question {index}...")
            print(question)

            start_time = time.time()
            answer = predict(image_path, question)
            elapsed_time = time.time() - start_time

            result = {
                "question_id": record.get("question_id"),
                "image_id": record.get("image_id"),
                "question": question,
                "prediction": answer,
                "model": "moondream",
                "time_seconds": round(elapsed_time, 2)
            }

            output.write(json.dumps(result) + "\n")
            output.flush()

            print("Prediction:", answer)
            print("Time:", round(elapsed_time, 2), "seconds")

    print("\nTest completed!")
    print("Saved predictions to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()