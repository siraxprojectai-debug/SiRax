from pathlib import Path
import json
import time
import ollama

# -------------------------------
# CONFIGURATION
# -------------------------------

MODEL_NAME = "qwen3-vl:4b"
NUMBER_OF_QUESTIONS = 50

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_FILE = PROJECT_ROOT / "dataset" / "final_dataset.jsonl"

OUTPUT_DIR = PROJECT_ROOT / "model_testing" / "predictions"
OUTPUT_FILE = OUTPUT_DIR / "qwen3vl_4b_50_predictions.jsonl"

IMAGE_DIR = PROJECT_ROOT / "Images" / "generated"

# -------------------------------
# HELPER FUNCTIONS
# -------------------------------

def load_dataset():
    records = []

    with open(DATASET_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def find_image(record):
    image_path = record.get("image_path")

    if image_path:
        path = Path(image_path)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        if path.is_file():
            return path

    image_id = str(record.get("image_id", ""))

    if image_id:
        for extension in [".png", ".jpg", ".jpeg", ".webp"]:
            candidate = IMAGE_DIR / f"{image_id}{extension}"

            if candidate.is_file():
                return candidate

    return None


def get_question(record):
    for key in ["question", "question_text", "prompt"]:
        value = record.get(key)

        if value:
            return str(value)

    return None


def ask_qwen(image_path, question):
    client = ollama.Client()

    response = client.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": (
                    "Inspect the image carefully and answer the question. "
                    "Count objects accurately. Do not guess. "
                    "Keep your answer short and direct.\n\n"
                    f"Question: {question}"
                ),
                "images": [str(image_path)]
            }
        ],
        options={
            "temperature": 0
        }
    )

    return response.message.content.strip()


# -------------------------------
# MAIN PROGRAM
# -------------------------------

def main():

    print("=" * 55)
    print("       SiRax - Qwen3-VL 4B TEST")
    print("=" * 55)

    if not DATASET_FILE.is_file():
        print("ERROR: Dataset file not found:")
        print(DATASET_FILE)
        return

    records = load_dataset()

    print("Total dataset records:", len(records))

    selected_records = records[:NUMBER_OF_QUESTIONS]

    print("Questions selected:", len(selected_records))
    print("Model:", MODEL_NAME)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    successful = 0
    failed = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as output:

        for index, record in enumerate(selected_records, start=1):

            question = get_question(record)
            image_path = find_image(record)

            print("\n" + "-" * 55)
            print(f"Question {index}/{len(selected_records)}")

            if not question:
                print("ERROR: Question field not found.")
                failed += 1
                continue

            if image_path is None:
                print("ERROR: Image not found.")
                print("Image ID:", record.get("image_id"))
                failed += 1
                continue

            print("Image:", image_path.name)
            print("Question:", question)

            start_time = time.time()

            try:
                prediction = ask_qwen(image_path, question)
                elapsed = round(time.time() - start_time, 2)

                result = {
                    "question_id": record.get("question_id", f"q_{index}"),
                    "image_id": record.get("image_id"),
                    "image_path": str(image_path.relative_to(PROJECT_ROOT)),
                    "question": question,
                    "prediction": prediction,
                    "model": MODEL_NAME,
                    "time_seconds": elapsed
                }

                successful += 1

                print("Qwen answer:", prediction)
                print("Time:", elapsed, "seconds")

            except Exception as error:

                failed += 1

                result = {
                    "question_id": record.get("question_id", f"q_{index}"),
                    "image_id": record.get("image_id"),
                    "question": question,
                    "prediction": "",
                    "model": MODEL_NAME,
                    "error": f"{type(error).__name__}: {error}"
                }

                print("ERROR:", error)

            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()

    print("\n" + "=" * 55)
    print("             TEST COMPLETED")
    print("=" * 55)

    print("Total selected:", len(selected_records))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Predictions saved at:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()