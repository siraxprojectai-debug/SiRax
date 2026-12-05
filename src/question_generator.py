import json
from pathlib import Path

# =========================================
# 1. PROJECT PATHS
# =========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METADATA_FOLDER = PROJECT_ROOT / "metadata"

PROMPT_FILE = PROJECT_ROOT / "prompts" / "question_templates.json"

OUTPUT_FOLDER = PROJECT_ROOT / "dataset"

OUTPUT_FILE = OUTPUT_FOLDER / "questions.jsonl"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


# =========================================
# 2. LOAD QUESTION TEMPLATES
# =========================================

with open(PROMPT_FILE, "r", encoding="utf-8") as file:

    template_data = json.load(file)

TEMPLATES = template_data["templates"]


# =========================================
# 3. GENERATE QUESTIONS FOR ONE IMAGE
# =========================================

def generate_questions(metadata):

    image_id = metadata["image_id"]

    image_path = metadata["image_file"]

    objects = metadata["objects"]

    questions = []

    question_number = 1

    # -------------------------------------
    # Loop through all question templates
    # -------------------------------------

    for template in TEMPLATES:

        question_type = template["type"]

        capability = template["capability"]

        question_text = template["question"]

        # OBJECT COUNTING BY SHAPE
        if question_type == "count_shape":

            for shape in ["circle", "square", "triangle"]:

                question = question_text.format(value=shape)

                questions.append({
                    "question_id": f"{image_id}_q{question_number:03d}",
                    "image_id": image_id,
                    "image_path": image_path,
                    "capability": capability,
                    "question": question,
                    "answer_spec": {
                        "operation": "count_shape",
                        "shape": shape
                    }
                })

                question_number += 1

        # OBJECT COUNTING BY COLOR
        elif question_type == "count_color":

            for color in ["red", "blue", "green", "yellow", "pink"]:

                question = question_text.format(value=color)

                questions.append({
                    "question_id": f"{image_id}_q{question_number:03d}",
                    "image_id": image_id,
                    "image_path": image_path,
                    "capability": capability,
                    "question": question,
                    "answer_spec": {
                        "operation": "count_color",
                        "color": color
                    }
                })

                question_number += 1

        # LARGEST OBJECT
        elif question_type in ["largest_shape", "largest_color"]:

            field = "shape" if question_type == "largest_shape" else "color"

            questions.append({
                "question_id": f"{image_id}_q{question_number:03d}",
                "image_id": image_id,
                "image_path": image_path,
                "capability": capability,
                "question": question_text,
                "answer_spec": {
                    "operation": "largest_object_field",
                    "field": field
                }
            })

            question_number += 1

        # TOPMOST OBJECT COLOR
        elif question_type == "topmost_color":

            questions.append({
                "question_id": f"{image_id}_q{question_number:03d}",
                "image_id": image_id,
                "image_path": image_path,
                "capability": capability,
                "question": question_text,
                "answer_spec": {
                    "operation": "topmost_object_field",
                    "field": "color"
                }
            })

            question_number += 1

        # OBJECT CLOSEST TO TOP-LEFT CORNER
        elif question_type == "top_left_shape":

            questions.append({
                "question_id": f"{image_id}_q{question_number:03d}",
                "image_id": image_id,
                "image_path": image_path,
                "capability": capability,
                "question": question_text,
                "answer_spec": {
                    "operation": "top_left_object_field",
                    "field": "shape"
                }
            })

            question_number += 1

        # SPATIAL REASONING
        elif question_type == "leftmost_above_rightmost":

            questions.append({
                "question_id": f"{image_id}_q{question_number:03d}",
                "image_id": image_id,
                "image_path": image_path,
                "capability": capability,
                "question": question_text,
                "answer_spec": {
                    "operation": "leftmost_above_rightmost"
                }
            })

            question_number += 1

    return questions


# =========================================
# 4. PROCESS ALL IMAGE METADATA
# =========================================

def main():

    all_questions = []

    metadata_files = sorted(
        METADATA_FOLDER.glob("image_*.json")
    )

    if not metadata_files:

        raise FileNotFoundError(
            "No image metadata found. Run image_generator.py first."
        )

    for metadata_file in metadata_files:

        with open(metadata_file, "r", encoding="utf-8") as file:

            metadata = json.load(file)

        questions = generate_questions(metadata)

        all_questions.extend(questions)

        print(
            f"{metadata['image_id']}: "
            f"{len(questions)} questions generated"
        )

    # -------------------------------------
    # SAVE QUESTIONS AS JSONL
    # -------------------------------------

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        for question in all_questions:

            file.write(
                json.dumps(question) + "\n"
            )

    print("\nQuestion generation completed!")

    print("Total images:", len(metadata_files))

    print("Total questions:", len(all_questions))

    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":

    main()