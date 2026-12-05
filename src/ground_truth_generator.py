import json
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METADATA_FOLDER = PROJECT_ROOT / "metadata"

QUESTIONS_FILE = PROJECT_ROOT / "dataset" / "questions.jsonl"

OUTPUT_FILE = PROJECT_ROOT / "dataset" / "ground_truth.jsonl"


# ==========================================
# 2. LOAD ALL METADATA
# ==========================================

def load_metadata():

    metadata_dictionary = {}

    metadata_files = sorted(
        METADATA_FOLDER.glob("image_*.json")
    )

    if not metadata_files:
        raise FileNotFoundError(
            "No metadata files found."
        )

    for metadata_file in metadata_files:

        with open(metadata_file, "r", encoding="utf-8") as file:

            metadata = json.load(file)

        image_id = metadata["image_id"]

        metadata_dictionary[image_id] = metadata

    return metadata_dictionary


# ==========================================
# 3. CALCULATE GROUND TRUTH
# ==========================================

def calculate_answer(question, metadata):

    objects = metadata["objects"]

    spec = question["answer_spec"]

    operation = spec["operation"]

    # --------------------------------------
    # COUNT OBJECTS BY SHAPE
    # --------------------------------------

    if operation == "count_shape":

        shape = spec["shape"]

        count = sum(
            1 for obj in objects
            if obj["shape"] == shape
        )

        return count

    # --------------------------------------
    # COUNT OBJECTS BY COLOR
    # --------------------------------------

    elif operation == "count_color":

        color = spec["color"]

        count = sum(
            1 for obj in objects
            if obj["color"] == color
        )

        return count

    # --------------------------------------
    # FIND LARGEST OBJECT
    # --------------------------------------

    elif operation == "largest_object_field":

        field = spec["field"]

        largest_size = max(
            obj["size"] for obj in objects
        )

        largest_objects = [
            obj for obj in objects
            if obj["size"] == largest_size
        ]

        # Avoid ambiguous answers
        if len(largest_objects) != 1:
            return None

        return largest_objects[0][field]

    # --------------------------------------
    # FIND TOPMOST OBJECT
    # --------------------------------------

    elif operation == "topmost_object_field":

        field = spec["field"]

        smallest_y = min(
            obj["y"] for obj in objects
        )

        topmost_objects = [
            obj for obj in objects
            if obj["y"] == smallest_y
        ]

        if len(topmost_objects) != 1:
            return None

        return topmost_objects[0][field]

    # --------------------------------------
    # FIND OBJECT CLOSEST TO TOP-LEFT
    # --------------------------------------

    elif operation == "top_left_object_field":

        field = spec["field"]

        def distance_from_top_left(obj):

            center_x = obj["x"] + obj["size"] / 2
            center_y = obj["y"] + obj["size"] / 2

            return center_x**2 + center_y**2

        distances = [
            distance_from_top_left(obj)
            for obj in objects
        ]

        minimum_distance = min(distances)

        closest_objects = [
            obj for obj in objects
            if distance_from_top_left(obj) == minimum_distance
        ]

        if len(closest_objects) != 1:
            return None

        return closest_objects[0][field]

    # --------------------------------------
    # SPATIAL REASONING
    # --------------------------------------

    elif operation == "leftmost_above_rightmost":

        leftmost_x = min(
            obj["x"] + obj["size"] / 2
            for obj in objects
        )

        rightmost_x = max(
            obj["x"] + obj["size"] / 2
            for obj in objects
        )

        leftmost_objects = [
            obj for obj in objects
            if obj["x"] + obj["size"] / 2 == leftmost_x
        ]

        rightmost_objects = [
            obj for obj in objects
            if obj["x"] + obj["size"] / 2 == rightmost_x
        ]

        if len(leftmost_objects) != 1 or len(rightmost_objects) != 1:
            return None

        leftmost = leftmost_objects[0]
        rightmost = rightmost_objects[0]

        left_y = leftmost["y"] + leftmost["size"] / 2
        right_y = rightmost["y"] + rightmost["size"] / 2

        return left_y < right_y

    else:

        raise ValueError(
            f"Unknown operation: {operation}"
        )


# ==========================================
# 4. PROCESS ALL QUESTIONS
# ==========================================

def main():

    metadata_dictionary = load_metadata()

    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError(
            "Questions file not found. Run question_generator.py first."
        )

    results = []

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            question = json.loads(line)

            image_id = question["image_id"]

            if image_id not in metadata_dictionary:
                raise ValueError(
                    f"Metadata missing for {image_id}"
                )

            metadata = metadata_dictionary[image_id]

            answer = calculate_answer(
                question,
                metadata
            )

            result = {
                "question_id": question["question_id"],
                "image_id": image_id,
                "question": question["question"],
                "capability": question["capability"],
                "ground_truth": answer,
                "status": "valid" if answer is not None else "ambiguous"
            }

            results.append(result)

    # ======================================
    # 5. SAVE GROUND TRUTH
    # ======================================

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        for result in results:

            file.write(
                json.dumps(result) + "\n"
            )

    valid_count = sum(
        1 for result in results
        if result["status"] == "valid"
    )

    ambiguous_count = len(results) - valid_count

    print("\nGROUND TRUTH GENERATION COMPLETED")

    print("Total questions:", len(results))

    print("Valid answers:", valid_count)

    print("Ambiguous questions:", ambiguous_count)

    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":

    main()