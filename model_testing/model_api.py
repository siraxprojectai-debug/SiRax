from pathlib import Path
import ollama


# ==========================================
# SiRax - Moondream Counting Test
# ==========================================

MODEL_NAME = "moondream"


def predict(image_path, question):

    image_path = Path(image_path)

    # Check image
    if not image_path.is_file():
        return "ERROR: Image not found"

    try:
        # Read image as bytes
        image_bytes = image_path.read_bytes()

        if not image_bytes:
            return "ERROR: Image is empty"

        # Connect to Ollama
        client = ollama.Client()

        # Send image and question to Moondream
        response = client.chat(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Carefully inspect the attached image. "
                        "Count the requested objects accurately. "
                        "Do not guess. Reply with only the number.\n\n"
                        f"Question: {question}"
                    ),
                    "images": [image_bytes]
                }
            ],
            options={
                "temperature": 0
            }
        )

        # Extract answer
        answer = response.message.content

        if not answer or not answer.strip():
            return "ERROR: Empty model response"

        return answer.strip()

    except Exception as error:
        return f"ERROR: {type(error).__name__}: {error}"


# ==========================================
# TEST ONE IMAGE
# ==========================================

if __name__ == "__main__":

    print("\n========== SiRax Counting Test ==========")

    # Project folder
    project_root = Path(__file__).resolve().parents[1]

    # First generated image
    image_path = (
        project_root
        / "Images"
        / "generated"
        / "image_001.png"
    )

    # Counting question
    question = "How many circles are present in the image?"

    print("Image:", image_path)
    print("Image exists:", image_path.is_file())

    if image_path.is_file():

        print("\nSending image to Moondream...")

        result = predict(image_path, question)

        print("\n========== MOONDREAM ANSWER ==========")
        print(result)

    else:
        print("\nERROR: Check the image folder path.")