from pathlib import Path
from ollama import chat

# Locate the SiRax project folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Select the first generated image
image_path = PROJECT_ROOT / "images" / "generated" / "image_001.png"

if not image_path.exists():
    print("ERROR: Image not found:", image_path)
else:
    print("Sending image to Moondream...")

    response = chat(
        model="moondream",
        messages=[
            {
                "role": "user",
                "content": "Describe the objects you can see in this image.",
                "images": [str(image_path)]
            }
        ]
    )

    print("\nMOONDREAM RESPONSE:")
    print(response.message.content)