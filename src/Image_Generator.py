from PIL import Image, ImageDraw
import random
import json
from pathlib import Path

# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_FOLDER = PROJECT_ROOT / "images" / "generated"
METADATA_FOLDER = PROJECT_ROOT / "metadata"

IMAGE_WIDTH = 600
IMAGE_HEIGHT = 600

NUMBER_OF_IMAGES = 10
OBJECTS_PER_IMAGE = 20

SHAPES = ["circle", "square", "triangle"]

COLORS = ["red", "blue", "green", "yellow", "pink"]

MIN_SIZE = 45
MAX_SIZE = 75

PADDING = 20
MIN_GAP = 20

IMAGE_FOLDER.mkdir(parents=True, exist_ok=True)
METADATA_FOLDER.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CHECK OBJECT OVERLAP
# ==========================================

def overlaps(new_object, existing_objects):

    x1 = new_object["x"]
    y1 = new_object["y"]
    s1 = new_object["size"]

    for old_object in existing_objects:

        x2 = old_object["x"]
        y2 = old_object["y"]
        s2 = old_object["size"]

        separated = (
            x1 + s1 + MIN_GAP <= x2 or
            x2 + s2 + MIN_GAP <= x1 or
            y1 + s1 + MIN_GAP <= y2 or
            y2 + s2 + MIN_GAP <= y1
        )

        if not separated:
            return True

    return False


# ==========================================
# 3. DRAW OBJECT
# ==========================================

def draw_object(draw, obj):

    x = obj["x"]
    y = obj["y"]
    size = obj["size"]

    shape = obj["shape"]
    color = obj["color"]

    if shape == "circle":

        draw.ellipse(
            (x, y, x + size, y + size),
            fill=color
        )

    elif shape == "square":

        draw.rectangle(
            (x, y, x + size, y + size),
            fill=color
        )

    elif shape == "triangle":

        points = [
            (x + size // 2, y),
            (x, y + size),
            (x + size, y + size)
        ]

        draw.polygon(points, fill=color)


# ==========================================
# 4. GENERATE OBJECT DATA
# ==========================================

def generate_objects(image_number):

    seed = 1000 + image_number
    rng = random.Random(seed)

    objects = []

    for object_id in range(1, OBJECTS_PER_IMAGE + 1):

        placed = False

        for attempt in range(500):

            size = rng.randint(MIN_SIZE, MAX_SIZE)

            x = rng.randint(
                PADDING,
                IMAGE_WIDTH - size - PADDING
            )

            y = rng.randint(
                PADDING,
                IMAGE_HEIGHT - size - PADDING
            )

            new_object = {
                "object_id": object_id,
                "shape": rng.choice(SHAPES),
                "color": rng.choice(COLORS),
                "x": x,
                "y": y,
                "size": size
            }

            if not overlaps(new_object, objects):

                objects.append(new_object)
                placed = True
                break

        if not placed:

            raise RuntimeError(
                f"Could not place object {object_id} "
                f"in image {image_number}"
            )

    return objects, seed


# ==========================================
# 5. GENERATE ONE IMAGE
# ==========================================

def generate_image(image_number):

    image_id = f"image_{image_number:03d}"

    image = Image.new(
        "RGB",
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        "white"
    )

    draw = ImageDraw.Draw(image)

    objects, seed = generate_objects(image_number)

    for obj in objects:
        draw_object(draw, obj)

    # Save image
    image_path = IMAGE_FOLDER / f"{image_id}.png"

    image.save(image_path)

    # Save metadata
    metadata = {
        "image_id": image_id,
        "image_file": f"images/generated/{image_id}.png",
        "width": IMAGE_WIDTH,
        "height": IMAGE_HEIGHT,
        "random_seed": seed,
        "objects": objects
    }

    metadata_path = METADATA_FOLDER / f"{image_id}.json"

    with open(metadata_path, "w", encoding="utf-8") as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print(f"Generated {image_id}")
    print(f"Image: {image_path}")
    print(f"Metadata: {metadata_path}")
    print(f"Number of objects: {len(objects)}")
    print()


# ==========================================
# 6. GENERATE ALL IMAGES
# ==========================================

def main():

    for image_number in range(1, NUMBER_OF_IMAGES + 1):

        generate_image(image_number)

    print("All images and metadata generated successfully!")


if __name__ == "__main__":
    main()