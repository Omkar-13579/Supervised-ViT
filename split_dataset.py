import os
import random
import shutil

# -----------------------------
# SETTINGS
# -----------------------------

SOURCE_DIR = "dataset"

TRAIN_RATIO = 0.75
TEST_RATIO = 0.25

random.seed(42)

# -----------------------------
# CREATE OUTPUT FOLDERS
# -----------------------------

TRAIN_DIR = os.path.join(SOURCE_DIR, "train")
TEST_DIR = os.path.join(SOURCE_DIR, "test")

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(TEST_DIR, exist_ok=True)

# -----------------------------
# SPLIT EACH CLASS
# -----------------------------

for class_name in os.listdir(SOURCE_DIR):

    class_path = os.path.join(SOURCE_DIR, class_name)

    # Skip train and test folders
    if class_name in ["train", "test"]:
        continue

    if not os.path.isdir(class_path):
        continue

    images = [
        f for f in os.listdir(class_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    random.shuffle(images)

    total_images = len(images)

    train_count = int(total_images * TRAIN_RATIO)

    train_images = images[:train_count]
    test_images = images[train_count:]

    # Create class folders
    train_class_dir = os.path.join(TRAIN_DIR, class_name)
    test_class_dir = os.path.join(TEST_DIR, class_name)

    os.makedirs(train_class_dir, exist_ok=True)
    os.makedirs(test_class_dir, exist_ok=True)

    # Copy training images
    for image in train_images:

        source = os.path.join(class_path, image)
        destination = os.path.join(train_class_dir, image)

        shutil.copy2(source, destination)

    # Copy test images
    for image in test_images:

        source = os.path.join(class_path, image)
        destination = os.path.join(test_class_dir, image)

        shutil.copy2(source, destination)

    print(f"\nClass: {class_name}")
    print(f"Total: {total_images}")
    print(f"Train: {len(train_images)}")
    print(f"Test: {len(test_images)}")

print("\nDataset split completed successfully!")    