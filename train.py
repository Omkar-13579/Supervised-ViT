import os
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm


# ============================================================
# SETTINGS
# ============================================================

DATASET_DIR = "dataset"
TEST_DIR = os.path.join(DATASET_DIR, "test")

MODEL_PATH = "vit_tiny_512_epoch75.pth"

IMAGE_SIZE = 504
PADDED_SIZE = 512

BATCH_SIZE = 4
NUM_CLASSES = 3


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\nUsing device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# TEST TRANSFORM
# ============================================================

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.Pad(
        padding=4,
        fill=0
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )
])


# ============================================================
# LOAD TEST DATASET
# ============================================================

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)


class_names = test_dataset.classes

print("\nClasses:")

for index, class_name in enumerate(class_names):
    print(f"{index}: {class_name}")

print(f"\nTotal test images: {len(test_dataset)}")


# ============================================================
# LOAD MODEL
# ============================================================

model = timm.create_model(
    "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
    pretrained=False,
    num_classes=NUM_CLASSES,
    img_size=PADDED_SIZE
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)

model.eval()


print(f"\nLoaded model from Epoch: {checkpoint['epoch']}")


# ============================================================
# VARIABLES FOR METRICS
# ============================================================

all_predictions = []
all_labels = []

correct = 0
total = 0


# ============================================================
# EVALUATION
# ============================================================

print("\nEvaluating model...\n")

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)

        _, predictions = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (
            predictions == labels
        ).sum().item()

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.cpu().tolist()
        )


# ============================================================
# CONFUSION MATRIX
# ============================================================

confusion_matrix = [
    [0 for _ in range(NUM_CLASSES)]
    for _ in range(NUM_CLASSES)
]


for actual, predicted in zip(
    all_labels,
    all_predictions
):

    confusion_matrix[actual][predicted] += 1


# ============================================================
# CALCULATE METRICS MANUALLY
# ============================================================

accuracy = correct / total


class_precision = []
class_recall = []
class_f1 = []
class_support = []


for class_index in range(NUM_CLASSES):

    # True Positives
    tp = confusion_matrix[class_index][class_index]

    # False Positives
    fp = sum(
        confusion_matrix[row][class_index]
        for row in range(NUM_CLASSES)
        if row != class_index
    )

    # False Negatives
    fn = sum(
        confusion_matrix[class_index][column]
        for column in range(NUM_CLASSES)
        if column != class_index
    )

    # Support
    support = sum(
        confusion_matrix[class_index]
    )

    # Precision
    if tp + fp == 0:
        precision = 0.0
    else:
        precision = tp / (tp + fp)

    # Recall
    if tp + fn == 0:
        recall = 0.0
    else:
        recall = tp / (tp + fn)

    # F1 Score
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = (
            2 * precision * recall
        ) / (
            precision + recall
        )

    class_precision.append(precision)
    class_recall.append(recall)
    class_f1.append(f1)
    class_support.append(support)


# ============================================================
# WEIGHTED METRICS
# ============================================================

total_support = sum(class_support)

weighted_precision = sum(
    precision * support
    for precision, support in zip(
        class_precision,
        class_support
    )
) / total_support


weighted_recall = sum(
    recall * support
    for recall, support in zip(
        class_recall,
        class_support
    )
) / total_support


weighted_f1 = sum(
    f1 * support
    for f1, support in zip(
        class_f1,
        class_support
    )
) / total_support


# ============================================================
# PRINT FINAL RESULTS
# ============================================================

print("=" * 60)

print("FINAL TEST RESULTS")

print("=" * 60)

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {weighted_precision * 100:.2f}%")
print(f"Recall:    {weighted_recall * 100:.2f}%")
print(f"F1 Score:  {weighted_f1 * 100:.2f}%")


# ============================================================
# PER CLASS RESULTS
# ============================================================

print("\n" + "=" * 60)

print("PER-CLASS RESULTS")

print("=" * 60)


for class_index, class_name in enumerate(class_names):

    print(f"\n{class_name}")

    print(
        f"  Precision: "
        f"{class_precision[class_index] * 100:.2f}%"
    )

    print(
        f"  Recall:    "
        f"{class_recall[class_index] * 100:.2f}%"
    )

    print(
        f"  F1 Score:  "
        f"{class_f1[class_index] * 100:.2f}%"
    )

    print(
        f"  Support:   "
        f"{class_support[class_index]}"
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 60)

print("CONFUSION MATRIX")

print("=" * 60)

print("\nRows = Actual class")
print("Columns = Predicted class")

print("\nClasses:")

for index, class_name in enumerate(class_names):
    print(f"{index}: {class_name}")


print("\nMatrix:")

for row in confusion_matrix:
    print(row)