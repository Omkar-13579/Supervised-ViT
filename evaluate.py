import os
import torch
import timm
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "vit_tiny_512_epoch75.pth"
TEST_DIR = "dataset/test"

IMAGE_SIZE = 504
PADDED_SIZE = 512
BATCH_SIZE = 8

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# METRIC FUNCTIONS
# ============================================================

def calculate_metrics(confusion_matrix):
    num_classes = len(confusion_matrix)

    precisions = []
    recalls = []
    f1_scores = []

    total_correct = 0
    total_samples = 0

    for i in range(num_classes):

        tp = confusion_matrix[i][i]

        fp = sum(
            confusion_matrix[j][i]
            for j in range(num_classes)
            if j != i
        )

        fn = sum(
            confusion_matrix[i][j]
            for j in range(num_classes)
            if j != i
        )

        support = sum(confusion_matrix[i])

        precision = (
            tp / (tp + fp)
            if (tp + fp) > 0
            else 0.0
        )

        recall = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

        total_correct += tp
        total_samples += support

    accuracy = total_correct / total_samples

    macro_precision = sum(precisions) / num_classes
    macro_recall = sum(recalls) / num_classes
    macro_f1 = sum(f1_scores) / num_classes

    return (
        accuracy,
        macro_precision,
        macro_recall,
        macro_f1,
        precisions,
        recalls,
        f1_scores
    )


# ============================================================
# LOAD CHECKPOINT
# ============================================================

print("Using device:", DEVICE)

if DEVICE.type == "cuda":
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

print("\nLoading checkpoint...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

print("Checkpoint loaded successfully!")

print("\nCheckpoint information:")

if isinstance(checkpoint, dict):

    print("Epoch:", checkpoint.get("epoch", "Unknown"))

    print(
        "Image size:",
        checkpoint.get(
            "image_size",
            IMAGE_SIZE
        )
    )

    print(
        "Padded size:",
        checkpoint.get(
            "padded_size",
            PADDED_SIZE
        )
    )


# ============================================================
# GET CLASS NAMES
# ============================================================

if (
    isinstance(checkpoint, dict)
    and "class_names" in checkpoint
):

    class_names = checkpoint["class_names"]

else:

    class_names = [
        "Tomato___Early_blight",
        "Tomato___Septoria_leaf_spot",
        "Tomato___healthy"
    ]

num_classes = len(class_names)

print("\nClasses:")

for index, class_name in enumerate(class_names):
    print(f"{index}: {class_name}")


# ============================================================
# CREATE MODEL
# ============================================================

print("\nCreating ViT model...")

model = timm.create_model(
    "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
    pretrained=False,
    num_classes=num_classes,
    img_size=PADDED_SIZE
)

model = model.to(DEVICE)


# ============================================================
# LOAD MODEL WEIGHTS
# ============================================================

print("Loading model weights...")

if (
    isinstance(checkpoint, dict)
    and "model_state_dict" in checkpoint
):

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    model.load_state_dict(
        checkpoint
    )

print("Model weights loaded successfully!")

model.eval()


# ============================================================
# TEST TRANSFORM
# ============================================================

test_transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.Pad(
        (
            (PADDED_SIZE - IMAGE_SIZE) // 2,
            (PADDED_SIZE - IMAGE_SIZE) // 2,
            (PADDED_SIZE - IMAGE_SIZE) // 2,
            (PADDED_SIZE - IMAGE_SIZE) // 2
        )
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# ============================================================
# LOAD TEST DATASET
# ============================================================

if not os.path.exists(TEST_DIR):

    raise FileNotFoundError(
        f"\nTest directory not found: {TEST_DIR}\n"
        "Check the TEST_DIR path."
    )


test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=test_transform
)

print(
    "\nTest images:",
    len(test_dataset)
)

print(
    "Test class mapping:"
)

print(
    test_dataset.class_to_idx
)


# ============================================================
# CREATE TEST LOADER
# ============================================================

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# EVALUATE MODEL
# ============================================================

all_predictions = []
all_labels = []

correct_predictions = 0
total_predictions = 0

print("\nEvaluating model...\n")

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        correct_predictions += (
            predictions == labels
        ).sum().item()

        total_predictions += (
            labels.size(0)
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )


# ============================================================
# CREATE CONFUSION MATRIX
# ============================================================

confusion_matrix = np.zeros(
    (
        num_classes,
        num_classes
    ),
    dtype=int
)

for actual, predicted in zip(
    all_labels,
    all_predictions
):

    confusion_matrix[
        actual
    ][
        predicted
    ] += 1


# ============================================================
# CALCULATE METRICS
# ============================================================

(
    accuracy,
    precision,
    recall,
    f1_score,
    class_precisions,
    class_recalls,
    class_f1_scores
) = calculate_metrics(
    confusion_matrix
)


# ============================================================
# PRINT FINAL RESULTS
# ============================================================

print(
    "=" * 60
)

print(
    "FINAL TEST RESULTS"
)

print(
    "=" * 60
)

print(
    f"Accuracy:  {accuracy * 100:.2f}%"
)

print(
    f"Precision: {precision * 100:.2f}%"
)

print(
    f"Recall:    {recall * 100:.2f}%"
)

print(
    f"F1 Score:  {f1_score * 100:.2f}%"
)


# ============================================================
# PER-CLASS RESULTS
# ============================================================

print(
    "\n" + "=" * 60
)

print(
    "PER-CLASS RESULTS"
)

print(
    "=" * 60
)

for i, class_name in enumerate(class_names):

    support = sum(
        confusion_matrix[i]
    )

    print(
        f"\n{class_name}"
    )

    print(
        f"  Precision: "
        f"{class_precisions[i] * 100:.2f}%"
    )

    print(
        f"  Recall:    "
        f"{class_recalls[i] * 100:.2f}%"
    )

    print(
        f"  F1 Score:  "
        f"{class_f1_scores[i] * 100:.2f}%"
    )

    print(
        f"  Support:   "
        f"{support}"
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

print(
    "\n" + "=" * 60
)

print(
    "CONFUSION MATRIX"
)

print(
    "=" * 60
)

print(
    "\nRows = Actual class"
)

print(
    "Columns = Predicted class"
)

print(
    "\nClasses:"
)

for index, class_name in enumerate(class_names):

    print(
        f"{index}: {class_name}"
    )

print(
    "\nMatrix:"
)

for row in confusion_matrix:

    print(
        row.tolist()
    )


# ============================================================
# FINAL MESSAGE
# ============================================================

print(
    "\n" + "=" * 60
)

print(
    "EVALUATION COMPLETE"
)

print(
    "=" * 60
)