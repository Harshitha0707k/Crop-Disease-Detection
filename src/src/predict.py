
# ============================================================
# CROP DISEASE DETECTION
# Image Prediction Module
# LeViT-128S + Bidirectional Mamba-Inspired Model
# ============================================================

import os
import argparse
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms

from model import HybridCropModel, CLASS_NAMES

# ---------------- CONFIGURATION ----------------

IMAGE_SIZE = 224
MODEL_PATH = "results/best_crop_model.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CONFIDENCE_THRESHOLD = 60.0

# ---------------- IMAGE PREPROCESSING ----------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ---------------- LOAD MODEL ----------------

def load_model():

    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Model weights not found: {MODEL_PATH}"
        )

    model = HybridCropModel(
        n_classes=len(CLASS_NAMES)
    ).to(DEVICE)

    state = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(state)
    model.eval()

    return model


# ---------------- PREDICT IMAGE ----------------

def predict_image(model, image_path):

    if not os.path.isfile(image_path):
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    image = Image.open(image_path).convert("RGB")

    input_tensor = transform(image)
    input_tensor = input_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = F.softmax(outputs, dim=1)

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

    predicted_class = CLASS_NAMES[prediction.item()]

    crop, disease = predicted_class.split("__", 1)

    confidence_percentage = confidence.item() * 100

    print("\n========== PREDICTION RESULT ==========")

    print("Image:", image_path)
    print("Crop:", crop)
    print("Condition:", "Healthy" if disease == "Healthy" else "Diseased")
    print("Predicted Disease:", disease.replace("_", " "))
    print(f"Confidence: {confidence_percentage:.2f}%")

    if confidence_percentage < CONFIDENCE_THRESHOLD:
        print("Warning: Low-confidence prediction.")
        print("Please verify the result.")

    print("\nTop 3 Predictions:")

    top_probabilities, top_indices = torch.topk(
        probabilities[0],
        k=3
    )

    for probability, index in zip(
        top_probabilities,
        top_indices
    ):

        name = CLASS_NAMES[index.item()]

        print(
            f"{name}: {probability.item() * 100:.2f}%"
        )

    return predicted_class, confidence_percentage


# ---------------- MAIN ----------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Crop Disease Prediction"
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the input leaf image"
    )

    args = parser.parse_args()

    model = load_model()

    predict_image(model, args.image)
