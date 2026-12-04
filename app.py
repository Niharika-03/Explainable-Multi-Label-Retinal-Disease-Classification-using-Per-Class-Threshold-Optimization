
from pathlib import Path
import os
import uuid
import io
import base64

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image, ImageFilter, UnidentifiedImageError
from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, send_from_directory
)
from werkzeug.utils import secure_filename


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
THRESHOLD_DIR = OUTPUT_DIR / "thresholds"

TRAINING_CSV = (
    BASE_DIR / "data" / "Training_Set" / "RFMiD_Training_Labels.csv"
)

UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

EXPLANATION_DIR = BASE_DIR / "static" / "explanations"
EXPLANATION_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
IMAGE_SIZE = 224
MAX_UPLOAD_SIZE = 12 * 1024 * 1024

# Integrated Gradients + SmoothGrad settings.
# Kept relatively small for CPU-based inference.
IG_STEPS = 16
SMOOTHGRAD_SAMPLES = 2
IG_BATCH_SIZE = 4
SMOOTHGRAD_NOISE_STD = 0.035

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

app = Flask(__name__)
app.secret_key = os.environ.get(
    "RETINAAI_SECRET",
    "retina-ai-local-development-key"
)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE


# ============================================================
# 2. MODEL CONFIGURATIONS
# ============================================================

MODEL_CONFIGS = {
    "mobilenet_v3_bce": {
        "architecture": "mobilenet_v3",
        "name": "MobileNetV3 + BCE",
        "checkpoint": "mobilenet_v3_bce_best.pth",
        "threshold": "mobilenet_v3_bce_thresholds.npz"
    },
    "mobilenet_v3_focal": {
        "architecture": "mobilenet_v3",
        "name": "MobileNetV3 + Focal",
        "checkpoint": "mobilenet_v3_focal_best.pth",
        "threshold": "mobilenet_v3_focal_thresholds.npz"
    },
    "swin_tiny_bce": {
        "architecture": "swin_tiny",
        "name": "Swin-Tiny + BCE",
        "checkpoint": "swin_tiny_bce_best.pth",
        "threshold": "swin_tiny_bce_thresholds.npz"
    },
    "swin_tiny_focal": {
        "architecture": "swin_tiny",
        "name": "Swin-Tiny + Focal",
        "checkpoint": "swin_tiny_focal_best.pth",
        "threshold": "swin_tiny_focal_thresholds.npz"
    }
}

MODEL_CACHE = {}
THRESHOLD_CACHE = {}


# ============================================================
# 3. DISEASE LABELS
# ============================================================

def load_disease_labels():

    if not TRAINING_CSV.exists():
        raise FileNotFoundError(
            f"Training label CSV not found: {TRAINING_CSV}"
        )

    df = pd.read_csv(TRAINING_CSV)

    excluded = {"ID", "Image", "Disease_Risk"}

    labels = [
        column for column in df.columns
        if column not in excluded
    ]

    if len(labels) != 45:
        raise ValueError(
            f"Expected 45 disease labels, found {len(labels)}."
        )

    return labels


LABELS = load_disease_labels()


# ============================================================
# 4. CHECKPOINT AND THRESHOLD PATHS
# ============================================================

def get_checkpoint_path(model_key):

    path = CHECKPOINT_DIR / MODEL_CONFIGS[model_key]["checkpoint"]

    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    return path


def get_threshold_path(model_key):

    path = THRESHOLD_DIR / MODEL_CONFIGS[model_key]["threshold"]

    if not path.is_file():
        raise FileNotFoundError(
            f"Threshold file not found: {path}"
        )

    return path


# ============================================================
# 5. LOAD SAVED THRESHOLDS
# ============================================================

def load_thresholds(model_key):

    if model_key in THRESHOLD_CACHE:
        return THRESHOLD_CACHE[model_key]

    path = get_threshold_path(model_key)

    with np.load(path, allow_pickle=False) as data:

        if "thresholds" not in data.files:
            raise ValueError(
                f"Threshold array missing in {path.name}"
            )

        values = np.asarray(
            data["thresholds"],
            dtype=np.float32
        ).reshape(-1)

        if "diseases" in data.files:
            names = [
                str(value) for value in data["diseases"].tolist()
            ]
        else:
            names = list(LABELS)

    if len(values) != len(names):
        raise ValueError(
            f"Threshold/disease count mismatch in {path.name}"
        )

    mapping = dict(zip(names, values.tolist()))

    missing = [
        label for label in LABELS
        if label not in mapping
    ]

    if missing:
        raise ValueError(
            f"Thresholds missing disease labels: {missing}"
        )

    thresholds = np.asarray(
        [mapping[label] for label in LABELS],
        dtype=np.float32
    )

    if not np.all(np.isfinite(thresholds)):
        raise ValueError("Invalid threshold values.")

    if np.any((thresholds < 0) | (thresholds > 1)):
        raise ValueError("Thresholds must be between 0 and 1.")

    THRESHOLD_CACHE[model_key] = thresholds

    return thresholds


# ============================================================
# 6. BUILD MODEL ARCHITECTURES
# ============================================================

def build_model(architecture):

    import torchvision.models as tv_models

    if architecture == "mobilenet_v3":

        model = tv_models.mobilenet_v3_large(
            weights=None
        )

        input_features = model.classifier[-1].in_features

        model.classifier[-1] = nn.Linear(
            input_features,
            len(LABELS)
        )

    elif architecture == "swin_tiny":

        import timm

        model = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=False,
            num_classes=len(LABELS)
        )

    else:
        raise ValueError(
            f"Unknown architecture: {architecture}"
        )

    return model


# ============================================================
# 7. LOAD TRAINED MODEL
# ============================================================

def load_model(model_key):

    if model_key not in MODEL_CONFIGS:
        raise ValueError("Invalid model configuration.")

    if model_key in MODEL_CACHE:
        return MODEL_CACHE[model_key]

    config = MODEL_CONFIGS[model_key]

    model = build_model(config["architecture"])

    checkpoint_path = get_checkpoint_path(model_key)

    try:
        state = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        state = torch.load(
            checkpoint_path,
            map_location=DEVICE
        )

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    if isinstance(state, dict) and any(
        key.startswith("module.") for key in state
    ):
        state = {
            key.replace("module.", "", 1): value
            for key, value in state.items()
        }

    model.load_state_dict(state, strict=True)

    model.to(DEVICE)
    model.eval()

    MODEL_CACHE[model_key] = model

    app.logger.info("Loaded model: %s", config["name"])

    return model


# ============================================================
# 8. IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image):

    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return transform(
        image.convert("RGB")
    ).unsqueeze(0).to(DEVICE)


# ============================================================
# 9. PREDICTION FUNCTIONS
# ============================================================

def predict_image(image, model_key):

    model = load_model(model_key)

    tensor = preprocess_image(image)

    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.sigmoid(
            logits
        ).cpu().numpy().reshape(-1)

    if len(probabilities) != len(LABELS):
        raise RuntimeError(
            "Model output does not match the 45 disease labels."
        )

    thresholds = load_thresholds(model_key)

    return probabilities, thresholds


def get_decision_thresholds(thresholds, method):

    if method == "fixed":
        return np.full(
            len(LABELS),
            0.5,
            dtype=np.float32
        )

    if method == "tuned":
        return thresholds

    raise ValueError("Unknown threshold method.")


def generate_results(probabilities, thresholds, method):

    cutoffs = get_decision_thresholds(
        thresholds,
        method
    )

    results = []

    for label, probability, cutoff in zip(
        LABELS,
        probabilities,
        cutoffs
    ):

        results.append({
            "disease": label,
            "probability": float(probability),
            "threshold": float(cutoff),
            "positive": bool(probability >= cutoff)
        })

    results.sort(
        key=lambda item: item["probability"],
        reverse=True
    )

    return results


# ============================================================
# 10. IMAGE UPLOAD HELPERS
# ============================================================

def save_uploaded_image(file):

    if not file or not file.filename:
        raise ValueError("Please select a retinal image.")

    extension = (
        file.filename.rsplit(".", 1)[-1].lower()
        if "." in file.filename else ""
    )

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Upload JPG, JPEG or PNG images only.")

    safe_name = secure_filename(
        file.filename
    ) or "retinal_image"

    unique_name = (
        f"{uuid.uuid4().hex}_{safe_name}"
    )

    destination = UPLOAD_DIR / unique_name

    try:
        image = Image.open(file.stream).convert("RGB")

        image.save(
            destination,
            format="JPEG",
            quality=95
        )

    except (UnidentifiedImageError, OSError):
        raise ValueError("Invalid image file.")

    return destination


def open_uploaded_image(filename):

    if not filename:
        raise ValueError("No uploaded image was supplied.")

    safe_name = Path(filename).name
    path = UPLOAD_DIR / safe_name

    if not path.is_file():
        raise FileNotFoundError(
            "Uploaded image not found. Please upload again."
        )

    return Image.open(path).convert("RGB"), path


# ============================================================
# 11. EXPLAINABILITY — LAYERCAM + OCCLUSION SENSITIVITY
# ============================================================

def normalize_cam(cam):
    cam = np.asarray(cam, dtype=np.float32)
    cam = np.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)

    cam = np.maximum(cam, 0)
    maximum = float(cam.max())

    if maximum > 1e-8:
        cam = cam / maximum

    return np.clip(cam, 0, 1)


def render_explanation_image(image, attribution):
    """
    Displays original retinal image beside its explanation.
    Uses a restrained overlay instead of a saturated full-image heatmap.
    """
    import matplotlib
    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    original = image.convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    attribution = normalize_cam(attribution)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(9, 4.5),
        dpi=150
    )

    axes[0].imshow(original)
    axes[0].set_title("Original retinal image", fontsize=11)

    axes[1].imshow(original)
    axes[1].imshow(
        attribution,
        cmap="turbo",
        alpha=np.clip(attribution * 0.55, 0, 0.55),
        vmin=0,
        vmax=1
    )
    axes[1].set_title("Disease-specific explanation", fontsize=11)

    for axis in axes:
        axis.axis("off")

    fig.tight_layout(pad=1.2)

    buffer = io.BytesIO()
    fig.savefig(
        buffer,
        format="png",
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)

    buffer.seek(0)

    return base64.b64encode(
        buffer.read()
    ).decode("utf-8")


# ============================================================
# 12. MOBILENETV3 — LAYERCAM
# ============================================================

def generate_mobilenet_layercam(
    model,
    image,
    disease_index
):
    """
    LayerCAM:
    Uses positive gradients at each spatial location,
    multiplied by the corresponding feature activations.
    """

    # Use an earlier spatial feature layer rather than the
    # final compressed feature layer.
    target_layer = model.features[-4]

    captured = {}

    def forward_hook(module, inputs, output):
        captured["activation"] = output

        if output.requires_grad:
            output.register_hook(
                lambda grad: captured.__setitem__(
                    "gradient", grad.detach()
                )
            )

    handle = target_layer.register_forward_hook(forward_hook)

    try:
        tensor = preprocess_image(image)

        model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            logits = model(tensor)
            score = logits[0, disease_index]
            score.backward()

        activation = captured.get("activation")
        gradient = captured.get("gradient")

        if activation is None or gradient is None:
            raise RuntimeError(
                "LayerCAM could not capture feature gradients."
            )

        if activation.ndim != 4 or gradient.ndim != 4:
            raise RuntimeError(
                "Unexpected MobileNet feature dimensions."
            )

        # LayerCAM weights each spatial location using
        # its positive gradient.
        positive_gradient = torch.relu(gradient)

        cam = torch.sum(
            positive_gradient * activation,
            dim=1,
            keepdim=True
        )

        cam = torch.relu(cam)

        cam = F.interpolate(
            cam,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        cam = cam[0, 0].detach().cpu().numpy()

        return normalize_cam(cam)

    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


# ============================================================
# 13. SWIN-TINY — OCCLUSION SENSITIVITY
# ============================================================

def generate_swin_occlusion(
    model,
    image,
    disease_index,
    patch_size=32,
    stride=24,
    batch_size=16
):
    """
    Occlusion Sensitivity:
    Covers image patches and measures how much the selected
    disease probability decreases when each patch is hidden.

    The normalized black value in ImageNet-normalized input
    corresponds approximately to the dataset mean colour.
    """

    tensor = preprocess_image(image)

    model.eval()

    with torch.inference_mode():
        original_logits = model(tensor)
        original_probability = torch.sigmoid(
            original_logits[0, disease_index]
        ).item()

    _, channels, height, width = tensor.shape

    locations = []

    y_positions = list(
        range(0, max(height - patch_size + 1, 1), stride)
    )
    x_positions = list(
        range(0, max(width - patch_size + 1, 1), stride)
    )

    # Ensure the bottom and right borders are covered.
    if not y_positions or y_positions[-1] != height - patch_size:
        y_positions.append(height - patch_size)

    if not x_positions or x_positions[-1] != width - patch_size:
        x_positions.append(width - patch_size)

    for y in y_positions:
        for x in x_positions:
            locations.append((y, x))

    scores = []

    for start in range(0, len(locations), batch_size):

        batch_locations = locations[
            start:start + batch_size
        ]

        masked_batch = tensor.repeat(
            len(batch_locations), 1, 1, 1
        )

        for index, (y, x) in enumerate(batch_locations):
            masked_batch[
                index,
                :,
                y:y + patch_size,
                x:x + patch_size
            ] = 0.0

        with torch.inference_mode():
            masked_logits = model(masked_batch)

            masked_probabilities = torch.sigmoid(
                masked_logits[:, disease_index]
            ).cpu().numpy()

        for probability in masked_probabilities:
            # Positive value means hiding the patch reduced
            # the selected disease probability.
            scores.append(
                max(
                    0.0,
                    original_probability - float(probability)
                )
            )

    # Place patch-level scores back into image coordinates.
    attribution = np.zeros(
        (height, width),
        dtype=np.float32
    )

    counts = np.zeros_like(attribution)

    for (y, x), score in zip(locations, scores):

        attribution[
            y:y + patch_size,
            x:x + patch_size
        ] += score

        counts[
            y:y + patch_size,
            x:x + patch_size
        ] += 1.0

    attribution = attribution / np.maximum(counts, 1.0)

    return normalize_cam(attribution)


# ============================================================
# 14. CREATE ONE EXPLANATION PER POSITIVE DISEASE
# ============================================================

def create_explanation(
    image,
    model_key,
    disease_index,
    probability,
    threshold
):
    if disease_index < 0 or disease_index >= len(LABELS):
        raise ValueError("Invalid disease index.")

    model = load_model(model_key)

    architecture = MODEL_CONFIGS[model_key]["architecture"]

    try:

        if architecture == "mobilenet_v3":

            attribution = generate_mobilenet_layercam(
                model,
                image,
                disease_index
            )

            method_name = "LayerCAM"

        elif architecture == "swin_tiny":

            attribution = generate_swin_occlusion(
                model,
                image,
                disease_index
            )

            method_name = "Occlusion Sensitivity"

        else:
            raise ValueError("Unsupported model architecture.")

        encoded_image = render_explanation_image(
            image,
            attribution
        )

        return {
            "available": True,
            "disease": LABELS[disease_index],
            "probability": float(probability),
            "threshold": float(threshold),
            "method": method_name,
            "image": encoded_image
        }

    except Exception as error:

        app.logger.exception(
            "Explanation failed for disease %s using %s",
            LABELS[disease_index],
            model_key
        )

        return {
            "available": False,
            "disease": LABELS[disease_index],
            "probability": float(probability),
            "threshold": float(threshold),
            "method": (
                "LayerCAM"
                if architecture == "mobilenet_v3"
                else "Occlusion Sensitivity"
            ),
            "reason": str(error)
        }


# ============================================================
# 15. GENERATE EXPLANATIONS FOR ALL POSITIVE DISEASES
# ============================================================

def generate_positive_explanations(
    image,
    model_key,
    positives
):
    """
    The positives list is already sorted by probability.
    Generate a separate explanation for each positive disease.
    Negative predictions are never passed to this function.
    """

    explanations = []

    for item in positives:

        disease = item["disease"]
        disease_index = LABELS.index(disease)

        explanation = create_explanation(
            image=image,
            model_key=model_key,
            disease_index=disease_index
        )

        explanation["probability"] = item["probability"]
        explanation["threshold"] = item["threshold"]
        explanation["positive"] = item["positive"]

        explanations.append(explanation)

    return explanations


# ============================================================
# 16. GLOBAL TEMPLATE VARIABLES
# ============================================================

@app.context_processor
def inject_global_variables():

    return {
        "model_names": {
            key: config["name"]
            for key, config in MODEL_CONFIGS.items()
        },
        "disease_count": len(LABELS),
        "model_count": len(MODEL_CONFIGS)
    }


# ============================================================
# 17. HOME AND DASHBOARD
# ============================================================

@app.route("/")
def home():

    summary_file = OUTPUT_DIR / "global_summary_results.csv"

    summary = []

    if summary_file.exists():
        summary = pd.read_csv(
            summary_file
        ).to_dict("records")

    return render_template(
        "home.html",
        page="home",
        summary=summary,
        labels_count=len(LABELS)
    )


@app.route("/dashboard")
def dashboard():

    return redirect(url_for("home"))


# ============================================================
# 18. PREDICTION ROUTE WITH AUTOMATIC EXPLANATIONS
# ============================================================

@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "GET":

        return render_template(
            "predict.html",
            page="prediction",
            results=None,
            explanations=None,
            comparisons=None,
            positives=[],
            positive_count=0,
            selected_model="swin_tiny_focal",
            method="tuned",
            preview_url=None,
            image_name=None,
            selected_disease=None
        )

    model_key = request.form.get(
        "model",
        "swin_tiny_focal"
    )

    method = request.form.get(
        "threshold_method",
        "tuned"
    )

    try:

        if model_key not in MODEL_CONFIGS:
            raise ValueError("Select a valid model.")

        if method not in {"fixed", "tuned"}:
            raise ValueError("Select a valid threshold method.")

        image_path = save_uploaded_image(
            request.files.get("retinal_image")
        )

        image = Image.open(image_path).convert("RGB")

        probabilities, thresholds = predict_image(
            image,
            model_key
        )

        results = generate_results(
            probabilities,
            thresholds,
            method
        )

        positives = [
            row for row in results
            if row["positive"]
        ]

        # results are already sorted by probability descending.
        # Therefore the first positive is the default selection.
        explanations = []

        for item in positives:

            disease_index = LABELS.index(item["disease"])

            explanation = create_explanation(
                image=image,
                model_key=model_key,
                disease_index=disease_index,
                probability=item["probability"],
                threshold=item["threshold"]
            )

            explanations.append(explanation)

        selected_disease = (
            explanations[0]["disease"]
            if explanations
            else None
        )

        return render_template(
            "predict.html",
            page="prediction",
            results=results,
            explanations=explanations,
            comparisons=None,
            positives=positives,
            positive_count=len(positives),
            selected_model=model_key,
            method=method,
            selected_disease=selected_disease,
            image_name=image_path.name,
            preview_url=url_for(
                "uploaded_file",
                filename=image_path.name
            )
        )

    except Exception as error:

        app.logger.exception("Image analysis failed")

        flash(str(error), "error")

        return render_template(
            "predict.html",
            page="prediction",
            results=None,
            explanations=None,
            comparisons=None,
            positives=[],
            positive_count=0,
            selected_model=model_key,
            method=method,
            preview_url=None,
            image_name=None,
            selected_disease=None
        )


# ============================================================
# 19. FOUR-MODEL IMAGE COMPARISON
# ============================================================

@app.route("/compare-image", methods=["POST"])
def compare_image():

    filename = request.form.get("image_name")

    method = request.form.get(
        "threshold_method",
        "tuned"
    )

    try:

        if method not in {"fixed", "tuned"}:
            raise ValueError("Invalid threshold method.")

        image, image_path = open_uploaded_image(filename)

        comparisons = []

        for model_key, config in MODEL_CONFIGS.items():

            probabilities, thresholds = predict_image(
                image,
                model_key
            )

            results = generate_results(
                probabilities,
                thresholds,
                method
            )

            positive_results = [
                row for row in results
                if row["positive"]
            ]

            comparisons.append({
                "key": model_key,
                "name": config["name"],
                "positive_count": len(positive_results),
                "negative_count": (
                    len(LABELS) - len(positive_results)
                ),
                "top_results": results[:8],
                "all_results": results
            })

        return render_template(
            "predict.html",
            page="prediction",
            results=None,
            explanations=None,
            comparisons=comparisons,
            positives=[],
            positive_count=0,
            selected_model="swin_tiny_focal",
            method=method,
            image_name=image_path.name,
            preview_url=url_for(
                "uploaded_file",
                filename=image_path.name
            )
        )

    except Exception as error:

        app.logger.exception(
            "Four-model comparison failed"
        )

        flash(str(error), "error")

        return redirect(url_for("predict"))


# ============================================================
# 20. RESEARCH PAGE: CSV CONFIGURATION
# ============================================================

PER_CLASS_FILES = {

    "mobilenet_v3_bce": {
        "fixed": "per_class_mobilenet_v3_bce_fixed_05.csv",
        "tuned": "per_class_mobilenet_v3_bce_validation_tuned.csv"
    },

    "mobilenet_v3_focal": {
        "fixed": "per_class_mobilenet_v3_focal_fixed_05.csv",
        "tuned": "per_class_mobilenet_v3_focal_validation_tuned.csv"
    },

    "swin_tiny_bce": {
        "fixed": "per_class_swin_tiny_bce_fixed_05.csv",
        "tuned": "per_class_swin_tiny_bce_validation_tuned.csv"
    },

    "swin_tiny_focal": {
        "fixed": "per_class_swin_tiny_focal_fixed_05.csv",
        "tuned": "per_class_swin_tiny_focal_validation_tuned.csv"
    }
}


def read_research_csv(path):

    if not path.is_file():

        app.logger.warning(
            "Research CSV missing: %s",
            path
        )

        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except Exception:

        app.logger.exception(
            "Could not read research CSV: %s",
            path
        )

        return pd.DataFrame()


# ============================================================
# 21. LOAD THRESHOLD RECORDS FOR RESEARCH PAGE
# ============================================================

def load_threshold_records(model_key):

    path = get_threshold_path(model_key)

    with np.load(path, allow_pickle=False) as data:

        if "thresholds" not in data.files:
            raise ValueError(
                f"'thresholds' array missing in {path.name}"
            )

        values = np.asarray(
            data["thresholds"],
            dtype=np.float32
        ).reshape(-1)

        if "diseases" in data.files:

            names = [
                str(value)
                for value in data["diseases"].tolist()
            ]

        else:
            names = list(LABELS)

    if len(values) != len(names):
        raise ValueError(
            f"Threshold/disease count mismatch in {path.name}"
        )

    mapping = dict(zip(names, values.tolist()))

    missing = [
        label for label in LABELS
        if label not in mapping
    ]

    if missing:
        raise ValueError(
            f"Thresholds missing labels: {missing}"
        )

    ordered = np.asarray(
        [mapping[label] for label in LABELS],
        dtype=float
    )

    if (
        not np.all(np.isfinite(ordered))
        or np.any((ordered < 0) | (ordered > 1))
    ):
        raise ValueError(
            "Thresholds must be finite values between 0 and 1."
        )

    return [
        {
            "disease": label,
            "fixed_threshold": 0.5,
            "tuned_threshold": float(mapping[label])
        }
        for label in LABELS
    ]


# ============================================================
# 22. LONG-TAIL DISEASE ANALYSIS — RQ1
# ============================================================

def load_long_tail_analysis(model_key):

    distribution_path = (
        OUTPUT_DIR
        / "tables"
        / "disease_distribution_all_45.csv"
    )

    distribution = read_research_csv(
        distribution_path
    )

    result = {
        "rows": [],
        "long_tail_count": 0,
        "higher_support_count": 0,
        "unseen_count": 0,
        "eligible_count": 0,
        "well_count": 0,
        "moderate_count": 0,
        "low_count": 0,
        "zero_test_count": 0,
        "message": None
    }

    required_distribution = {
        "Disease",
        "Training_Positive_Samples",
        "Test_Positive_Samples"
    }

    if (
        distribution.empty
        or not required_distribution.issubset(
            distribution.columns
        )
    ):

        result["message"] = (
            "Disease distribution file is missing or incomplete."
        )

        return result

    fixed_path = (
        OUTPUT_DIR / PER_CLASS_FILES[model_key]["fixed"]
    )

    tuned_path = (
        OUTPUT_DIR / PER_CLASS_FILES[model_key]["tuned"]
    )

    fixed = read_research_csv(fixed_path)
    tuned = read_research_csv(tuned_path)

    required_metrics = {
        "disease",
        "f1-score",
        "precision",
        "recall"
    }

    if (
        tuned.empty
        or not required_metrics.issubset(tuned.columns)
    ):

        result["message"] = (
            "The selected model's validation-tuned per-disease "
            "report is missing or incomplete."
        )

        return result

    if (
        not fixed.empty
        and {"disease", "f1-score"}.issubset(fixed.columns)
    ):

        fixed = fixed[
            ["disease", "f1-score"]
        ].rename(
            columns={"f1-score": "fixed_f1"}
        )

    else:

        fixed = pd.DataFrame(
            columns=["disease", "fixed_f1"]
        )

    distribution = distribution.copy()

    for column in [
        "Training_Positive_Samples",
        "Test_Positive_Samples"
    ]:

        distribution[column] = pd.to_numeric(
            distribution[column],
            errors="coerce"
        ).fillna(0).astype(int)

    for column in [
        "f1-score",
        "precision",
        "recall"
    ]:

        tuned[column] = pd.to_numeric(
            tuned[column],
            errors="coerce"
        )

    merged = distribution.merge(
        tuned[
            ["disease", "f1-score", "precision", "recall"]
        ],
        left_on="Disease",
        right_on="disease",
        how="left"
    )

    merged = merged.merge(
        fixed,
        left_on="Disease",
        right_on="disease",
        how="left",
        suffixes=("", "_fixed")
    )

    result["higher_support_count"] = int(
        (
            merged["Training_Positive_Samples"] >= 32
        ).sum()
    )

    result["long_tail_count"] = int(
        merged["Training_Positive_Samples"].between(
            1, 28
        ).sum()
    )

    result["unseen_count"] = int(
        (
            merged["Training_Positive_Samples"] == 0
        ).sum()
    )

    long_tail = merged[
        merged["Training_Positive_Samples"].between(
            1, 28
        )
    ].copy()

    result["zero_test_count"] = int(
        (
            long_tail["Test_Positive_Samples"] <= 0
        ).sum()
    )

    eligible = long_tail[
        long_tail["Test_Positive_Samples"] > 0
    ].copy()

    eligible = eligible[
        eligible["f1-score"].notna()
    ].copy()

    for _, row in eligible.iterrows():

        f1 = float(row["f1-score"])

        if f1 >= 0.50:

            category = "Well-performing"
            result["well_count"] += 1

        elif f1 >= 0.30:

            category = "Moderate"
            result["moderate_count"] += 1

        else:

            category = "Low-performing"
            result["low_count"] += 1

        fixed_f1 = row.get("fixed_f1")

        result["rows"].append({

            "disease": str(row["Disease"]),

            "train_support": int(
                row["Training_Positive_Samples"]
            ),

            "test_support": int(
                row["Test_Positive_Samples"]
            ),

            "fixed_f1": (
                float(fixed_f1)
                if pd.notna(fixed_f1)
                else None
            ),

            "precision": (
                float(row["precision"])
                if pd.notna(row["precision"])
                else None
            ),

            "recall": (
                float(row["recall"])
                if pd.notna(row["recall"])
                else None
            ),

            "f1": f1,

            "category": category

        })

    result["rows"].sort(
        key=lambda item: (
            -item["f1"],
            item["disease"]
        )
    )

    result["eligible_count"] = len(
        result["rows"]
    )

    if not result["rows"]:

        result["message"] = (
            "No eligible long-tail disease results were found "
            "for this model. Check the per-class report and "
            "disease distribution file."
        )

    return result


# ============================================================
# 23. RESEARCH PAGE ROUTE — RQ1 AND RQ2
# ============================================================

@app.route("/research")
def research():

    summary_path = (
        OUTPUT_DIR / "global_summary_results.csv"
    )

    summary_frame = read_research_csv(
        summary_path
    )

    summary = []

    if not summary_frame.empty:

        required_summary = {
            "model",
            "loss",
            "macro_auc",
            "map",
            "f1_fixed",
            "f1_tuned"
        }

        if required_summary.issubset(
            summary_frame.columns
        ):

            for column in [
                "macro_auc",
                "map",
                "f1_fixed",
                "f1_tuned"
            ]:

                summary_frame[column] = pd.to_numeric(
                    summary_frame[column],
                    errors="coerce"
                )

            summary = summary_frame.dropna(
                subset=[
                    "macro_auc",
                    "map",
                    "f1_fixed",
                    "f1_tuned"
                ]
            ).to_dict("records")

        else:

            app.logger.error(
                "global_summary_results.csv is missing columns: %s",
                sorted(
                    required_summary - set(summary_frame.columns)
                )
            )

    model_options = {
        key: {"label": config["name"]}
        for key, config in MODEL_CONFIGS.items()
    }

    selected_model = request.args.get(
        "model",
        "swin_tiny_focal"
    )

    if selected_model not in model_options:
        selected_model = "swin_tiny_focal"

    long_tail = load_long_tail_analysis(
        selected_model
    )

    threshold_data = []
    threshold_stats = None
    threshold_error = None

    try:

        threshold_data = load_threshold_records(
            selected_model
        )

        values = np.asarray(
            [
                item["tuned_threshold"]
                for item in threshold_data
            ],
            dtype=float
        )

        threshold_stats = {

            "minimum": float(values.min()),

            "maximum": float(values.max()),

            "mean": float(values.mean()),

            "median": float(np.median(values)),

            "lower_count": int(
                np.sum(values < 0.5)
            ),

            "equal_count": int(
                np.sum(
                    np.isclose(
                        values,
                        0.5,
                        atol=1e-8
                    )
                )
            ),

            "higher_count": int(
                np.sum(values > 0.5)
            )

        }

    except Exception as error:

        app.logger.exception(
            "Could not load thresholds for %s",
            selected_model
        )

        threshold_error = str(error)

    selected_architecture = (
        MODEL_CONFIGS[selected_model]["architecture"]
    )

    selected_loss = (
        "focal"
        if selected_model.endswith("_focal")
        else "bce"
    )

    selected_summary = next(
        (
            row for row in summary
            if str(row.get("model", "")).lower()
            == selected_architecture
            and str(row.get("loss", "")).lower()
            == selected_loss
        ),
        None
    )

    return render_template(
        "research.html",
        page="research",
        summary=summary,
        model_options=model_options,
        selected_model=selected_model,
        selected_summary=selected_summary,
        long_tail=long_tail,
        threshold_data=threshold_data,
        threshold_stats=threshold_stats,
        threshold_error=threshold_error
    )


# ============================================================
# 24. OLD DISEASE ANALYSIS PAGE REDIRECT
# ============================================================

@app.route("/disease-analysis")
def disease_analysis():

    return redirect(
        url_for("research")
    )


# ============================================================
# 25. SERVE UPLOADED IMAGES
# ============================================================

@app.route("/uploads/<filename>")
def uploaded_file(filename):

    safe_name = Path(filename).name

    return send_from_directory(
        UPLOAD_DIR,
        safe_name
    )


# ============================================================
# 26. ERROR HANDLERS
# ============================================================

@app.errorhandler(413)
def file_too_large(error):

    flash(
        "Image is too large. Maximum allowed size is 12 MB.",
        "error"
    )

    return redirect(
        url_for("predict")
    )


@app.errorhandler(404)
def page_not_found(error):

    return "Page not found.", 404


# ============================================================
# 27. START APPLICATION
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print(
        "RETINAAI — MULTI-LABEL RETINAL DISEASE CLASSIFICATION"
    )
    print("=" * 60)

    print("Device:", DEVICE)
    print("Disease labels:", len(LABELS))

    print("\nCheckpoint and threshold availability:")

    for key, config in MODEL_CONFIGS.items():

        checkpoint_ok = (
            CHECKPOINT_DIR / config["checkpoint"]
        ).exists()

        threshold_ok = (
            THRESHOLD_DIR / config["threshold"]
        ).exists()

        print(
            f"{config['name']}: "
            f"checkpoint={checkpoint_ok}, "
            f"thresholds={threshold_ok}"
        )

    print(
        "\nStarting RetinaAI at http://127.0.0.1:5000"
    )

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
