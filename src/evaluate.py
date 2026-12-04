
import os
import yaml
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
from tqdm import tqdm

from dataset import RFMiDDataset, get_transforms
from models import get_model
from metrics import compute_metrics, compute_tuned_metrics


def extract_predictions(model, data_loader, device, desc="Evaluating"):
    """Generate probabilities and collect actual labels."""

    model.eval()

    all_probs = []
    all_targets = []

    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc=desc):
            images = images.to(device)

            outputs = model(images)
            probabilities = torch.sigmoid(outputs)

            all_probs.append(probabilities.cpu())
            all_targets.append(labels.cpu())

    if not all_probs:
        raise ValueError(f"No predictions generated during {desc}.")

    return (
        torch.cat(all_probs, dim=0).numpy(),
        torch.cat(all_targets, dim=0).numpy()
    )


def save_classification_report(
    targets, predictions, class_names, output_path
):
    """Save disease-wise classification metrics."""

    report = classification_report(
        targets,
        predictions,
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.index.name = "disease"
    report_df.to_csv(output_path)

    print(f"[SAVED] {output_path}")


def load_saved_thresholds(model_name, loss_type, class_names):
    """Load thresholds prepared using validation data."""

    threshold_path = (
        f"outputs/thresholds/"
        f"{model_name}_{loss_type}_thresholds.npz"
    )

    if not os.path.exists(threshold_path):
        raise FileNotFoundError(
            f"Threshold file not found: {threshold_path}\n"
            "Run: python src/prepare_thresholds.py"
        )

    saved_data = np.load(threshold_path, allow_pickle=False)

    thresholds = saved_data["thresholds"].astype(float)
    saved_diseases = saved_data["diseases"].astype(str).tolist()

    saved_data.close()

    if saved_diseases != class_names:
        raise ValueError(
            f"Disease label order mismatch in {threshold_path}"
        )

    if len(thresholds) != len(class_names):
        raise ValueError(
            f"Expected {len(class_names)} thresholds, "
            f"but found {len(thresholds)}."
        )

    if not np.all(np.isfinite(thresholds)):
        raise ValueError("Threshold file contains invalid values.")

    if np.any((thresholds < 0) | (thresholds > 1)):
        raise ValueError("Thresholds must be between 0 and 1.")

    print(f"[LOADED] {threshold_path}")
    print(
        f"Threshold range: "
        f"{thresholds.min():.3f} to {thresholds.max():.3f}"
    )

    return thresholds


def evaluate_model():

    # --------------------------------------------------
    # 1. LOAD CONFIGURATION
    # --------------------------------------------------

    with open("configs/config.yaml", "r") as file:
        config = yaml.safe_load(file)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\n" + "=" * 70)
    print("RFMiD - FINAL TEST EVALUATION")
    print("=" * 70)
    print("Device:", device)

    # --------------------------------------------------
    # 2. LOAD DISEASE LABEL NAMES
    # --------------------------------------------------

    df_test_meta = pd.read_csv(config["test_csv"])

    excluded_columns = ["ID", "Image", "Disease_Risk"]

    class_names = [
        col for col in df_test_meta.columns
        if col not in excluded_columns
    ]

    if len(class_names) != config["num_classes"]:
        raise ValueError(
            f"Expected {config['num_classes']} labels, "
            f"but found {len(class_names)}."
        )

    print("\nNumber of disease labels:", len(class_names))

    # --------------------------------------------------
    # 3. LOAD TEST DATASET
    # --------------------------------------------------

    _, val_transform = get_transforms(config["img_size"])

    test_dataset = RFMiDDataset(
        csv_file=config["test_csv"],
        img_dir=os.path.join(
            config["data_dir"],
            "Test_Set",
            "Test"
        ),
        transform=val_transform
    )

    # Verify disease label ordering
    if test_dataset.label_cols != class_names:
        raise ValueError(
            "Test dataset label order does not match "
            "the disease names from the test CSV."
        )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=2
    )

    print("Test images:", len(test_dataset))

    # --------------------------------------------------
    # 4. MODEL CONFIGURATIONS
    # --------------------------------------------------

    models_to_evaluate = [
        ("mobilenet_v3", "bce"),
        ("mobilenet_v3", "focal"),
        ("swin_tiny", "bce"),
        ("swin_tiny", "focal")
    ]

    summary_results = []

    os.makedirs("outputs", exist_ok=True)
    os.makedirs("outputs/predictions", exist_ok=True)

    # --------------------------------------------------
    # 5. EVALUATE ALL FOUR MODELS
    # --------------------------------------------------

    for model_name, loss_type in models_to_evaluate:

        model_key = f"{model_name}_{loss_type}"

        ckpt_path = (
            f"outputs/checkpoints/{model_key}_best.pth"
        )

        print("\n" + "=" * 70)
        print(f"MODEL: {model_name} | LOSS: {loss_type}")
        print("=" * 70)

        if not os.path.exists(ckpt_path):
            print(f"[SKIPPED] Checkpoint not found: {ckpt_path}")
            continue

        # --------------------------------------------------
        # STEP A: LOAD SAVED VALIDATION THRESHOLDS
        # --------------------------------------------------

        print("\n[A] Loading saved validation thresholds...")

        optimal_thresholds = load_saved_thresholds(
            model_name,
            loss_type,
            class_names
        )

        # --------------------------------------------------
        # STEP B: LOAD TRAINED MODEL
        # --------------------------------------------------

        print("\n[B] Loading trained model...")

        model = get_model(
            model_name,
            config["num_classes"],
            pretrained=False
        ).to(device)

        checkpoint = torch.load(
            ckpt_path,
            map_location=device
        )

        model.load_state_dict(checkpoint)
        model.eval()

        print(f"[LOADED] {ckpt_path}")

        # --------------------------------------------------
        # STEP C: TEST INFERENCE
        # --------------------------------------------------

        print("\n[C] Running test inference...")

        test_probs, test_targets = extract_predictions(
            model,
            test_loader,
            device,
            desc=f"Test - {model_key}"
        )

        if test_probs.shape != test_targets.shape:
            raise ValueError(
                "Prediction and target shapes do not match."
            )

        if test_probs.shape[1] != len(class_names):
            raise ValueError(
                "Prediction columns do not match disease labels."
            )

        print("Test prediction shape:", test_probs.shape)

        # --------------------------------------------------
        # STEP D: FIXED THRESHOLD EVALUATION
        # --------------------------------------------------

        print("\n[D] Fixed threshold evaluation (0.5)...")

        fixed_predictions = (
            test_probs >= 0.5
        ).astype(int)

        fixed_metrics = compute_metrics(
            test_targets,
            test_probs,
            threshold=0.5
        )

        fixed_report_path = (
            f"outputs/per_class_{model_key}_fixed_05.csv"
        )

        save_classification_report(
            test_targets,
            fixed_predictions,
            class_names,
            fixed_report_path
        )

        # --------------------------------------------------
        # STEP E: VALIDATION-TUNED THRESHOLD EVALUATION
        # --------------------------------------------------

        print("\n[E] Validation-tuned threshold evaluation...")

        tuned_predictions = (
            test_probs >= optimal_thresholds.reshape(1, -1)
        ).astype(int)

        tuned_metrics = compute_tuned_metrics(
            test_targets,
            test_probs,
            optimal_thresholds
        )

        tuned_report_path = (
            f"outputs/per_class_{model_key}_validation_tuned.csv"
        )

        save_classification_report(
            test_targets,
            tuned_predictions,
            class_names,
            tuned_report_path
        )

        # --------------------------------------------------
        # STEP F: SAVE TEST PREDICTIONS
        # --------------------------------------------------

        prediction_path = (
            f"outputs/predictions/"
            f"{model_key}_test_predictions.npz"
        )

        np.savez_compressed(
            prediction_path,
            probabilities=test_probs,
            targets=test_targets,
            thresholds=optimal_thresholds,
            diseases=np.asarray(class_names, dtype=str)
        )

        print(f"[SAVED] Test predictions: {prediction_path}")

        # --------------------------------------------------
        # STEP G: DISPLAY RESULTS
        # --------------------------------------------------

        print("\nRESULTS")
        print("-" * 55)

        print("Fixed threshold = 0.5")
        print(
            f"Macro-AUC: {fixed_metrics['macro_auc']:.4f}"
        )
        print(
            f"mAP: {fixed_metrics['map']:.4f}"
        )
        print(
            f"Macro-F1: {fixed_metrics['macro_f1']:.4f}"
        )

        print("\nValidation-tuned thresholds")
        print(
            f"Macro-F1: {tuned_metrics['macro_f1_tuned']:.4f}"
        )

        # --------------------------------------------------
        # STEP H: ADD TO GLOBAL SUMMARY
        # --------------------------------------------------

        summary_results.append({
            "model": model_name,
            "loss": loss_type,
            "macro_auc": fixed_metrics["macro_auc"],
            "map": fixed_metrics["map"],
            "f1_fixed": fixed_metrics["macro_f1"],
            "f1_tuned": tuned_metrics["macro_f1_tuned"]
        })

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --------------------------------------------------
    # 6. SAVE GLOBAL SUMMARY
    # --------------------------------------------------

    if summary_results:

        summary_df = pd.DataFrame(summary_results)

        summary_path = "outputs/global_summary_results.csv"

        summary_df.to_csv(
            summary_path,
            index=False
        )

        print("\n" + "=" * 70)
        print("FINAL MODEL COMPARISON")
        print("=" * 70)

        print(summary_df.to_string(index=False))

        print("\n[SUCCESS] Evaluation completed.")
        print("[SAVED]", summary_path)
        print("[SAVED] Per-disease classification reports")
        print("[SAVED] Test predictions for all evaluated models")

    else:
        print("\n[ERROR] No models were evaluated.")


if __name__ == "__main__":
    evaluate_model()
