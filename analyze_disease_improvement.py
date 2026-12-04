
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score

# ============================================================
# 1. PATHS AND CONFIGURATIONS
# ============================================================

OUT = Path("outputs")
PRED_DIR = OUT / "predictions"
TABLE_DIR = OUT / "tables"

CONFIGS = {
    "MobileNetV3 + BCE": "mobilenet_v3_bce",
    "MobileNetV3 + Focal": "mobilenet_v3_focal",
    "Swin-Tiny + BCE": "swin_tiny_bce",
    "Swin-Tiny + Focal": "swin_tiny_focal",
}

FIXED_THRESHOLD = 0.5
TOLERANCE = 1e-9

# ============================================================
# 2. LOAD DISEASE DISTRIBUTION
# ============================================================

distribution_path = TABLE_DIR / "disease_distribution_all_45.csv"

if not distribution_path.exists():
    raise FileNotFoundError(
        f"Missing disease distribution file: {distribution_path}"
    )

distribution = pd.read_csv(distribution_path)

required_columns = [
    "Disease",
    "Training_Positive_Samples",
    "Test_Positive_Samples",
]

missing_columns = [
    col for col in required_columns if col not in distribution.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in disease distribution CSV: {missing_columns}"
    )

distribution = distribution[required_columns].copy()
distribution["Disease"] = distribution["Disease"].astype(str).str.strip()

if distribution["Disease"].duplicated().any():
    duplicates = distribution.loc[
        distribution["Disease"].duplicated(), "Disease"
    ].tolist()
    raise ValueError(f"Duplicate disease names in distribution file: {duplicates}")

# ============================================================
# 3. LOAD PREDICTIONS AND VALIDATE ALL CONFIGURATIONS
# ============================================================

all_results = []
macro_results = []

reference_targets = None
reference_diseases = None

for config_name, prefix in CONFIGS.items():

    npz_path = PRED_DIR / f"{prefix}_test_predictions.npz"

    if not npz_path.exists():
        raise FileNotFoundError(f"Missing prediction file: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as data:

        required_keys = ["probabilities", "targets", "thresholds", "diseases"]

        missing_keys = [key for key in required_keys if key not in data]

        if missing_keys:
            raise ValueError(
                f"{npz_path} is missing required arrays: {missing_keys}"
            )

        probabilities = np.asarray(data["probabilities"], dtype=float)
        targets = np.asarray(data["targets"], dtype=int)
        thresholds = np.asarray(data["thresholds"], dtype=float)
        diseases = np.asarray(data["diseases"]).astype(str)

    diseases = np.char.strip(diseases)

    # Validate array dimensions
    if probabilities.ndim != 2 or targets.ndim != 2:
        raise ValueError(f"{config_name}: predictions and targets must be 2D.")

    if probabilities.shape != targets.shape:
        raise ValueError(
            f"{config_name}: probability and target shapes do not match."
        )

    n_samples, n_diseases = targets.shape

    if len(diseases) != n_diseases:
        raise ValueError(
            f"{config_name}: disease names do not match prediction columns."
        )

    if thresholds.shape != (n_diseases,):
        raise ValueError(
            f"{config_name}: expected {n_diseases} thresholds, "
            f"but found shape {thresholds.shape}."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(f"{config_name}: probabilities contain invalid values.")

    if not np.isfinite(thresholds).all():
        raise ValueError(f"{config_name}: thresholds contain invalid values.")

    if not np.isin(targets, [0, 1]).all():
        raise ValueError(f"{config_name}: targets must contain only 0 and 1.")

    if len(set(diseases.tolist())) != len(diseases):
        raise ValueError(f"{config_name}: duplicate disease names found.")

    if reference_targets is None:
        reference_targets = targets.copy()
        reference_diseases = diseases.copy()
    else:
        if not np.array_equal(reference_targets, targets):
            raise ValueError(
                "Target arrays differ between configurations. "
                "Check that all models use the same test set and label order."
            )

        if not np.array_equal(reference_diseases, diseases):
            raise ValueError(
                "Disease label order differs between configurations."
            )

    # Predictions using fixed and validation-tuned thresholds
    fixed_predictions = probabilities >= FIXED_THRESHOLD
    tuned_predictions = probabilities >= thresholds.reshape(1, -1)

    # Per-disease F1 scores
    fixed_f1 = f1_score(
        targets,
        fixed_predictions,
        average=None,
        zero_division=0,
    )

    tuned_f1 = f1_score(
        targets,
        tuned_predictions,
        average=None,
        zero_division=0,
    )

    # Macro-F1 across all 45 labels
    macro_fixed_all = f1_score(
        targets,
        fixed_predictions,
        average="macro",
        zero_division=0,
    )

    macro_tuned_all = f1_score(
        targets,
        tuned_predictions,
        average="macro",
        zero_division=0,
    )

    # Macro-F1 considering only diseases with test-positive samples
    test_positive_counts = targets.sum(axis=0)
    evaluable_mask = test_positive_counts > 0

    if evaluable_mask.any():
        macro_fixed_evaluable = f1_score(
            targets[:, evaluable_mask],
            fixed_predictions[:, evaluable_mask],
            average="macro",
            zero_division=0,
        )

        macro_tuned_evaluable = f1_score(
            targets[:, evaluable_mask],
            tuned_predictions[:, evaluable_mask],
            average="macro",
            zero_division=0,
        )
    else:
        macro_fixed_evaluable = np.nan
        macro_tuned_evaluable = np.nan

    macro_results.append({
        "configuration": config_name,
        "macro_f1_fixed_all_45": macro_fixed_all,
        "macro_f1_tuned_all_45": macro_tuned_all,
        "macro_f1_fixed_test_positive_labels": macro_fixed_evaluable,
        "macro_f1_tuned_test_positive_labels": macro_tuned_evaluable,
        "test_positive_diseases": int(evaluable_mask.sum()),
        "total_diseases": n_diseases,
    })

    # Build disease-wise rows
    for j, disease in enumerate(diseases):

        test_positives = int(test_positive_counts[j])

        if test_positives == 0:
            improvement = np.nan
            outcome = "Not evaluable"
        else:
            improvement = float(tuned_f1[j] - fixed_f1[j])

            if improvement > TOLERANCE:
                outcome = "Improved"
            elif improvement < -TOLERANCE:
                outcome = "Declined"
            else:
                outcome = "Unchanged"

        all_results.append({
            "configuration": config_name,
            "disease": disease,
            "test_positive_samples_from_predictions": test_positives,
            "fixed_f1": float(fixed_f1[j]),
            "tuned_f1": float(tuned_f1[j]),
            "improvement": improvement,
            "outcome": outcome,
        })

# ============================================================
# 4. MERGE TRAINING FREQUENCY INFORMATION
# ============================================================

result = pd.DataFrame(all_results)

result = result.merge(
    distribution,
    left_on="disease",
    right_on="Disease",
    how="left",
    validate="many_to_one",
)

if result["Training_Positive_Samples"].isna().any():
    missing = sorted(
        result.loc[
            result["Training_Positive_Samples"].isna(), "disease"
        ].unique()
    )
    raise ValueError(
        "Some prediction labels were not found in the disease "
        f"distribution file: {missing}"
    )

if len(result) != len(CONFIGS) * 45:
    raise ValueError(
        f"Expected {len(CONFIGS) * 45} disease rows, "
        f"but found {len(result)}. Check the label files."
    )

# Verify test-positive counts against the distribution table
count_mismatch = (
    result["test_positive_samples_from_predictions"]
    != result["Test_Positive_Samples"]
)

if count_mismatch.any():
    print("\nWARNING: Test-positive counts differ from the distribution CSV.")
    print(
        result.loc[
            count_mismatch,
            [
                "configuration",
                "disease",
                "test_positive_samples_from_predictions",
                "Test_Positive_Samples",
            ],
        ].drop_duplicates().to_string(index=False)
    )
else:
    print("\nTest-positive counts match the disease distribution file.")

# Frequency groups:
# 0 = unseen during training
# 1-28 = long-tail
# 29-31 = boundary/check
# 32+ = higher-support

def assign_frequency_group(count):
    count = int(count)

    if count == 0:
        return "Unseen (0)"
    elif 1 <= count <= 28:
        return "Long-tail (1-28)"
    elif 29 <= count <= 31:
        return "Boundary (29-31)"
    else:
        return "Higher-support (32+)"

result["frequency_group"] = result[
    "Training_Positive_Samples"
].apply(assign_frequency_group)

# Keep a consistent, readable column order
result = result[
    [
        "configuration",
        "disease",
        "Training_Positive_Samples",
        "Test_Positive_Samples",
        "test_positive_samples_from_predictions",
        "frequency_group",
        "fixed_f1",
        "tuned_f1",
        "improvement",
        "outcome",
    ]
]

# ============================================================
# 5. SUMMARY: ONLY TEST-EVALUABLE DISEASES
# ============================================================

evaluable = result[
    result["test_positive_samples_from_predictions"] > 0
].copy()

summary = (
    evaluable.groupby(["configuration", "outcome"])
    .size()
    .unstack(fill_value=0)
    .reindex(
        columns=["Improved", "Declined", "Unchanged"],
        fill_value=0,
    )
)

# Long-tail summary, also restricted to test-evaluable diseases
long_tail = evaluable[
    evaluable["frequency_group"] == "Long-tail (1-28)"
].copy()

long_tail_summary = (
    long_tail.groupby(["configuration", "outcome"])
    .size()
    .unstack(fill_value=0)
    .reindex(
        columns=["Improved", "Declined", "Unchanged"],
        fill_value=0,
    )
)

# ============================================================
# 6. SAVE NEW OUTPUT FILES
# ============================================================

comparison_path = OUT / "publication_disease_threshold_comparison_corrected.csv"
macro_path = OUT / "publication_macro_f1_verification.csv"
summary_path = OUT / "publication_disease_threshold_summary.csv"

result.to_csv(comparison_path, index=False)

macro_df = pd.DataFrame(macro_results)
macro_df.to_csv(macro_path, index=False)

summary.to_csv(summary_path)

# ============================================================
# 7. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 75)
print("CORRECTED DISEASE-WISE THRESHOLD COMPARISON")
print("=" * 75)

print(f"Total configurations: {len(CONFIGS)}")
print(f"Diseases per configuration: 45")
print(f"Total disease rows: {len(result)}")
print(f"Test-evaluable disease rows: {len(evaluable)}")

print("\n=== DISEASE-WISE RESULTS ===")
print(result.to_string(index=False))

print("\n=== SUMMARY BY CONFIGURATION ===")
print(summary)

print("\n=== LONG-TAIL DISEASE SUMMARY ===")
print(long_tail_summary)

print("\n=== IMPROVED LONG-TAIL DISEASES ===")

improved_long_tail = long_tail[
    long_tail["outcome"] == "Improved"
]

if improved_long_tail.empty:
    print("No improved, test-evaluable long-tail diseases.")
else:
    print(
        improved_long_tail[
            [
                "configuration",
                "disease",
                "Training_Positive_Samples",
                "Test_Positive_Samples",
                "fixed_f1",
                "tuned_f1",
                "improvement",
            ]
        ].to_string(index=False)
    )

print("\n=== MACRO-F1 VERIFICATION FROM NPZ PREDICTIONS ===")
print(macro_df.to_string(index=False))

print("\n=== NON-EVALUABLE DISEASES ===")

non_evaluable = result[
    result["test_positive_samples_from_predictions"] == 0
]

if non_evaluable.empty:
    print("None.")
else:
    print(
        non_evaluable[
            [
                "configuration",
                "disease",
                "Training_Positive_Samples",
                "Test_Positive_Samples",
                "frequency_group",
            ]
        ].to_string(index=False)
    )

print("\n" + "=" * 75)
print("FILES SAVED SUCCESSFULLY")
print("=" * 75)
print(comparison_path)
print(macro_path)
print(summary_path)
