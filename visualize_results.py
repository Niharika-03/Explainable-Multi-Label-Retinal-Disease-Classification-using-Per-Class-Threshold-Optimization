
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml

from pathlib import Path
from sklearn.metrics import f1_score

# ============================================================
# RFMiD - FINAL THREE RESEARCH PAPER FIGURES
#
# FIGURE 1: Macro-AUC, mAP, Tuned Macro-F1
# FIGURE 2: Fixed vs Tuned Macro-F1
# FIGURE 3: Long-tail Disease Performance
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
VIS_DIR = OUTPUT_DIR / "visualizations"

VIS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_KEYS = [
    "mobilenet_v3_bce",
    "mobilenet_v3_focal",
    "swin_tiny_bce",
    "swin_tiny_focal"
]

MODEL_LABELS = [
    "MobileNetV3 + BCE",
    "MobileNetV3 + Focal",
    "Swin-Tiny + BCE",
    "Swin-Tiny + Focal"
]

# Long-tail definition
LONG_TAIL_MIN = 1
LONG_TAIL_MAX = 28

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.titlesize": 15
})


def save_figure(fig, name):
    """Save high-resolution PNG and publication PDF."""

    png = VIS_DIR / f"{name}.png"
    pdf = VIS_DIR / f"{name}.pdf"

    fig.savefig(png, dpi=600, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")

    plt.close(fig)

    print("[SAVED]", png)
    print("[SAVED]", pdf)


# ============================================================
# LOAD GLOBAL METRICS
# ============================================================

def load_summary():

    path = OUTPUT_DIR / "global_summary_results.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = [
        "model", "loss", "macro_auc",
        "map", "f1_fixed", "f1_tuned"
    ]

    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    df["model_key"] = (
        df["model"].astype(str).str.lower()
        + "_"
        + df["loss"].astype(str).str.lower()
    )

    df = df.set_index("model_key").reindex(MODEL_KEYS)

    if df[required].isnull().any().any():
        raise ValueError("Incomplete global model results.")

    return df.reset_index()


# ============================================================
# LOAD TRAINING COUNTS AND SAVED TEST PREDICTIONS
# ============================================================

def load_data():

    config_path = BASE_DIR / "configs" / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    train_csv = BASE_DIR / config["train_csv"]
    train_df = pd.read_csv(train_csv)

    excluded = {"ID", "Image", "Disease_Risk"}

    diseases = [
        c for c in train_df.columns
        if c not in excluded
    ]

    train_counts = (
        train_df[diseases]
        .sum(axis=0)
        .astype(int)
        .to_numpy()
    )

    predictions = {}
    reference_targets = None
    reference_diseases = None

    for key in MODEL_KEYS:

        path = (
            PREDICTION_DIR
            / f"{key}_test_predictions.npz"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        with np.load(path, allow_pickle=False) as data:

            probs = data["probabilities"].astype(float)
            targets = data["targets"].astype(int)
            thresholds = data["thresholds"].astype(float)
            npz_diseases = data["diseases"].astype(str).tolist()

        if probs.shape != targets.shape:
            raise ValueError(f"Shape mismatch: {key}")

        if reference_targets is None:
            reference_targets = targets
            reference_diseases = npz_diseases

        else:
            if not np.array_equal(targets, reference_targets):
                raise ValueError("Test targets differ between models.")

            if npz_diseases != reference_diseases:
                raise ValueError("Disease order differs between models.")

        if len(thresholds) != len(diseases):
            raise ValueError(f"Threshold count mismatch: {key}")

        predictions[key] = {
            "probabilities": probs,
            "thresholds": thresholds
        }

        print("[LOADED]", key, probs.shape)

    if diseases != reference_diseases:
        raise ValueError("Training and prediction disease order mismatch.")

    return train_counts, reference_targets, diseases, predictions


# ============================================================
# FIGURE 1
# OVERALL MODEL COMPARISON
# MACRO-AUC, MAP, TUNED MACRO-F1
# ============================================================

def plot_figure1(summary):

    metrics = [
        ("macro_auc", "Macro-AUC"),
        ("map", "Mean Average Precision (mAP)"),
        ("f1_tuned", "Macro-F1 (Tuned)")
    ]

    x = np.arange(4)

    colors = [
        "#64748B",
        "#64748B",
        "#2563EB",
        "#2563EB"
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5.5)
    )

    for ax, (column, title) in zip(axes, metrics):

        values = summary[column].to_numpy(dtype=float)

        bars = ax.bar(
            x,
            values,
            width=0.65,
            color=colors,
            edgecolor="black",
            linewidth=0.5
        )

        for bar, value in zip(bars, values):

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.025,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold"
            )

        ax.set_title(title, fontweight="bold", pad=12)

        ax.set_xticks(x)

        ax.set_xticklabels([
            "MobileNetV3\nBCE",
            "MobileNetV3\nFocal",
            "Swin-Tiny\nBCE",
            "Swin-Tiny\nFocal"
        ])

        ax.set_ylabel("Score")
        ax.set_ylim(0, max(values) * 1.22)

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.3
        )

        ax.set_axisbelow(True)

    fig.suptitle(
        "Overall Model Performance Comparison",
        fontweight="bold",
        y=1.03
    )

    fig.text(
        0.5,
        -0.025,
        "Macro-F1 uses validation-tuned thresholds and "
        "36 disease labels with positive test support.",
        ha="center",
        fontsize=8.5
    )

    fig.tight_layout()

    save_figure(
        fig,
        "01_overall_model_comparison"
    )


# ============================================================
# FIGURE 2
# FIXED VS TUNED THRESHOLD COMPARISON
# ============================================================

def plot_figure2(summary):

    fixed = summary["f1_fixed"].to_numpy(dtype=float)
    tuned = summary["f1_tuned"].to_numpy(dtype=float)

    x = np.arange(4)
    width = 0.34

    fig, ax = plt.subplots(figsize=(11, 6))

    bars1 = ax.bar(
        x - width / 2,
        fixed,
        width,
        label="Fixed Global Threshold (0.5)",
        color="#94A3B8",
        edgecolor="black"
    )

    bars2 = ax.bar(
        x + width / 2,
        tuned,
        width,
        label="Validation-Tuned Thresholds",
        color="#2563EB",
        edgecolor="black"
    )

    for bars in [bars1, bars2]:

        for bar in bars:

            value = bar.get_height()

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.005,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold"
            )

    ax.set_xticks(x)

    ax.set_xticklabels([
        "MobileNetV3\n(BCE)",
        "MobileNetV3\n(Focal)",
        "Swin-Tiny\n(BCE)",
        "Swin-Tiny\n(Focal)"
    ])

    ax.set_ylabel("Test Macro-F1 Score")

    ax.set_ylim(
        0,
        max(fixed.max(), tuned.max()) * 1.25
    )

    ax.set_title(
        "Fixed vs. Disease-Specific Tuned Thresholds",
        fontweight="bold",
        pad=15
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        frameon=False
    )

    fig.text(
        0.5,
        -0.22,
        "Thresholds were selected using validation data "
        "and applied unchanged to the test set. "
        "Macro-F1 uses 36 labels with positive test support.",
        ha="center",
        fontsize=8.5
    )

    fig.tight_layout()

    save_figure(
        fig,
        "02_fixed_vs_tuned_thresholds"
    )


# ============================================================
# FIGURE 3
# LONG-TAIL DISEASE PERFORMANCE
# ============================================================

def calculate_long_tail_results(
    train_counts,
    targets,
    diseases,
    predictions
):

    test_positive = targets.sum(axis=0)

    # 1-28 training positive samples
    long_tail_mask = (
        (train_counts >= LONG_TAIL_MIN)
        & (train_counts <= LONG_TAIL_MAX)
    )

    # Exclude labels without positive test support
    evaluable_mask = test_positive > 0

    selected_mask = long_tail_mask & evaluable_mask

    if not np.any(selected_mask):
        raise ValueError("No evaluable long-tail labels found.")

    detail_rows = []
    summary_rows = []

    for key, label in zip(MODEL_KEYS, MODEL_LABELS):

        probs = predictions[key]["probabilities"]
        thresholds = predictions[key]["thresholds"]

        improved = 0
        declined = 0
        unchanged = 0

        for j, disease in enumerate(diseases):

            if not selected_mask[j]:
                continue

            y_true = targets[:, j]

            # Default threshold
            pred_fixed = (
                probs[:, j] >= 0.5
            ).astype(int)

            # Disease-specific threshold
            pred_tuned = (
                probs[:, j] >= thresholds[j]
            ).astype(int)

            f1_fixed = f1_score(
                y_true,
                pred_fixed,
                zero_division=0
            )

            f1_tuned = f1_score(
                y_true,
                pred_tuned,
                zero_division=0
            )

            difference = f1_tuned - f1_fixed

            if difference > 1e-12:
                outcome = "Improved"
                improved += 1

            elif difference < -1e-12:
                outcome = "Declined"
                declined += 1

            else:
                outcome = "Unchanged"
                unchanged += 1

            detail_rows.append({
                "Model": label,
                "Disease": disease,
                "Training_Positive_Samples": int(train_counts[j]),
                "Test_Positive_Samples": int(test_positive[j]),
                "F1_Fixed": f1_fixed,
                "F1_Tuned": f1_tuned,
                "F1_Change": difference,
                "Outcome": outcome
            })

        summary_rows.append({
            "Model": label,
            "Improved": improved,
            "Declined": declined,
            "Unchanged": unchanged,
            "Total": improved + declined + unchanged
        })

    detail_df = pd.DataFrame(detail_rows)
    summary_df = pd.DataFrame(summary_rows)

    detail_df.to_csv(
        OUTPUT_DIR / "long_tail_disease_f1_comparison.csv",
        index=False
    )

    summary_df.to_csv(
        OUTPUT_DIR / "long_tail_disease_outcome_counts.csv",
        index=False
    )

    print("\nLONG-TAIL DISEASE RESULTS")
    print(summary_df.to_string(index=False))

    print(
        "\nLong-tail diseases:",
        ", ".join(np.array(diseases)[selected_mask])
    )

    return summary_df


def plot_figure3(summary):

    labels = summary["Model"].tolist()

    improved = summary["Improved"].to_numpy()
    declined = summary["Declined"].to_numpy()
    unchanged = summary["Unchanged"].to_numpy()

    y = np.arange(len(labels))
    height = 0.23

    fig, ax = plt.subplots(figsize=(11, 6))

    bars1 = ax.barh(
        y - height,
        improved,
        height,
        label="Improved",
        color="#3478B8",
        edgecolor="black"
    )

    bars2 = ax.barh(
        y,
        declined,
        height,
        label="Declined",
        color="#E58B28",
        edgecolor="black"
    )

    bars3 = ax.barh(
        y + height,
        unchanged,
        height,
        label="Unchanged",
        color="#8D9BAA",
        edgecolor="black"
    )

    for bars in [bars1, bars2, bars3]:

        for bar in bars:

            value = int(bar.get_width())

            ax.text(
                value + 0.12,
                bar.get_y() + bar.get_height() / 2,
                str(value),
                va="center",
                fontsize=9,
                fontweight="bold"
            )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)

    ax.invert_yaxis()

    ax.set_xlabel("Number of Long-Tail Disease Labels")

    ax.set_title(
        "Long-Tail Disease Performance After Threshold Optimization",
        fontweight="bold",
        pad=15
    )

    maximum = int(
        summary[
            ["Improved", "Declined", "Unchanged"]
        ].to_numpy().max()
    )

    ax.set_xlim(0, maximum + 2)

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    ax.legend(
        loc="lower right",
        ncol=3,
        frameon=True
    )

    fig.text(
        0.01,
        -0.015,
        "Long-tail diseases: 1-28 positive training samples. "
        "Only labels with at least one positive test sample are included. "
        "Outcomes are based on per-disease test F1 changes.",
        fontsize=8.3
    )

    fig.tight_layout()

    save_figure(
        fig,
        "03_long_tail_disease_performance"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("RFMiD - FINAL THREE PUBLICATION FIGURES")
    print("=" * 65)

    print("\n[1] Loading global model metrics...")

    summary = load_summary()

    print(
        summary[
            ["model", "loss", "macro_auc", "map",
             "f1_fixed", "f1_tuned"]
        ].to_string(index=False)
    )

    print("\n[2] Loading saved predictions...")

    train_counts, targets, diseases, predictions = load_data()

    print("\n[3] Generating Figure 1...")

    plot_figure1(summary)

    print("\n[4] Generating Figure 2...")

    plot_figure2(summary)

    print("\n[5] Calculating long-tail disease results...")

    long_tail_summary = calculate_long_tail_results(
        train_counts,
        targets,
        diseases,
        predictions
    )

    print("\n[6] Generating Figure 3...")

    plot_figure3(long_tail_summary)

    print("\n" + "=" * 65)
    print("ALL THREE FIGURES GENERATED SUCCESSFULLY")
    print("=" * 65)

    print("\nOutput folder:")
    print(VIS_DIR)

    print("\nGenerated files:")
    print("01_overall_model_comparison.png / .pdf")
    print("02_fixed_vs_tuned_thresholds.png / .pdf")
    print("03_long_tail_disease_performance.png / .pdf")


if __name__ == "__main__":
    main()
