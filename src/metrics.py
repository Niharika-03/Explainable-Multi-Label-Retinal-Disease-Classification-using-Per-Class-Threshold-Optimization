
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    average_precision_score
)


def _get_class_masks(y_true):
    """
    Identify disease labels that can be evaluated.

    F1 and mAP:
        Require at least one positive sample.

    ROC-AUC:
        Requires both positive and negative samples.
    """
    positive_counts = np.sum(y_true == 1, axis=0)
    negative_counts = np.sum(y_true == 0, axis=0)

    f1_map_mask = positive_counts > 0
    auc_mask = (positive_counts > 0) & (negative_counts > 0)

    return f1_map_mask, auc_mask


def _calculate_ranking_metrics(y_true, y_probs):
    """
    Calculate Macro-AUC and mAP only for evaluable classes.
    """
    f1_map_mask, auc_mask = _get_class_masks(y_true)

    # Macro-AUC: classes must contain both positive and negative samples.
    if np.any(auc_mask):
        auc_values = roc_auc_score(
            y_true[:, auc_mask],
            y_probs[:, auc_mask],
            average=None
        )
        macro_auc = float(np.mean(auc_values))
    else:
        macro_auc = float("nan")

    # mAP: classes must contain at least one positive sample.
    if np.any(f1_map_mask):
        ap_values = average_precision_score(
            y_true[:, f1_map_mask],
            y_probs[:, f1_map_mask],
            average=None
        )
        map_score = float(np.mean(ap_values))
    else:
        map_score = float("nan")

    return macro_auc, map_score


def compute_metrics(y_true, y_pred_probs, threshold=0.5):
    """
    Compute multi-label metrics using a fixed decision threshold.

    Macro-F1 and mAP exclude classes with zero positive test samples.
    Macro-AUC excludes classes without both positive and negative samples.
    """

    y_true = np.asarray(y_true).astype(int)
    y_pred_probs = np.asarray(y_pred_probs)

    if y_true.shape != y_pred_probs.shape:
        raise ValueError("y_true and y_pred_probs must have the same shape.")

    y_pred = (y_pred_probs >= threshold).astype(int)

    f1_map_mask, auc_mask = _get_class_masks(y_true)

    # Macro-F1 over diseases with at least one positive test sample.
    if np.any(f1_map_mask):
        macro_f1 = f1_score(
            y_true[:, f1_map_mask],
            y_pred[:, f1_map_mask],
            average="macro",
            zero_division=0
        )
        macro_f1 = float(macro_f1)
    else:
        macro_f1 = float("nan")

    macro_auc, map_score = _calculate_ranking_metrics(
        y_true,
        y_pred_probs
    )

    return {
        "macro_f1": macro_f1,
        "macro_auc": macro_auc,
        "map": map_score,
        "f1_evaluable_classes": int(np.sum(f1_map_mask)),
        "auc_evaluable_classes": int(np.sum(auc_mask)),
        "total_classes": int(y_true.shape[1])
    }


def optimize_thresholds(val_targets, val_probs):
    """
    Find disease-specific thresholds using validation data only.

    Diseases with zero positive validation samples retain threshold 0.5.
    """

    val_targets = np.asarray(val_targets).astype(int)
    val_probs = np.asarray(val_probs)

    if val_targets.shape != val_probs.shape:
        raise ValueError(
            "Validation targets and probabilities must have the same shape."
        )

    num_classes = val_targets.shape[1]

    best_thresholds = np.full(num_classes, 0.5)
    threshold_candidates = np.arange(0.01, 1.0, 0.01)

    for c in range(num_classes):

        true_c = val_targets[:, c]
        prob_c = val_probs[:, c]

        # No positive validation samples: retain default threshold.
        if np.sum(true_c == 1) == 0:
            continue

        best_f1 = -1.0
        best_t = 0.5

        for threshold in threshold_candidates:

            predictions = (prob_c >= threshold).astype(int)

            score = f1_score(
                true_c,
                predictions,
                zero_division=0
            )

            if score > best_f1:
                best_f1 = score
                best_t = threshold

        best_thresholds[c] = best_t

    return best_thresholds


def compute_tuned_metrics(
    test_targets,
    test_probs,
    optimal_thresholds
):
    """
    Evaluate test predictions using thresholds optimized on validation data.

    Macro-F1 excludes diseases with zero positive test samples.
    """

    test_targets = np.asarray(test_targets).astype(int)
    test_probs = np.asarray(test_probs)
    optimal_thresholds = np.asarray(optimal_thresholds)

    if test_targets.shape != test_probs.shape:
        raise ValueError(
            "Test targets and probabilities must have the same shape."
        )

    if optimal_thresholds.shape[0] != test_targets.shape[1]:
        raise ValueError(
            "Number of thresholds does not match number of disease labels."
        )

    test_predictions = (
        test_probs >= optimal_thresholds.reshape(1, -1)
    ).astype(int)

    f1_map_mask, auc_mask = _get_class_masks(test_targets)

    if np.any(f1_map_mask):
        macro_f1_tuned = f1_score(
            test_targets[:, f1_map_mask],
            test_predictions[:, f1_map_mask],
            average="macro",
            zero_division=0
        )
        macro_f1_tuned = float(macro_f1_tuned)
    else:
        macro_f1_tuned = float("nan")

    return {
        "macro_f1_tuned": macro_f1_tuned,
        "f1_evaluable_classes": int(np.sum(f1_map_mask)),
        "auc_evaluable_classes": int(np.sum(auc_mask)),
        "total_classes": int(test_targets.shape[1])
    }
