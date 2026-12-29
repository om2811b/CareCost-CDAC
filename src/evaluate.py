"""Shared metrics for the CareCost notebooks. Claim errors use INR thousands."""
import numpy as np
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, root_mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, average_precision_score, balanced_accuracy_score,
)


def evaluate_regression(
    model_name,
    y_true,
    y_pred
):
    """
    Evaluate regression predictions.
    Returns MAE, MSE, RMSE and R2.
    """
    return {
        "Model": model_name,
        "MAE": mean_absolute_error(
            y_true, y_pred
        ),
        "MSE": mean_squared_error(
            y_true, y_pred
        ),
        "RMSE": root_mean_squared_error(
            y_true, y_pred
        ),
        "R2": r2_score(
            y_true, y_pred
        )
    }


def evaluate_classification(
    model_name,
    y_true,
    y_prob,
    threshold=0.5
):
    y_prob = np.asarray(y_prob)
    y_pred = (
        y_prob >= threshold
    ).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()
    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0
    )
    return {
        "Model": model_name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(
            y_true, y_pred
        ),
        "Precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        "Recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        "F1": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),
        "Specificity": specificity,
        "Balanced Accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "ROC-AUC": roc_auc_score(
            y_true, y_prob
        ),
        "Average Precision": average_precision_score(
            y_true, y_prob
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


def calculate_leaderboard_score(r2, roc_auc):
    # Convert inputs into numeric values
    r2 = float(r2)
    roc_auc = float(roc_auc)
    # Validate finite values
    if not np.isfinite(r2):
        raise ValueError("R2 must be finite")
    if not np.isfinite(roc_auc):
        raise ValueError("ROC-AUC must be finite")
    # Validate metric ranges
    if r2 > 1:
        raise ValueError("R2 cannot exceed 1")
    if not 0 <= roc_auc <= 1:
        raise ValueError(
            "ROC-AUC must be between 0 and 1"
        )
    # Calculate Gini coefficient
    gini = 2 * roc_auc - 1
    # Clip negative contributions
    adjusted_r2 = max(0, r2)
    adjusted_gini = max(0, gini)
    # Calculate individual contributions
    regression_points = 50 * adjusted_r2
    classification_points = 50 * adjusted_gini
    # Calculate final score
    total_score = (
        regression_points
        + classification_points
    )
    return {
        "R2": r2,
        "ROC-AUC": roc_auc,
        "Gini": gini,
        "Adjusted R2": adjusted_r2,
        "Adjusted Gini": adjusted_gini,
        "Regression Points": regression_points,
        "Classification Points": classification_points,
        "Leaderboard Score": total_score
    }
