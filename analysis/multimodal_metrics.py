"""Participant-level metrics for one held-out fold or repeat, not repeated clip rows.

These helpers do not fit or select anything. Thresholds must already be frozen
using training-only predictions. Latent model scores are not probabilities.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score, brier_score_loss, cohen_kappa_score, confusion_matrix, f1_score, log_loss,
    matthews_corrcoef, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score,
)


def finite_vector(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty finite one-dimensional array")
    return values


def paired_vectors(y, predicted):
    y, predicted = finite_vector(y), finite_vector(predicted)
    if len(y) != len(predicted):
        raise ValueError("Prediction/target lengths differ")
    return y, predicted


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def classification_metrics(y, scores, *, threshold, probabilities=None):
    """Higher scores predict class 1; classify with score >= threshold.

    `probabilities`, when present, must be independently calibrated/defined by
    the training procedure. Their scale need not be the decision-score scale.
    Missing-class metrics are None, never silently replaced with chance or zero.
    """
    y, scores = paired_vectors(y, scores)
    if not np.isin(y, [0, 1]).all() or not np.isfinite(threshold):
        raise ValueError("Expected binary labels and a finite frozen threshold")
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(y, predicted, labels=[0, 1]).ravel())
    sensitivity, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
    both_classes = sensitivity is not None and specificity is not None
    result = {
        "n": len(y), "prevalence": float(y.mean()), "threshold": float(threshold),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "balanced_accuracy": (sensitivity + specificity) / 2 if both_classes else None,
        "sensitivity": sensitivity, "specificity": specificity,
        "precision": ratio(tp, tp + fp), "negative_predictive_value": ratio(tn, tn + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "mcc": float(matthews_corrcoef(y, predicted)) if both_classes and len(np.unique(predicted)) == 2 else None,
        "roc_auc": float(roc_auc_score(y, scores)) if both_classes else None,
        "average_precision": float(average_precision_score(y, scores)) if both_classes else None,
        "brier": None, "log_loss": None,
        "metric_status": "ok" if both_classes else "missing_target_class",
    }
    if probabilities is not None:
        _, probabilities = paired_vectors(y, probabilities)
        if not ((probabilities >= 0) & (probabilities <= 1)).all():
            raise ValueError("Probability metrics require values in [0, 1], not raw latent scores")
        result["brier"] = float(brier_score_loss(y, probabilities))
        result["log_loss"] = float(log_loss(y, probabilities, labels=[0, 1]))
    return result


def regression_metrics(y, predicted):
    y, predicted = paired_vectors(y, predicted)
    variable_y = len(y) > 1 and np.ptp(y) > 0
    correlated = variable_y and np.ptp(predicted) > 0
    return {
        "n": len(y), "mae": float(mean_absolute_error(y, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(y, predicted))),
        "r2": float(r2_score(y, predicted)) if variable_y else None,
        "pearson_r": float(np.corrcoef(y, predicted)[0, 1]) if correlated else None,
        "spearman_r": float(spearmanr(y, predicted).statistic) if correlated else None,
        "metric_status": "ok" if variable_y else "constant_or_single_target",
    }


def multiclass_metrics(y, predicted, probabilities, *, n_classes, ordered=False):
    """Fixed class order 0..K-1; missing-class macro metrics remain undefined."""
    y, predicted = paired_vectors(y, predicted)
    labels = np.arange(n_classes)
    probabilities = np.asarray(probabilities, dtype=float)
    if n_classes < 2 or not np.isin(y, labels).all() or not np.isin(predicted, labels).all():
        raise ValueError("Invalid categorical labels")
    if probabilities.shape != (len(y), n_classes) or not np.isfinite(probabilities).all() or not (
            (probabilities >= 0) & (probabilities <= 1)).all() or not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("Expected one normalized probability per declared class")
    confusion = confusion_matrix(y, predicted, labels=labels)
    supports = confusion.sum(axis=1)
    all_classes = bool((supports > 0).all())
    recalls = [ratio(int(confusion[c, c]), int(supports[c])) for c in labels]
    truth = np.eye(n_classes)[y.astype(int)]
    aucs = [float(roc_auc_score(truth[:, c], probabilities[:, c])) for c in labels] if all_classes else []
    aps = [float(average_precision_score(truth[:, c], probabilities[:, c])) for c in labels] if all_classes else []
    result = {
        "n": len(y), "n_classes": n_classes, "chance_balanced_accuracy": 1 / n_classes,
        "balanced_accuracy": float(np.mean(recalls)) if all_classes else None,
        "macro_f1": float(f1_score(y, predicted, labels=labels, average="macro", zero_division=0)) if all_classes else None,
        "mcc": float(matthews_corrcoef(y, predicted)) if all_classes and len(np.unique(predicted)) > 1 else None,
        "roc_auc": float(np.mean(aucs)) if aucs else None,
        "average_precision": float(np.mean(aps)) if aps else None,
        "brier": float(np.square(truth - probabilities).sum(axis=1).mean()),
        "log_loss": float(log_loss(y, probabilities, labels=labels)),
        "metric_status": "ok" if all_classes else "missing_target_class",
    }
    for c in labels:
        result.update({f"class_{c}_support": int(supports[c]), f"class_{c}_recall": recalls[c],
                       f"class_{c}_precision": ratio(int(confusion[c, c]), int(confusion[:, c].sum()))})
        for p in labels:
            result[f"confusion_{c}_{p}"] = int(confusion[c, p])
    if ordered:
        # Rank distance is measured in bands, not questionnaire score units.
        result["band_mae"] = float(mean_absolute_error(y, predicted))
        result["quadratic_weighted_kappa"] = float(cohen_kappa_score(y, predicted, labels=labels, weights="quadratic")) if all_classes else None
    return result
