"""Training-only cross-fitting for a bounded, exploratory binary ensemble study."""

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from multimodal_modeling import checked_splits, nested_fold, seed_for, select_threshold
from multimodal_metrics import classification_metrics

POLICY = "exploratory_ensembles_20261103_v1"
FAMILIES = ("linear", "svm", "extra_trees", "xgboost", "catboost")
ENSEMBLES = ("soft_vote", "weighted_vote", "stacking", "majority_vote")
LABELS = {"soft_vote": "Equal probability average", "weighted_vote": "Learned convex weights",
          "stacking": "Regularised logistic stacking", "majority_vote": "Majority vote",
          "selected": "Inner-CV selected single model", "linear": "Logistic regression",
          "svm": "RBF SVM", "extra_trees": "ExtraTrees", "xgboost": "XGBoost", "catboost": "CatBoost"}


def probability_matrix(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] < 2 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected finite probabilities from at least two models")
    return p


def convex_weights(p, y):
    """Log-loss weights on training OOF predictions, shrunk towards equal weights."""
    p = probability_matrix(p)
    y = np.asarray(y)
    if set(y) != {0, 1} or len(y) != len(p):
        raise ValueError("Binary training labels required")
    uniform = np.full(p.shape[1], 1 / p.shape[1])

    def objective(w):
        q = np.clip(p @ w, 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(q) + (1 - y) * np.log1p(-q)) + .01 * np.sum((w - uniform) ** 2)

    result = minimize(objective, uniform, method="SLSQP", bounds=[(0, 1)] * len(uniform),
                      constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                      options={"maxiter": 1000, "ftol": 1e-10})
    if not result.success or not np.isfinite(result.x).all() or abs(result.x.sum() - 1) > 1e-6:
        raise RuntimeError("Convex weight optimisation failed: " + result.message)
    w = np.clip(result.x, 0, 1)
    return w / w.sum()


def combine(training_probability, training_y, test_probability, test_votes, seed):
    """Only training labels enter meta-fitting and threshold selection."""
    p, q = probability_matrix(training_probability), probability_matrix(test_probability)
    if p.shape[1] != q.shape[1] or len(training_y) != len(p):
        raise ValueError("Ensemble matrix dimensions disagree")
    weights = convex_weights(p, training_y)
    stacker = LogisticRegression(C=1.0, max_iter=3000, random_state=seed).fit(p, training_y)
    train_scores = {"soft_vote": p.mean(axis=1), "weighted_vote": p @ weights,
                    "stacking": stacker.predict_proba(p)[:, 1]}
    test_scores = {"soft_vote": q.mean(axis=1), "weighted_vote": q @ weights,
                   "stacking": stacker.predict_proba(q)[:, 1]}
    outputs = {}
    for name in train_scores:
        threshold = select_threshold(training_y, train_scores[name])
        outputs[name] = {"probability": test_scores[name], "threshold": threshold,
                         "prediction": (test_scores[name] >= threshold).astype(int)}
    votes = np.asarray(test_votes)
    if votes.shape != q.shape or not np.isin(votes, [0, 1]).all() or votes.shape[1] % 2 != 1:
        raise ValueError("Majority voting needs an odd number of binary model votes")
    fraction = votes.mean(axis=1)
    outputs["majority_vote"] = {"probability": fraction, "threshold": .5,
        "prediction": (fraction > .5).astype(int), "score_type": "vote_fraction_not_calibrated_probability"}
    return outputs, {"weights": weights, "stacking_coefficients": stacker.coef_[0],
                     "stacking_intercept": stacker.intercept_[0],
                     "threshold_source": "training OOF base predictions after meta-fit; not held-out validation",
                     "weight_objective": "log_loss + 0.01 * squared_distance_from_equal_weights",
                     "stacking_C": 1.0}


def ensemble_fold(numeric, categorical, text_groups, y, groups, train, test, candidates,
                  settings, seed, progress=None, checkpoint=None):
    """Reselect base models inside each meta-training fold before stacking.

    Outer-test labels are masked for ALL fitting calls. Each meta-held-out person
    is excluded from base preprocessing, tuning and calibration. Full outer-train
    base refits use the original procedure/seed for comparable single-model controls.
    No outer-test scores select ensemble types or weights.
    """
    y, groups, train, test = map(np.asarray, (y, groups, train, test))
    if settings["task"] != "classification" or set(y[train]) != {0, 1}:
        raise ValueError("This extension is restricted to binary classification")
    if set(groups[train]) & set(groups[test]) or len(set(groups)) != len(groups):
        raise ValueError("Participant overlap or duplicate participant rows")
    if set(c["family"] for c in candidates) != set(FAMILIES):
        raise ValueError("Expected the five frozen core model families")
    fit_y = y.astype(float).copy()
    fit_y[test] = np.nan
    splits = checked_splits(y[train], groups[train], settings["stack_folds"],
                            seed_for(seed, "ensemble_crossfit"), True)
    oof = np.full((len(train), len(FAMILIES)), np.nan)
    audit, selections, partitions = [], [], []

    def call(name, a, b, local_seed, labels):
        def execute():
            def update(candidate, done, total, success):
                if progress:
                    progress(name, candidate, done, total, success)
            return nested_fold(numeric, categorical, text_groups, labels, groups, a, b,
                               candidates, settings, local_seed, update)
        result = checkpoint(name, execute) if checkpoint else execute()
        if not all(f in result["outputs"] for f in FAMILIES):
            raise RuntimeError("A base family failed; do not silently change ensemble membership")
        for row in result["preprocessing_audit"]:
            if not set(row["train_rows"]).issubset(set(a)):
                raise AssertionError("Base fitting used held-out participants")
        audit.extend({**row, "stage": name} for row in result["preprocessing_audit"])
        selections.append({"stage": name, "selection": result["selection"]})
        return result

    for index, (a, b) in enumerate(splits):
        # nested_fold returns validation metrics, but these are never used for weights/selection.
        result = call(f"meta_crossfit_{index}", train[a], train[b],
                      seed_for(seed, "ensemble_crossfit_fit", index), fit_y)
        for column, family in enumerate(FAMILIES):
            oof[b, column] = result["outputs"][family]["probability"]
        partitions.append({"train": train[a], "test": train[b]})
    probability_matrix(oof)
    # Dummy evaluation labels only satisfy the existing metric interface; discarded.
    masked = fit_y.copy()
    masked[test] = np.arange(len(test)) % 2
    base = call("outer_refit", train, test, seed, masked)
    probabilities = np.column_stack([base["outputs"][f]["probability"] for f in FAMILIES])
    votes = np.column_stack([base["outputs"][f]["prediction"] for f in FAMILIES])
    outputs, meta = combine(oof, y[train], probabilities, votes, seed)
    outputs.update(base["outputs"])
    metrics = {}
    for name, output in outputs.items():
        metrics[name] = classification_metrics(y[test], output["probability"],
            threshold=output["threshold"], probabilities=output["probability"])
        if name == "majority_vote":
            metrics[name]["brier"] = metrics[name]["log_loss"] = None
    return {"outputs": outputs, "metrics": metrics, "meta_fit": meta,
            "training_oof_probabilities": oof, "training_rows": train,
            "family_order": FAMILIES, "meta_partitions": partitions,
            "selection": selections, "preprocessing_audit": audit,
            "evaluation_stage": "outer_test", "policy": POLICY}
