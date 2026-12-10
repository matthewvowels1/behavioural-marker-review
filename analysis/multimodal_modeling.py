"""Training-only preprocessing, grouped nested selection and calibrated predictions."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, roc_curve
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR

from multimodal_metrics import classification_metrics, multiclass_metrics, regression_metrics
from multimodal_outcomes import is_classification

DEMOGRAPHIC_SEARCH_POLICY = "same_configured_families_v1"
MODEL_FAMILY_ORDER = ("linear", "svm", "extra_trees", "xgboost", "catboost", "tabnet", "tabpfn")


def seed_for(*parts):
    return int(hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:8], 16) % (2**31 - 1)


def checked_splits(y, groups, n_splits, seed, classification, minimum_class_groups=1):
    y, groups = np.asarray(y), np.asarray(groups)
    if len(y) != len(groups) or len(set(groups)) < n_splits:
        raise ValueError("Insufficient groups for the declared folds")
    unique = len(set(groups)) == len(groups)
    if classification:
        labels = np.unique(y)
        if len(labels) < 2 or not np.isfinite(labels).all():
            raise ValueError("Classification requires at least two finite target classes")
        splitter = (StratifiedKFold(n_splits, shuffle=True, random_state=seed) if unique else
                    StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed))
        splits = splitter.split(np.zeros(len(y)), y, groups)
    elif unique:
        splits = KFold(n_splits, shuffle=True, random_state=seed).split(y)
    else:
        order = np.random.default_rng(seed).permutation(sorted(set(groups)))
        mapping = {group: index for index, group in enumerate(order)}
        shuffled_groups = np.array([mapping[group] for group in groups])
        splits = GroupKFold(n_splits).split(np.zeros(len(y)), y, shuffled_groups)
    result, seen = [], []
    for train, test in splits:
        if set(groups[train]) & set(groups[test]):
            raise AssertionError("Participant group crossed a split")
        if classification:
            for portion in (train, test):
                if any(len(set(groups[portion][y[portion] == label])) < minimum_class_groups for label in labels):
                    raise ValueError("A fold fails the declared minimum class-group count")
        elif len(np.unique(y[train])) < 2:
            raise ValueError("Regression training target is constant")
        result.append((train, test))
        seen.extend(test.tolist())
    if sorted(seen) != list(range(len(y))):
        raise AssertionError("Held-out folds do not partition the participants")
    return result


def select_threshold(y, probabilities):
    """Fit a threshold on TRAINING-only crossfit scores; never evaluation labels."""
    y, probabilities = np.asarray(y), np.asarray(probabilities)
    if set(y) != {0, 1} or not np.isfinite(probabilities).all():
        raise ValueError("Threshold fitting needs both classes and finite scores")
    fpr, tpr, thresholds = roc_curve(y, probabilities, drop_intermediate=False)
    thresholds = np.minimum(thresholds, np.nextafter(float(probabilities.max()), np.inf))
    candidates = list(zip((tpr + 1 - fpr) / 2, thresholds, 1 - fpr))
    fixed = probabilities >= 0.5
    sensitivity = float(fixed[y == 1].mean())
    specificity = float((~fixed[y == 0]).mean())
    candidates.append(((sensitivity + specificity) / 2, 0.5, specificity))
    best = max(value[0] for value in candidates)
    ties = [value for value in candidates if np.isclose(value[0], best, rtol=0, atol=1e-12)]
    return float(min(ties, key=lambda value: (abs(value[1] - 0.5), -value[2], -value[1]))[1])


class TrainingViews:
    """Cache only transformations fitted on EXACTLY the requested training rows."""

    def __init__(self, numeric, categorical, text_groups=(), components=32, seed=0):
        self.numeric = np.asarray(numeric, dtype=float)
        self.categorical = np.asarray(categorical)
        self.text_groups, self.components, self.seed = text_groups, components, seed
        self.cache = OrderedDict()
        self.audit = []

    def get(self, train, test):
        train, test = np.asarray(train), np.asarray(test)
        if set(train) & set(test):
            raise AssertionError("Training preprocessing received evaluation rows")
        key = (tuple(train), tuple(test))
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        text_columns = {col for group in self.text_groups for col in group}
        ordinary = [col for col in range(self.numeric.shape[1]) if col not in text_columns]
        train_parts, test_parts = [], []
        if ordinary:
            # Completely missing training columns are dropped without consulting test data.
            usable = [col for col in ordinary if np.isfinite(self.numeric[train, col]).any()]
            if usable:
                pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
                train_parts.append(pipeline.fit_transform(self.numeric[np.ix_(train, usable)]))
                test_parts.append(pipeline.transform(self.numeric[np.ix_(test, usable)]))
        for group in self.text_groups:
            usable = [col for col in group if np.isfinite(self.numeric[train, col]).any()]
            if not usable:
                continue
            imputer = SimpleImputer(strategy="median")
            a = imputer.fit_transform(self.numeric[np.ix_(train, usable)])
            b = imputer.transform(self.numeric[np.ix_(test, usable)])
            count = min(self.components, len(train) - 1, a.shape[1])
            pca = PCA(n_components=count, svd_solver="randomized", random_state=self.seed)
            a, b = pca.fit_transform(a), pca.transform(b)
            tolerance = max(len(train), len(usable)) * np.finfo(float).eps * pca.singular_values_[0]
            variable = pca.singular_values_ > tolerance
            if not variable.any():
                continue
            a, b = a[:, variable], b[:, variable]
            scaler = StandardScaler()
            train_parts.append(scaler.fit_transform(a))
            test_parts.append(scaler.transform(b))
        if self.categorical.shape[1]:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            train_parts.append(encoder.fit_transform(self.categorical[train]))
            test_parts.append(encoder.transform(self.categorical[test]))
        if not train_parts:
            raise ValueError("No usable training predictors")
        result = np.column_stack(train_parts), np.column_stack(test_parts)
        if not all(np.isfinite(part).all() for part in result):
            raise ValueError("Preprocessing produced nonfinite values")
        self.audit.append({"train_rows": train.tolist(), "evaluation_rows": test.tolist(),
                           "output_dimensions": result[0].shape[1]})
        self.cache[key] = result
        while len(self.cache) > 80:
            self.cache.popitem(last=False)
        return result


def estimator(candidate, classification, seed, n_classes=2):
    if candidate["family"] in ("tabnet", "tabpfn"):
        from multimodal_neural_models import neural_estimator
        return neural_estimator(candidate, classification, seed)
    family = candidate["family"]
    if family == "linear":
        return (LogisticRegression(C=candidate["C"], class_weight="balanced", max_iter=3000,
                                   solver="lbfgs", random_state=seed) if classification else Ridge(alpha=candidate["alpha"]))
    if family == "svm":
        return (SVC(C=candidate["C"], gamma=candidate["gamma"], class_weight="balanced", probability=False) if classification else
                SVR(C=candidate["C"], gamma=candidate["gamma"]))
    if family == "extra_trees":
        cls = ExtraTreesClassifier if classification else ExtraTreesRegressor
        options = {key: candidate[key] for key in ("max_depth", "min_samples_leaf", "n_estimators")}
        if classification:
            options["class_weight"] = "balanced"
        return cls(**options, n_jobs=1, random_state=seed)
    if family == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor
        cls = XGBClassifier if classification else XGBRegressor
        return cls(**{key: candidate[key] for key in ("max_depth", "learning_rate", "n_estimators")},
                   objective=("multi:softprob" if n_classes > 2 else "binary:logistic") if classification else "reg:squarederror", tree_method="hist",
                   subsample=0.8, colsample_bytree=0.8, n_jobs=1, random_state=seed, verbosity=0)
    if family == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor
        cls = CatBoostClassifier if classification else CatBoostRegressor
        return cls(**{key: candidate[key] for key in ("depth", "l2_leaf_reg", "iterations")},
                   learning_rate=0.05, thread_count=1, random_seed=seed, verbose=False, allow_writing_files=False)
    raise ValueError(f"Unknown model family: {family}")


def fit_scores(views, y, train, test, candidate, classification, seed, warning_log, multiclass=False):
    a, b = views.get(train, test)
    classes = np.unique(y[train]) if classification else []
    model = estimator(candidate, classification, seed, len(classes))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(a, y[train])
    warning_log.extend(sorted({type(item.message).__name__ + ": " + str(item.message)[:400] for item in caught}))
    if classification:
        if not np.array_equal(model.classes_, np.arange(len(classes))):
            raise ValueError("Class order must be consecutive codes starting at zero")
        if hasattr(model, "decision_function"):
            scores = np.asarray(model.decision_function(b), dtype=float)
            return np.column_stack([-scores, scores]) if multiclass and scores.ndim == 1 else scores
        if multiclass:
            return np.log(np.clip(model.predict_proba(b), 1e-6, 1))
        probability = np.clip(model.predict_proba(b)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(probability / (1 - probability))
    return np.asarray(model.predict(b), dtype=float)


def fit_procedure(views, y, groups, train, test, candidate, classification, seed, crossfit_folds, multiclass=False):
    warnings_seen = []
    if not classification:
        predicted = fit_scores(views, y, train, test, candidate, False, seed, warnings_seen)
        return {"prediction": predicted, "warnings": warnings_seen}
    n_classes = len(np.unique(y[train]))
    inner_scores = np.empty((len(train), n_classes)) if multiclass else np.empty(len(train))
    calibration_splits = checked_splits(y[train], groups[train], crossfit_folds, seed, True)
    for fold, (a, b) in enumerate(calibration_splits):
        inner_scores[b] = fit_scores(views, y, train[a], train[b], candidate, True, seed_for(seed, fold), warnings_seen, multiclass)
    calibrator = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=seed))
    calibration_inputs = inner_scores if multiclass else inner_scores.reshape(-1, 1)
    calibrator.fit(calibration_inputs, y[train])
    threshold = None if multiclass else select_threshold(y[train], calibrator.predict_proba(calibration_inputs)[:, 1])
    raw_scores = fit_scores(views, y, train, test, candidate, True, seed, warnings_seen, multiclass)
    probabilities = calibrator.predict_proba(raw_scores if multiclass else raw_scores.reshape(-1, 1))
    if not multiclass:
        probabilities = probabilities[:, 1]
    prediction = probabilities.argmax(axis=1) if multiclass else (probabilities >= threshold).astype(int)
    return {"prediction": prediction, "raw_score": raw_scores,
            "probability": probabilities, "threshold": threshold, "warnings": warnings_seen,
            "class_codes": list(range(n_classes)),
            "decision_policy": "calibrated_argmax_first_code_breaks_ties" if multiclass else "training_only_balanced_accuracy_threshold",
            "calibration_seed": seed,
            "calibration_fold_sha256": hashlib.sha256(json.dumps([[train[a].tolist(), train[b].tolist()] for a, b in calibration_splits]).encode()).hexdigest()}


def nested_fold(numeric, categorical, text_groups, y, groups, train, test, candidates, settings,
                seed, progress=None, context="biomarkers_only"):
    y, groups, train, test = map(np.asarray, (y, groups, train, test))
    if set(groups[train]) & set(groups[test]):
        raise AssertionError("Outer participant leakage")
    classification = is_classification(settings["task"])
    multiclass = settings["task"] == "multiclass"
    if classification and not np.array_equal(np.unique(y[train]), np.arange(settings.get("n_classes", 2))):
        raise ValueError("Outer training set does not contain every declared class")
    if context == "dummy":
        if multiclass:
            prior = np.bincount(y[train].astype(int), minlength=settings["n_classes"]) / len(train)
            probability = np.tile(prior, (len(test), 1))
            outputs = {"dummy": {"probability": probability, "prediction": probability.argmax(axis=1),
                                  "class_codes": list(range(settings["n_classes"])), "threshold": None}}
        elif classification:
            probability = np.full(len(test), float(y[train].mean()))
            outputs = {"dummy": {"probability": probability, "raw_score": probability,
                                  "threshold": 0.5, "prediction": (probability >= 0.5).astype(int)}}
        else:
            outputs = {"dummy_median": {"prediction": np.full(len(test), float(np.median(y[train])))},
                       "dummy_mean": {"prediction": np.full(len(test), float(np.mean(y[train])))}}
        selection, audit = [], []
    else:
        views = TrainingViews(numeric, categorical, text_groups, settings["pca_components"], seed)
        inner = checked_splits(y[train], groups[train], settings["inner_folds"], seed_for(seed, "inner"),
                               classification, settings["minimum_inner_class_groups"] if classification else 1)
        selection = []
        for candidate in candidates:
            scores, failures, warnings_seen = [], [], []
            for fold, (a, b) in enumerate(inner):
                try:
                    result = fit_procedure(views, y, groups, train[a], train[b], candidate, classification,
                                           seed_for(seed, "inner_procedure", fold), settings["crossfit_folds"], multiclass)
                    value = (balanced_accuracy_score(y[train[b]], result["prediction"]) if classification else
                             -mean_absolute_error(y[train[b]], result["prediction"]))
                    scores.append(float(value))
                    warnings_seen.extend(result.get("warnings", []))
                except (ValueError, RuntimeError, FloatingPointError) as exc:
                    failures.append(type(exc).__name__ + ": " + str(exc)[:500])
                    break
            selection.append({"candidate": candidate, "inner_scores": scores, "failures": failures,
                              "warnings": sorted(set(warnings_seen)), "score": float(np.mean(scores)) if not failures else None})
            if progress:
                progress(candidate["id"], len(selection), len(candidates), not failures)
        eligible = [item for item in selection if item["score"] is not None]
        if not eligible:
            raise ValueError("All candidates failed inner validation")
        # The family order is fixed before evaluation and breaks exact score ties.
        family_order = MODEL_FAMILY_ORDER
        rank = lambda item: (-item["score"], family_order.index(item["candidate"]["family"]), item["candidate"]["id"])
        best = min(eligible, key=rank)
        winners = {family: min([item for item in eligible if item["candidate"]["family"] == family], key=rank)
                   for family in family_order if any(item["candidate"]["family"] == family for item in eligible)}
        outputs = {}
        for family, item in winners.items():
            result = fit_procedure(views, y, groups, train, test, item["candidate"], classification,
                                   seed_for(seed, "outer_refit"), settings["crossfit_folds"], multiclass)
            result["selected_candidate"] = item["candidate"]["id"]
            outputs[family] = result
        outputs["selected"] = outputs[best["candidate"]["family"]]
        audit = views.audit
    metrics = {}
    for family, output in outputs.items():
        if multiclass:
            metrics[family] = multiclass_metrics(y[test], output["prediction"], output["probability"],
                                                n_classes=settings["n_classes"], ordered=settings.get("ordered", False))
        elif classification:
            metrics[family] = classification_metrics(y[test], output["probability"], threshold=output["threshold"], probabilities=output["probability"])
            fixed = classification_metrics(y[test], output["probability"], threshold=0.5)
            metrics[family].update({key + "_at_0_5": fixed[key] for key in ("balanced_accuracy", "sensitivity", "specificity")})
        else:
            metrics[family] = regression_metrics(y[test], output["prediction"])
    diagnostics = {}
    by_candidate = {item["candidate"]["id"]: item for item in selection}
    for family, output in outputs.items():
        selected = by_candidate.get(output.get("selected_candidate"))
        diagnostics[family] = {
            "evaluation_stage": "inner_validation_within_outer_training",
            "metric": "balanced_accuracy" if classification else "mae",
            "value": selected["score"] * (1 if classification else -1) if selected else None,
            "selected_candidate": output.get("selected_candidate"),
            "interpretation": "Selected-candidate tuning diagnostic; selection-optimistic, not held-out test performance. No in-sample training metric reported.",
        }
    return {"outputs": outputs, "metrics": metrics, "selection": selection, "preprocessing_audit": audit,
            "evaluation_stage": "outer_test", "selection_diagnostics": diagnostics}
