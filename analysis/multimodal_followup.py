"""Exploratory wider search using the unchanged nested-CV fitting procedure."""

from copy import deepcopy
import numpy as np

from multimodal_modeling import MODEL_FAMILY_ORDER, nested_fold

POLICY = "exploratory_wider_search_20261022_v1"
FAMILIES = ("linear", "svm", "extra_trees", "xgboost", "catboost")


def search_candidates(core, seed=20261022):
    """100 frozen configurations: 20 per family, including all core candidates."""
    rng = np.random.default_rng(seed)
    candidates = []
    for family in FAMILIES:
        original = [deepcopy(c) for c in core if c["family"] == family]
        if len(original) != 4:
            raise ValueError("Expected four original candidates per family")
        for index in range(20):
            if index < 4:
                item = original[index]
                components = 32
            else:
                components = (8, 16, 64, 128)[(index - 4) % 4]
                item = {"family": family}
                if family == "linear":
                    item.update(C=float(10 ** rng.uniform(-4, 3)), alpha=float(10 ** rng.uniform(-3, 4)))
                elif family == "svm":
                    item.update(C=float(10 ** rng.uniform(-3, 3)),
                                gamma="scale" if index % 4 == 0 else float(10 ** rng.uniform(-5, 0)))
                elif family == "extra_trees":
                    item.update(max_depth=[3, 6, 12, None][int(rng.integers(4))],
                                min_samples_leaf=int(rng.choice([1, 2, 4, 8, 16, 32])), n_estimators=256)
                elif family == "xgboost":
                    item.update(max_depth=int(rng.choice([1, 2, 3, 4, 6])),
                                learning_rate=float(10 ** rng.uniform(-2, -.5)),
                                n_estimators=int(rng.choice([100, 200, 400, 600])))
                else:
                    item.update(depth=int(rng.choice([2, 3, 4, 5, 6, 8])),
                                l2_leaf_reg=float(10 ** rng.uniform(-1, 2)),
                                iterations=int(rng.choice([100, 200, 400, 600])))
            item.update(id=f"wide_{family}_{index + 1:02d}_pca{components}", pca_components=components)
            candidates.append(item)
    return candidates


def wider_fold(numeric, categorical, text_groups, y, groups, train, test, candidates, settings,
               seed, progress=None, context="biomarkers_plus_demographics", search_policy=POLICY):
    """Choose PCA and estimator using inner scores only, never outer metrics.

    Each PCA group calls the original procedure on identical participant splits.
    Outer predictions are computed for group winners, but only inner diagnostics
    determine which outputs are retained. Demographic-only models need no PCA.
    """
    families = tuple(f for f in MODEL_FAMILY_ORDER if any(c["family"] == f for c in candidates))
    if any(c["family"] not in families for c in candidates):
        raise ValueError("Unknown wider-search family")
    groups_by_pca = {}
    for candidate in candidates:
        components = candidate["pca_components"] if text_groups else settings["pca_components"]
        groups_by_pca.setdefault(components, []).append(candidate)
    selection, audit, winners = [], [], {}
    completed = 0
    for components, subset in sorted(groups_by_pca.items()):
        def report(candidate_id, done, _total, success):
            if progress:
                progress(candidate_id, completed + done, len(candidates), success)
        result = nested_fold(numeric, categorical, text_groups, y, groups, train, test, subset,
                             {**settings, "pca_components": components}, seed, report, context)
        completed += len(subset)
        selection.extend(result["selection"])
        audit.extend({**row, "pca_components": components} for row in result["preprocessing_audit"])
        for family in families:
            if family not in result["outputs"]:
                continue
            diagnostic = result["selection_diagnostics"][family]
            score = diagnostic["value"] * (-1 if settings["task"] == "regression" else 1)
            key = (-score, diagnostic["selected_candidate"])
            if family not in winners or key < winners[family][0]:
                winners[family] = (key, result, components)
    if not winners:
        raise ValueError("No eligible wider-search model")
    best = min(winners, key=lambda family: (winners[family][0][0], families.index(family), winners[family][0][1]))
    outputs, metrics, diagnostics = {}, {}, {}
    for family, (_key, result, components) in winners.items():
        outputs[family] = {**result["outputs"][family], "selected_pca_components": components,
                           "search_policy": search_policy}
        metrics[family] = result["metrics"][family]
        diagnostics[family] = result["selection_diagnostics"][family]
    for target in (outputs, metrics, diagnostics):
        target["selected"] = target[best]
    return {"outputs": outputs, "metrics": metrics, "selection": selection, "preprocessing_audit": audit,
            "evaluation_stage": "outer_test", "selection_diagnostics": diagnostics,
            "search_policy": search_policy, "interpretation": "Adaptive exploratory follow-up; not independent validation"}
