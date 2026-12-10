"""Explicit, versionable outcome definitions; never learn cutpoints from test data."""

from bisect import bisect_right
from copy import deepcopy
import hashlib
import json
import math
import re


def is_classification(task):
    return task in ("classification", "multiclass")


def class_codes(spec):
    if spec["task"] == "classification":
        return [0, 1]
    return list(range(len(spec["labels"]))) if spec["task"] == "multiclass" else []


def definition_hash(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()


def finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Outcome limits must be finite numbers")
    return value


def validate_outcome(spec):
    if not re.fullmatch(r"[a-z][a-z0-9_]*", spec["id"]):
        raise ValueError("Outcome IDs must use lowercase letters, digits and underscores")
    task, operation = spec["task"], spec["operation"]
    allowed = {"classification": {"copy", "threshold", "sum_threshold"},
               "regression": {"copy", "sum"}, "multiclass": {"bands", "sum_bands", "categories"}}
    if task not in allowed or operation not in allowed[task]:
        raise ValueError("Outcome task and operation are incompatible")
    columns = spec["columns"]
    if not columns or len(columns) != len(set(columns)) or (not operation.startswith("sum") and len(columns) != 1):
        raise ValueError("Malformed outcome source columns")
    if "cutoff" in spec and operation not in ("threshold", "sum_threshold"):
        raise ValueError("A cutoff cannot modify a copied flag; use an observed score source")
    if operation in ("threshold", "sum_threshold"):
        finite_number(spec["cutoff"])
    if "cutpoints" in spec and operation not in ("bands", "sum_bands"):
        raise ValueError("Cutpoints require a bands operation")
    if operation.startswith("sum"):
        if finite_number(spec["item_min"]) > finite_number(spec["item_max"]):
            raise ValueError("Invalid item range")
    if "score_range" in spec:
        bounds = spec["score_range"]
        if len(bounds) != 2 or finite_number(bounds[0]) >= finite_number(bounds[1]):
            raise ValueError("Invalid score range")
    if task == "multiclass":
        labels = spec["labels"]
        if len(labels) < 2 or any(not isinstance(s, str) or not s.strip() for s in labels) or len(set(labels)) != len(labels):
            raise ValueError("Class labels must be distinct nonempty strings")
        if not isinstance(spec.get("ordered", False), bool):
            raise ValueError("ordered must be a boolean")
        if operation in ("bands", "sum_bands"):
            cuts = spec["cutpoints"]
            if len(cuts) != len(labels) - 1 or any(finite_number(a) >= finite_number(b) for a, b in zip(cuts, cuts[1:])):
                raise ValueError("Cutpoints must be strictly increasing, with one more label than cutpoints")
            for value in cuts:
                finite_number(value)
            if "score_range" in spec and not all(spec["score_range"][0] < c <= spec["score_range"][1] for c in cuts):
                raise ValueError("Band cutpoints must lie within the declared score range")
        else:
            mapping = spec["category_map"]
            if not mapping or set(mapping.values()) != set(class_codes(spec)) or any(isinstance(v, bool) or not isinstance(v, int) for v in mapping.values()):
                raise ValueError("Category map must cover every consecutive integer class code")
            if "" in mapping:
                raise ValueError("Missing responses cannot be mapped to a class")


def derive_outcome(row, spec):
    # Validation also occurs before processing the dataset, including all-missing targets.
    validate_outcome(spec)
    if not all(row[column] == expected for column, expected in spec.get("gates", {}).items()):
        return None
    raw = [row[column] for column in spec["columns"]]
    if any(value is None or value == "" for value in raw):
        return None
    operation = spec["operation"]
    if operation == "categories":
        if raw[0] not in spec["category_map"]:
            raise ValueError("Unrecognized category in declared outcome")
        return spec["category_map"][raw[0]]
    values = [float(value) for value in raw]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Nonfinite outcome value")
    if operation.startswith("sum"):
        if any(value != int(value) or not spec["item_min"] <= value <= spec["item_max"] for value in values):
            raise ValueError("Invalid item coding in a declared complete-item outcome")
        value = sum(values)
    else:
        value = values[0]
    if "score_range" in spec and not spec["score_range"][0] <= value <= spec["score_range"][1]:
        raise ValueError("Outcome score outside declared range")
    if operation in ("threshold", "sum_threshold"):
        return int(value >= spec["cutoff"])
    if operation in ("bands", "sum_bands"):
        return bisect_right(spec["cutpoints"], value)
    if spec["task"] == "classification":
        if value not in (0, 1):
            raise ValueError("Copied classification target is not binary")
        return int(value)
    return value


def apply_profile(config, profile):
    """Add/replace observed-score outcomes without mutating the source design.

    Branch-policy flags are intentionally not score sources. A new threshold
    does not justify relabelling unobserved scores as negative or zero.
    """
    unknown = set(profile) - {"name", "description", "replace_outcomes", "outcomes"}
    if unknown or not isinstance(profile.get("replace_outcomes", False), bool):
        raise ValueError("Unknown profile fields or invalid replace_outcomes")
    result = deepcopy(config)
    sources = {spec["id"]: spec for spec in config["outcomes"]}
    outcomes = [] if profile.get("replace_outcomes", False) else list(result["outcomes"])
    for item in profile["outcomes"]:
        unknown = set(item) - {"id", "source_outcome", "mode", "cutoff", "cutpoints", "labels", "interpretation", "reference"}
        if unknown:
            raise ValueError("Unknown outcome-profile fields: " + ", ".join(sorted(unknown)))
        source = sources.get(item["source_outcome"])
        if source is None or source["task"] != "regression" or source["operation"] not in ("copy", "sum"):
            raise ValueError("Profile source_outcome must be an observed continuous score, not a branch-policy flag")
        mode = item["mode"]
        if mode not in ("continuous", "binary", "categorical", "ordinal"):
            raise ValueError("Unknown outcome mode")
        expected = {"continuous": set(), "binary": {"cutoff"},
                    "categorical": {"cutpoints", "labels"}, "ordinal": {"cutpoints", "labels"}}[mode]
        if {key for key in ("cutoff", "cutpoints", "labels") if key in item} != expected:
            raise ValueError("Mode has missing or unused cutoff/band fields")
        if not item.get("interpretation", "").strip():
            raise ValueError("Custom outcomes need an interpretation, including threshold/band justification")
        spec = {key: deepcopy(value) for key, value in source.items()
                if key in ("columns", "gates", "score_range", "item_min", "item_max")}
        summed = source["operation"] == "sum"
        operation = {"continuous": "sum" if summed else "copy", "binary": "sum_threshold" if summed else "threshold",
                     "ordinal": "sum_bands" if summed else "bands", "categorical": "sum_bands" if summed else "bands"}[mode]
        spec.update({"id": item["id"], "task": "regression" if mode == "continuous" else "classification" if mode == "binary" else "multiclass",
                     "operation": operation, "tier": "exploratory_profile", "mode": mode,
                     "source_outcome": source["id"], "source_interpretation": source["interpretation"],
                     "source_reference": source["reference"], "reference": item.get("reference", "user_defined_exploratory"),
                     "interpretation": item["interpretation"], "missingness_policy": "observed_complete_only_no_branch_imputation"})
        spec.update({key: item[key] for key in expected})
        if mode in ("ordinal", "categorical"):
            spec["ordered"] = mode == "ordinal"
            spec["interval_convention"] = "lower_inclusive_upper_exclusive; equality enters the higher band"
        validate_outcome(spec)
        outcomes.append(spec)
    if not outcomes or len({s["id"] for s in outcomes}) != len(outcomes):
        raise ValueError("Profile outcomes must have unique IDs; use a new ID for each definition")
    result["outcomes"] = outcomes
    result["outcome_profile"] = deepcopy(profile)
    return result
