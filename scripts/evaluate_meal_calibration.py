"""Evaluate a blinded meal-weighing trial from one JSON object per meal."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import median


CONDITIONS = ("photo", "quick", "3d")
SPLITS = {"development", "held_out"}
OUTCOMES = {"completed", "failed", "abandoned", "not_attempted"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scalar(value):
    return type(value) in (int, float) and 0 <= value <= 1_000_000 and isfinite(value)


def mass_map(value):
    return isinstance(value, dict) and all(
        isinstance(key, str) and key.strip() and scalar(grams) for key, grams in value.items()
    )


def validate(meals, expected_split):
    groups, seen_ids = {}, set()
    for item in meals:
        require(isinstance(item, dict), "Each JSON line must contain a meal object")
        meal_id, group, split = (item.get(key) for key in ("meal_id", "group_id", "split"))
        require(all(isinstance(key, str) and key.strip() for key in (meal_id, group, split)), "Missing meal, group or split ID")
        require(meal_id not in seen_ids, f"{meal_id}: duplicate meal ID")
        require(split in SPLITS, f"{meal_id}: unknown split")
        seen_ids.add(meal_id)
        require(groups.setdefault(group, split) == split, f"{group}: group crosses splits")
        truth = item.get("reference")
        require(isinstance(truth, dict) and scalar(truth.get("total_g")) and truth["total_g"] > 0,
                f"{meal_id}: positive net reference weight required")
        components = truth.get("components_g")
        if components is not None:
            require(mass_map(components) and components and all(grams > 0 for grams in components.values()),
                    f"{meal_id}: invalid ingredient weights")
        major = truth.get("major_ids", [])
        require(isinstance(major, list) and all(isinstance(key, str) and components and key in components for key in major)
                and len(major) == len(set(major)), f"{meal_id}: major ingredients must reference weighed components")
        require("nutrition_reference_kcal" not in truth or scalar(truth["nutrition_reference_kcal"]),
                f"{meal_id}: invalid nutrition reference")
        conditions = item.get("conditions")
        require(isinstance(conditions, dict) and set(conditions) == set(CONDITIONS), f"{meal_id}: all three conditions required")
        for mode, result in conditions.items():
            label = f"{meal_id}/{mode}"
            require(isinstance(result, dict) and isinstance(result.get("status"), str)
                    and result["status"] in OUTCOMES, f"{label}: invalid condition status")
            if result["status"] == "completed":
                require(scalar(result.get("total_g")) and mass_map(result.get("components_g")), f"{label}: missing estimates")
                require(scalar(result.get("seconds")), f"{label}: elapsed seconds required")
                require("kcal" not in result or scalar(result["kcal"]), f"{label}: invalid nutrition estimate")
            else:
                require(isinstance(result.get("reason"), str) and result["reason"].strip(), f"{label}: reason required")
    selected = [meal for meal in meals if meal["split"] == expected_split]
    require(selected, f"No meals in {expected_split} split")
    return selected


def ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def middle(values):
    return round(median(values), 3) if values else None


def mean(values):
    return round(sum(values) / len(values), 3) if values else None


def measure(meals, mode):
    counts = Counter({outcome: 0 for outcome in sorted(OUTCOMES)})
    missing, totals, weights, ingredient_errors, ingredient_weights, kcal_errors, times = [], [], [], [], [], [], []
    kcal_abs, kcal_weights = [], []
    major_seen = major_count = 0
    ingredient_true = ingredient_predicted = ingredient_true_positive = 0
    for item in meals:
        found, ref = item["conditions"][mode], item["reference"]
        status = found["status"]
        counts[status] += 1
        if status != "completed":
            missing.append({"meal_id": item["meal_id"], "status": status, "reason": found["reason"]})
            continue
        totals.append(abs(found["total_g"] - ref["total_g"]))
        weights.append(ref["total_g"])
        times.append(found["seconds"])
        guessed = found["components_g"]
        known = ref.get("components_g")
        if known is not None:
            major = ref.get("major_ids", [])
            major_count += len(major)
            major_seen += sum(guessed.get(key, 0) > 0 for key in major)
            ingredient_weights.extend(known.values())
            truth_ids = {key for key, grams in known.items() if grams > 0}
            guessed_ids = {key for key, grams in guessed.items() if grams > 0}
            ingredient_true += len(truth_ids)
            ingredient_predicted += len(guessed_ids)
            ingredient_true_positive += len(truth_ids & guessed_ids)
            for key in known.keys() | guessed.keys():
                ingredient_errors.append(abs(guessed.get(key, 0) - known.get(key, 0)))
        if "kcal" in found and "nutrition_reference_kcal" in ref:
            error = found["kcal"] - ref["nutrition_reference_kcal"]
            kcal_errors.append(error)
            kcal_abs.append(abs(error))
            kcal_weights.append(ref["nutrition_reference_kcal"])
    attempted = len(meals) - counts["not_attempted"]
    return {
        "outcomes": dict(counts), "attempted": attempted, "incomplete": missing,
        "failure_rate": ratio(counts["failed"], attempted),
        "abandonment_rate": ratio(counts["abandoned"], attempted),
        "completed_seconds_median": middle(times),
        "total_weight_abs_error_median_g": middle(totals),
        "total_weight_wmape": ratio(sum(totals), sum(weights)),
        "ingredient_abs_error_median_g": middle(ingredient_errors),
        "ingredient_wmape": ratio(sum(ingredient_errors), sum(ingredient_weights)),
        "major_recall": ratio(major_seen, major_count),
        "major_seen": major_seen,
        "major_weighed": major_count,
        "ingredient_true": ingredient_true,
        "ingredient_predicted": ingredient_predicted,
        "ingredient_true_positive": ingredient_true_positive,
        "ingredient_precision": ratio(ingredient_true_positive, ingredient_predicted),
        "ingredient_recall": ratio(ingredient_true_positive, ingredient_true),
        "ingredient_f1": ratio(2 * ingredient_true_positive, ingredient_true + ingredient_predicted),
        "nutrition_reference_pairs": len(kcal_errors),
        "nutrition_reference_signed_error_median_kcal": middle(kcal_errors),
        "nutrition_reference_abs_error_median_kcal": middle(kcal_abs),
        "nutrition_reference_mae_kcal": mean(kcal_abs),
        "nutrition_reference_wmape": ratio(sum(kcal_abs), sum(kcal_weights)),
    }


def evaluate(meals, split):
    selected = validate(meals, split)
    paired = [item for item in selected if all(
        item["conditions"][mode]["status"] == "completed" for mode in CONDITIONS
    )]
    groups = len({item["group_id"] for item in selected})
    return {"split": split, "meals": len(selected), "groups": groups,
            "meets_held_out_collection_target": split == "held_out" and groups >= 50,
            "conditions": {mode: measure(selected, mode) for mode in CONDITIONS},
            "paired_meals": len(paired),
            "paired_conditions": {mode: measure(paired, mode) for mode in CONDITIONS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--split", choices=sorted(SPLITS), default="held_out")
    args = parser.parse_args()
    try:
        with args.dataset.open(encoding="utf-8-sig") as source:
            items = [json.loads(line) for line in source if line.strip()]
        result = evaluate(items, args.split)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
