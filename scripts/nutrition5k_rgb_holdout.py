"""Evaluate the locked RGB candidate on the frozen official holdout."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from scripts.evaluate_photo_tiers import load_manifest
from scripts.nutrition5k_rgb_baseline import DEV_SHA, MANIFEST, TARGETS, day, nearest, partition
from scripts.nutrition5k_rgb_regression import errors, estimate, read_image

MODEL_FILES = {
    "nutrition5k_rgb_baseline.py": "a6f4fd5c548a9c1b8e0545dcc877a9e972109743b0820dd3be382e41fed30ba6",
    "nutrition5k_rgb_regression.py": "3716d5fcccabab3499d1e2170c39057e9b43b43e01afe4c506b14dcc633e1195",
}
HOLDOUT_SHA = "5ee26c380d4684f3380d818c2e72643681f1dc0a039dc455312b16cc02c9d352"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_disjoint(development, held):
    for key in ("dish_id", "recipe_group_id", "image_sha256"):
        if {r[key] for r in development} & {r[key] for r in held}:
            raise ValueError(f"development overlaps holdout by {key}")


def run(root, output):
    holdout = MANIFEST.with_name("nutrition5k_frozen_held_out.csv")
    files = {MANIFEST: DEV_SHA, holdout: HOLDOUT_SHA}
    files.update({Path(__file__).with_name(name): digest for name, digest in MODEL_FILES.items()})
    for path, digest in files.items():
        if sha(path) != digest:
            raise ValueError(f"locked input digest mismatch: {path.name}")
    development = load_manifest(MANIFEST, "development")
    held = load_manifest(holdout, "held_out")
    assert_disjoint(development, held)
    train, _ = partition(development)
    cv2.setNumThreads(1)
    grids, features = zip(*(read_image(root, r) for r in train))
    held_grids, held_features = zip(*(read_image(root, r) for r in held))
    train_actual = np.asarray([[float(r[name]) for name in TARGETS] for r in train])
    actual = np.asarray([[float(r[name]) for name in TARGETS] for r in held])
    bank = np.stack(grids)
    retrieved = [nearest(g, bank, train)[0] for g in held_grids]
    with threadpool_limits(limits=2):
        candidate = estimate(np.stack(features), train_actual, np.stack(held_features))
    estimates = {
        "training_median": np.tile([median(column) for column in train_actual.T], (len(held), 1)),
        "lab_grid_median15": np.asarray([[p[k] for k in TARGETS] for p in retrieved]),
        "rgb_regression": candidate,
    }

    def scores(indices):
        return {name: {key: errors(actual[indices, i], predictions[indices, i])
                       for key, predictions in estimates.items()} for i, name in enumerate(TARGETS)}

    output.mkdir(parents=True, exist_ok=False)
    predictions = output / "predictions.jsonl"
    with predictions.open("w", encoding="utf-8", newline="\n") as dest:
        for i, row in enumerate(held):
            print(json.dumps({
                "dish_id": row["dish_id"], "stratum": row["stratum"],
                "reference": dict(zip(TARGETS, actual[i])),
                **{key: dict(zip(TARGETS, values[i])) for key, values in estimates.items()},
            }, ensure_ascii=False), file=dest)

    report = {
        "method": "rgb-texture-color-hgb-median-v1",
        "input_sha256": {path.name: digest for path, digest in files.items()},
        "versions": {"python": platform.python_version(), "cv2": cv2.__version__,
                     "numpy": np.__version__, "sklearn": sklearn.__version__},
        "train": len(train), "held_out": len(held),
        "train_cafes": sorted({r["cafe"] for r in train}),
        "holdout_cafes": sorted({r["cafe"] for r in held}),
        "shared_days": len({day(r) for r in train} & {day(r) for r in held}),
        "predictions_sha256": sha(predictions),
        "overall": scores(slice(None)),
        "strata": {},
        "largest_errors": {},
    }
    for stratum in sorted({r["stratum"] for r in held}):
        indices = [i for i, r in enumerate(held) if r["stratum"] == stratum]
        report["strata"][stratum] = {"n": len(indices), "scores": scores(indices)}
    for i, name in enumerate(TARGETS):
        worst = np.argsort(-np.abs(actual[:, i] - candidate[:, i]), kind="stable")[:5]
        report["largest_errors"][name] = [
            {"dish_id": held[j]["dish_id"], "stratum": held[j]["stratum"],
             "actual": float(actual[j, i]), "estimate": float(candidate[j, i])}
            for j in worst
        ]
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"overall": report["overall"], "shared_days": report["shared_days"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)
