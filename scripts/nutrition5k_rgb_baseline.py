"""Local RGB retrieval benchmark on the frozen Nutrition5k development partition."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from scripts.evaluate_photo_tiers import evaluate_tiers, load_manifest

MANIFEST = Path(__file__).resolve().parents[1] / "data/evaluation/nutrition5k_frozen_development.csv"
DEV_SHA = "9e6e85b1e4e0a11f617d6225415c45421e905ff9be8000c811e00888c3ea87d3"


def day(row):
    return int(row["dish_id"].removeprefix("dish_")) // 86400


def partition(rows):
    """Reserve the last fifth of UTC days, purging overlapping recipes and images."""
    if any(r["split"] != "development" for r in rows):
        raise ValueError("development only")
    days = sorted({day(r) for r in rows})
    cutoff = days[len(days) * 4 // 5]
    valid = [r for r in rows if day(r) >= cutoff]
    recipes = {r["recipe_group_id"] for r in valid}
    images = {r["image_sha256"] for r in valid}
    train = [r for r in rows if day(r) < cutoff and r["recipe_group_id"] not in recipes
             and r["image_sha256"] not in images]
    if not train:
        raise ValueError("no independent training rows")
    return train, valid


def features(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"image digest mismatch: {path.name}")
    rgb = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if rgb is None:
        raise ValueError(f"invalid image: {path.name}")
    small = cv2.resize(rgb, (96, 72), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    return cv2.resize(lab, (12, 9), interpolation=cv2.INTER_AREA).flatten().astype(np.float32)


TARGETS = ("total_mass_g", "total_calories")


def nearest(query, bank, train):
    delta = bank - query
    indices = np.argsort(np.einsum("ij,ij->i", delta, delta), kind="stable")[:15]
    match = train[indices[0]]
    aggregate = {key: median(float(train[i][key]) for i in indices) for key in TARGETS}
    return aggregate, match["dish_id"], {
        "status": "completed", "total_g": float(match["total_mass_g"]),
        "kcal": float(match["total_calories"]), "components_g": json.loads(match["components_json"]),
    }


def run(root, out):
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != DEV_SHA:
        raise ValueError("expected frozen development v1 manifest")
    rows = load_manifest(MANIFEST, "development")
    train, valid = partition(rows)
    out.mkdir(parents=True, exist_ok=False)

    def extract(row):
        return features(root / row["image_path"], row["image_sha256"])

    bank = np.stack([extract(row) for row in train])
    predictions = out / "predictions.jsonl"
    aggregates = []
    with predictions.open("w", encoding="utf-8") as dest:
        for row in valid:
            start = perf_counter()
            aggregate, source, result = nearest(extract(row), bank, train)
            aggregates.append(aggregate)
            result["seconds"] = perf_counter() - start
            record = {"dish_id": row["dish_id"], "neighbor": source, "median15": aggregate,
                      "conditions": {"photo": result}}
            print(json.dumps(record), file=dest)
    manifest = out / "validation.csv"
    with manifest.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(valid[0]))
        writer.writeheader()
        writer.writerows(valid)
    report = evaluate_tiers(manifest, predictions, "development")
    controls = {}
    regression = {}
    for key in TARGETS:
        center = median(float(r[key]) for r in train)
        labels = [float(r[key]) for r in valid]
        controls[key] = {"median": center, "wmape": sum(abs(x-center) for x in labels) / sum(labels)}
        errors = [abs(pred[key] - y) for pred, y in zip(aggregates, labels)]
        regression[key] = {"wmape": sum(errors) / sum(labels), "mae": sum(errors) / len(labels)}
    report["baseline"] = {"method": "lab-grid-1nn-v1", "dev_sha256": DEV_SHA,
                          "train": len(train), "validation": len(valid),
                          "purged": len(rows)-len(train)-len(valid), "constant": controls,
                          "median15": regression}
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report["baseline"], report["conditions"]["photo"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path, help="New directory for local evaluation files")
    args = parser.parse_args()
    run(args.root, args.out)
