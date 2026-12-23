"""Compare RGB regression with retrieval on the frozen development partition."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from scripts.evaluate_photo_tiers import load_manifest
from scripts.nutrition5k_rgb_baseline import DEV_SHA, MANIFEST, TARGETS, nearest, partition


def histogram(values, bins):
    counts, _ = np.histogram(values, bins=bins, range=(0, 256))
    return counts / max(1, counts.sum())


def describe(small):
    """Use spatial color, saturation, intensity contrast and edge occupancy."""
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV_FULL)
    light = lab[:, :, 0].astype(np.float32)
    dx = cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3)
    edges = cv2.magnitude(dx, dy)
    saturation, value = hsv[:, :, 1:].transpose(2, 0, 1)
    colored = (saturation > 45) & (value > 20)
    height, width = light.shape
    center = np.s_[height // 4:height * 3 // 4, width // 4:width * 3 // 4]
    spatial = cv2.resize(lab, (6, 5), interpolation=cv2.INTER_AREA).flatten()
    grid = cv2.resize(lab, (12, 9), interpolation=cv2.INTER_AREA).flatten()
    energies = []
    for region in (np.s_[:, :], center):
        chroma = colored[region]
        energies.extend([
            chroma.mean(), (edges[region] > 45).mean(), (value[region] < 20).mean(),
            light[region].std(), *histogram(light[region], 16),
            *histogram(hsv[region][:, :, 0][chroma], 18),
            *histogram(saturation[region], 12),
        ])
    return grid.astype(np.float32), np.asarray([*spatial, *energies], dtype=np.float32)


def read_image(root, row):
    image = root / row["image_path"]
    raw = image.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["image_sha256"]:
        raise ValueError(f"image digest mismatch: {row['dish_id']}")
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"invalid image: {row['dish_id']}")
    return describe(cv2.resize(bgr, (96, 72), interpolation=cv2.INTER_AREA))


def errors(actual, predicted):
    residual = np.abs(predicted - actual)
    denominator = actual.sum()
    return {
        "mae": float(residual.mean()),
        "median_absolute_error": float(np.median(residual)),
        "wmape": float(residual.sum() / denominator) if denominator else None,
    }


def estimate(train_features, train_targets, valid_features):
    columns = []
    for target in train_targets.T:
        model = HistGradientBoostingRegressor(
            loss="quantile", quantile=0.5, learning_rate=0.07, max_iter=165,
            max_leaf_nodes=15, min_samples_leaf=25, l2_regularization=1,
            early_stopping=False, random_state=0,
        )
        model.fit(train_features, target)
        columns.append(model.predict(valid_features).clip(min=0))
    return np.column_stack(columns)


def compare(root, output):
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != DEV_SHA:
        raise ValueError("expected frozen development v1 manifest")
    rows = load_manifest(MANIFEST, "development")
    train, valid = partition(rows)
    output.mkdir(parents=True, exist_ok=False)
    train_grid, train_features = zip(*(read_image(root, row) for row in train))
    valid_grid, valid_features = zip(*(read_image(root, row) for row in valid))
    train_grid = np.stack(train_grid)
    train_targets = np.asarray([[float(row[name]) for name in TARGETS] for row in train])
    actual = np.asarray([[float(row[name]) for name in TARGETS] for row in valid])
    baseline = np.asarray([
        [prediction[key] for key in TARGETS]
        for prediction, _, _ in (nearest(grid, train_grid, train) for grid in valid_grid)
    ])
    with threadpool_limits(limits=2):
        candidate = estimate(np.stack(train_features), train_targets, np.stack(valid_features))
    predictions = output / "paired_predictions.jsonl"
    with predictions.open("w", encoding="utf-8") as dest:
        for row, target, old, new in zip(valid, actual, baseline, candidate):
            print(json.dumps({
                "dish_id": row["dish_id"], "stratum": row["stratum"],
                "reference": dict(zip(TARGETS, target)),
                "lab_grid_median15": dict(zip(TARGETS, old)),
                "rgb_regression": dict(zip(TARGETS, new)),
            }, ensure_ascii=False), file=dest)

    def metrics(mask):
        return {
            "n": int(mask.sum()),
            **{name: {
                "lab_grid_median15": errors(actual[mask, index], baseline[mask, index]),
                "rgb_regression": errors(actual[mask, index], candidate[mask, index]),
            } for index, name in enumerate(TARGETS)},
        }

    strata = np.asarray([row["stratum"] for row in valid])
    report = {
        "method": "rgb-texture-color-hgb-median-v1", "dev_sha256": DEV_SHA,
        "predictions_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
        "train": len(train), "validation": len(valid), "purged": len(rows) - len(train) - len(valid),
        "overall": metrics(np.ones(len(valid), dtype=bool)),
        "strata": {key: metrics(strata == key) for key in sorted(set(strata))},
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path, help="New directory for local benchmark files")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(compare(args.root, args.output), ensure_ascii=False))
