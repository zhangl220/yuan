"""Load a saved FIT3D SVM bundle and predict one test clip.

Example:
  .venv\\Scripts\\python.exe -X utf8 scripts\\predict_fit3d_pose.py ^
    --model models\\pose_svm_fit3d_named28_window_rbf_svm.joblib ^
    --npz "D:\\数据集\\元身智界的数据集\\fit3d\\s10\\smplh_52\\squat_slice_1.npz" ^
    --json-out docs\\evaluation\\fit3d_run_20261217\\prediction_record.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fit3d_pose_features import (  # noqa: E402
    FRAME_FEATURE_NAMES,
    build_window_features,
    load_fit3d_clip,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def predict_clip(model_path: Path, npz_path: Path) -> Dict[str, Any]:
    import joblib

    bundle = joblib.load(model_path)
    pipeline = bundle["model"]
    metadata = dict(bundle.get("metadata") or {})
    family = str(metadata.get("model_family") or "window_rbf_svm")
    classes = [str(item) for item in (metadata.get("classes") or [])]
    if not classes:
        classes = [str(item) for item in getattr(pipeline, "classes_", [])]

    clip = load_fit3d_clip(npz_path)
    if family == "frame_logreg":
        unit_features = clip["frame_features"]
        unit_level = "frame_level"
        unit_shape = list(clip["frame_features"].shape)
    else:
        window_features, window_starts = build_window_features(clip["frame_features"])
        unit_features = window_features
        unit_level = "window_level"
        unit_shape = list(window_features.shape)

    unit_proba = pipeline.predict_proba(unit_features)
    class_array = np.asarray([str(item) for item in pipeline.classes_], dtype=object)
    unit_labels = class_array[np.argmax(unit_proba, axis=1)]
    clip_proba = unit_proba.mean(axis=0)
    order = np.argsort(clip_proba)[::-1]
    predicted = str(class_array[int(order[0])])
    confidence = float(clip_proba[int(order[0])])
    margin = confidence - float(clip_proba[int(order[1])]) if len(order) > 1 else confidence

    feature_preview = {
        name: round(float(clip["frame_features"][0][index]), 6)
        for index, name in enumerate(FRAME_FEATURE_NAMES[:10])
    }

    return {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "model": {
            "path": str(model_path),
            "sha256": sha256_file(model_path),
            "model_family": family,
            "label_scope": metadata.get("label_scope"),
            "hyperparameters": metadata.get("hyperparameters"),
            "classes": classes,
            "dataset_fingerprint_sha256": metadata.get("dataset_fingerprint_sha256"),
        },
        "input": {
            "npz_path": str(npz_path),
            "sha256": sha256_file(npz_path),
            "clip_id": clip["clip_id"],
            "subject": clip["subject"],
            "label_from_filename": clip["label"],
            "slice_index": clip["slice_index"],
            "num_frames": clip["num_frames"],
            "fps": clip["fps"],
            "unit_level": unit_level,
            "unit_feature_shape": unit_shape,
            "frame_feature_preview_first_frame": feature_preview,
        },
        "prediction": {
            "predicted_label": predicted,
            "confidence": round(confidence, 4),
            "margin_top1_minus_top2": round(float(margin), 4),
            "top3": [
                {"label": str(class_array[int(index)]), "probability": round(float(clip_proba[int(index)]), 4)}
                for index in order[:3]
            ],
            "class_probabilities": {
                str(class_array[int(index)]): round(float(clip_proba[int(index)]), 4)
                for index in order
            },
            "unit_prediction_counts": dict(sorted(Counter(unit_labels.tolist()).items())),
            "aggregation": "mean class probability over all units of the clip",
            "matches_filename_label": bool(predicted == clip["label"]),
        },
        "note": (
            "Standalone offline prediction for the FIT3D SMPL-H model. This is not the MediaPipe "
            "runtime path in pose_svm_classifier.py."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to a pose_svm_fit3d_*.joblib bundle")
    parser.add_argument("--npz", required=True, help="Path to a FIT3D <label>_slice_<n>.npz clip")
    parser.add_argument("--json-out", default="", help="Optional JSON output path for the prediction record")
    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    npz_path = Path(args.npz).resolve()
    record = predict_clip(model_path, npz_path)
    if args.json_out:
        output = Path(args.json_out).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        record["json_out"] = str(output)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
