"""Prepare public fitness pose datasets for the local SVM feature pipeline.

The script keeps raw public datasets unchanged and writes a derived CSV with
the same feature columns used by ``pose_svm_classifier.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pose_svm_classifier import FEATURE_NAMES, extract_pose_features


MEDIAPIPE_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky_1",
    "right_pinky_1",
    "left_index_1",
    "right_index_1",
    "left_thumb_2",
    "right_thumb_2",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]


LABEL_MAP = {
    "squats_down": "squat",
    "squats_up": "squat",
    "squat": "squat",
    "pushups_down": "push_up",
    "pushups_up": "push_up",
    "push_up": "push_up",
    "pullups_down": "pull_up",
    "pullups_up": "pull_up",
    "pull_up": "pull_up",
    "situp_down": "situp",
    "situp_up": "situp",
    "situp": "situp",
    "left_bicep": "bicep_curl",
    "right_bicep": "bicep_curl",
    "left_shoulder": "later_raise",
    "right_shoulder": "later_raise",
    "jumping_jacks_down": "jumping_jack",
    "jumping_jacks_up": "jumping_jack",
}


def normalize_public_label(label: Any) -> Optional[str]:
    """Map public dataset labels to FitMind exercise labels."""
    normalized = str(label or "").strip().lower().replace("-", "_").replace(" ", "_")
    return LABEL_MAP.get(normalized)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _landmarks_from_named_columns(row: Dict[str, Any]) -> List[Dict[str, float]]:
    landmarks = []
    for name in MEDIAPIPE_NAMES:
        landmarks.append({
            "x": _safe_float(row.get(f"x_{name}")),
            "y": _safe_float(row.get(f"y_{name}")),
            "z": _safe_float(row.get(f"z_{name}")),
            "visibility": 1.0,
        })
    return landmarks


def _landmarks_from_numbered_columns(row: Dict[str, Any]) -> List[Dict[str, float]]:
    landmarks = []
    for index in range(1, 34):
        landmarks.append({
            "x": _safe_float(row.get(f"x{index}")),
            "y": _safe_float(row.get(f"y{index}")),
            "z": _safe_float(row.get(f"z{index}")),
            "visibility": _safe_float(row.get(f"v{index}"), 1.0),
        })
    return landmarks


def _iter_exercise_recognition_samples(source_root: Path) -> Iterable[Dict[str, Any]]:
    labels_path = source_root / "kaggle_exercise_recognition" / "labels.csv"
    landmarks_path = source_root / "kaggle_exercise_recognition" / "landmarks.csv"
    if not labels_path.exists() or not landmarks_path.exists():
        return

    labels_by_pose_id: Dict[str, str] = {}
    with labels_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            labels_by_pose_id[str(row.get("pose_id"))] = str(row.get("pose") or "")

    with landmarks_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            pose_id = str(row.get("pose_id"))
            label = normalize_public_label(labels_by_pose_id.get(pose_id))
            if not label:
                continue
            yield {
                "sample_id": f"kaggle_exercise_recognition_{pose_id}",
                "label": label,
                "source": "kaggle:muhannadtuameh/exercise-recognition",
                "landmarks": _landmarks_from_named_columns(row),
            }


def _iter_gym_mediapipe_samples(source_root: Path) -> Iterable[Dict[str, Any]]:
    dataset_path = source_root / "kaggle_gym_exercise_mediapipe_33" / "dataset_all_points.csv"
    if not dataset_path.exists():
        return

    with dataset_path.open("r", encoding="utf-8", newline="") as fh:
        for index, row in enumerate(csv.DictReader(fh), start=1):
            label = normalize_public_label(row.get("class"))
            if not label:
                continue
            yield {
                "sample_id": f"kaggle_gym_mediapipe_33_{index:05d}",
                "label": label,
                "source": "kaggle:dp5995/gym-exercise-mediapipe-33-landmarks",
                "landmarks": _landmarks_from_numbered_columns(row),
            }


def _iter_exercise_time_series_samples(source_root: Path) -> Iterable[Dict[str, Any]]:
    labels_path = source_root / "kaggle_exercise_recognition_time_series" / "labels.csv"
    landmarks_path = source_root / "kaggle_exercise_recognition_time_series" / "landmarks.csv"
    if not labels_path.exists() or not landmarks_path.exists():
        return

    labels_by_vid_id: Dict[str, str] = {}
    with labels_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            label = normalize_public_label(row.get("class"))
            if label:
                labels_by_vid_id[str(row.get("vid_id"))] = label

    with landmarks_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            vid_id = str(row.get("vid_id"))
            label = labels_by_vid_id.get(vid_id)
            if not label:
                continue
            frame_order = str(row.get("frame_order") or "0")
            yield {
                "sample_id": f"kaggle_exercise_time_series_{vid_id}_{frame_order}",
                "label": label,
                "source": "kaggle:muhannadtuameh/exercise-recognition-time-series",
                "landmarks": _landmarks_from_named_columns(row),
            }


def prepare_public_pose_dataset(
    source_root: Path,
    output_path: Path,
    max_per_label: int = 0,
) -> Dict[str, Any]:
    """Write a public-source SVM feature CSV and return a short summary."""
    source_root = Path(source_root)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    skipped_by_limit: Counter[str] = Counter()
    generators = [
        _iter_exercise_time_series_samples(source_root),
        _iter_exercise_recognition_samples(source_root),
        _iter_gym_mediapipe_samples(source_root),
    ]

    with output_path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow(["sample_id", "label", "source", *FEATURE_NAMES])
        for generator in generators:
            for sample in generator or []:
                label = sample["label"]
                if max_per_label and counts[label] >= max_per_label:
                    skipped_by_limit[label] += 1
                    continue
                features = extract_pose_features(sample["landmarks"])
                writer.writerow([
                    sample["sample_id"],
                    label,
                    sample["source"],
                    *[round(value, 6) for value in features],
                ])
                counts[label] += 1
                source_counts[sample["source"]] += 1

    return {
        "output": str(output_path),
        "written_rows": int(sum(counts.values())),
        "labels": sorted(counts),
        "label_counts": dict(sorted(counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "skipped_by_limit": dict(sorted(skipped_by_limit.items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", default=str(ROOT / "datasets" / "public_action_sources"))
    parser.add_argument("--output", default=str(ROOT / "datasets" / "pose_svm_public_samples.csv"))
    parser.add_argument("--max-per-label", type=int, default=220)
    args = parser.parse_args()

    summary = prepare_public_pose_dataset(
        source_root=Path(args.source_root),
        output_path=Path(args.output),
        max_per_label=args.max_per_label,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["written_rows"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
