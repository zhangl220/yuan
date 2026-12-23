"""Pose-landmark SVM classifier utilities.

The runtime is intentionally optional: if scikit-learn/joblib is not installed
or the model artifact is missing, the application can keep using the rule
engine while reporting that SVM is unavailable.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


MODELS_DIR = Path(__file__).resolve().parent / "models"
ARTIFACT_CANDIDATES = [
    {
        "model_path": MODELS_DIR / "pose_svm_public_classifier.joblib",
        "metrics_path": MODELS_DIR / "pose_svm_public_metrics.json",
        "evidence_tier": "public_dataset_benchmark",
    },
    {
        "model_path": MODELS_DIR / "pose_svm_classifier.joblib",
        "metrics_path": MODELS_DIR / "pose_svm_metrics.json",
        "evidence_tier": "seed_baseline",
    },
]


FEATURE_NAMES = [
    "left_knee_angle",
    "right_knee_angle",
    "left_elbow_angle",
    "right_elbow_angle",
    "left_shoulder_angle",
    "right_shoulder_angle",
    "left_hip_angle",
    "right_hip_angle",
    "torso_vertical_angle",
    "ankle_spread",
    "wrist_height_delta",
    "knee_lift_delta",
    "hip_to_shoulder_width_ratio",
    "left_body_line_angle",
    "right_body_line_angle",
]

DEFAULT_CONFIDENCE_THRESHOLD = 0.68
DEFAULT_MARGIN_THRESHOLD = 0.14
DEFAULT_MAX_CONFUSION_HOTSPOTS = 5


def _point(landmarks: List[Dict[str, Any]], index: int) -> Optional[Dict[str, float]]:
    if index >= len(landmarks):
        return None
    point = landmarks[index] or {}
    try:
        return {
            "x": float(point.get("x", 0.0)),
            "y": float(point.get("y", 0.0)),
            "z": float(point.get("z", 0.0)),
            "visibility": float(point.get("visibility", 1.0)),
        }
    except (TypeError, ValueError):
        return None


def _distance(a: Optional[Dict[str, float]], b: Optional[Dict[str, float]]) -> float:
    if not a or not b:
        return 0.0
    return math.sqrt((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2)


def _angle(a: Optional[Dict[str, float]], b: Optional[Dict[str, float]], c: Optional[Dict[str, float]]) -> float:
    if not a or not b or not c:
        return 0.0
    v1x = a["x"] - b["x"]
    v1y = a["y"] - b["y"]
    v2x = c["x"] - b["x"]
    v2y = c["y"] - b["y"]
    dot = v1x * v2x + v1y * v2y
    mag1 = math.hypot(v1x, v1y)
    mag2 = math.hypot(v2x, v2y)
    if mag1 < 1e-8 or mag2 < 1e-8:
        return 0.0
    cosine = max(-1.0, min(1.0, dot / (mag1 * mag2)))
    return math.degrees(math.acos(cosine))


def extract_pose_features(landmarks: Iterable[Dict[str, Any]]) -> List[float]:
    """Extract stable geometric features from MediaPipe 33-pose landmarks."""
    points = list(landmarks or [])
    left_shoulder = _point(points, 11)
    right_shoulder = _point(points, 12)
    left_elbow = _point(points, 13)
    right_elbow = _point(points, 14)
    left_wrist = _point(points, 15)
    right_wrist = _point(points, 16)
    left_hip = _point(points, 23)
    right_hip = _point(points, 24)
    left_knee = _point(points, 25)
    right_knee = _point(points, 26)
    left_ankle = _point(points, 27)
    right_ankle = _point(points, 28)

    shoulder_mid = {
        "x": ((left_shoulder or {}).get("x", 0.0) + (right_shoulder or {}).get("x", 0.0)) / 2,
        "y": ((left_shoulder or {}).get("y", 0.0) + (right_shoulder or {}).get("y", 0.0)) / 2,
    }
    hip_mid = {
        "x": ((left_hip or {}).get("x", 0.0) + (right_hip or {}).get("x", 0.0)) / 2,
        "y": ((left_hip or {}).get("y", 0.0) + (right_hip or {}).get("y", 0.0)) / 2,
    }
    vertical_ref = {"x": hip_mid["x"], "y": hip_mid["y"] - 1.0}

    shoulder_width = max(_distance(left_shoulder, right_shoulder), 1e-4)
    hip_width = _distance(left_hip, right_hip)
    ankle_spread = _distance(left_ankle, right_ankle) / shoulder_width
    wrist_y = [p["y"] for p in [left_wrist, right_wrist] if p]
    shoulder_y = [p["y"] for p in [left_shoulder, right_shoulder] if p]
    knee_y = [p["y"] for p in [left_knee, right_knee] if p]
    hip_y = [p["y"] for p in [left_hip, right_hip] if p]

    wrist_height_delta = (sum(shoulder_y) / max(1, len(shoulder_y))) - (sum(wrist_y) / max(1, len(wrist_y))) if wrist_y and shoulder_y else 0.0
    knee_lift_delta = (sum(hip_y) / max(1, len(hip_y))) - min(knee_y) if knee_y and hip_y else 0.0

    return [
        _angle(left_hip, left_knee, left_ankle),
        _angle(right_hip, right_knee, right_ankle),
        _angle(left_shoulder, left_elbow, left_wrist),
        _angle(right_shoulder, right_elbow, right_wrist),
        _angle(left_hip, left_shoulder, left_elbow),
        _angle(right_hip, right_shoulder, right_elbow),
        _angle(left_shoulder, left_hip, left_knee),
        _angle(right_shoulder, right_hip, right_knee),
        _angle(shoulder_mid, hip_mid, vertical_ref),
        ankle_spread,
        wrist_height_delta,
        knee_lift_delta,
        hip_width / shoulder_width,
        _angle(left_shoulder, left_hip, left_ankle),
        _angle(right_shoulder, right_hip, right_ankle),
    ]


def _read_metrics(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _extract_confusion_hotspots(metrics: Dict[str, Any], max_items: int = DEFAULT_MAX_CONFUSION_HOTSPOTS) -> List[Dict[str, Any]]:
    confusion = metrics.get("confusion_matrix") or {}
    labels = [str(item) for item in confusion.get("labels") or []]
    matrix = confusion.get("matrix") or []
    hotspots: List[Dict[str, Any]] = []
    for actual_index, row in enumerate(matrix):
        if actual_index >= len(labels) or not isinstance(row, list):
            continue
        actual_label = labels[actual_index]
        for predicted_index, value in enumerate(row):
            if predicted_index >= len(labels) or predicted_index == actual_index:
                continue
            errors = int(value or 0)
            if errors <= 0:
                continue
            hotspots.append({
                "actual": actual_label,
                "predicted": labels[predicted_index],
                "count": errors,
            })
    hotspots.sort(key=lambda item: (-item["count"], item["actual"], item["predicted"]))
    return hotspots[:max_items]


def build_runtime_guardrails(metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
        "margin_threshold": DEFAULT_MARGIN_THRESHOLD,
        "confusion_hotspots": _extract_confusion_hotspots(metrics),
        "abstain_policy": "当置信度偏低或前两候选差距过小时，不把结果当作最终动作结论。",
    }


def evaluate_prediction_guardrails(
    label: str,
    confidence: Optional[float],
    probabilities: Dict[str, float],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    sorted_candidates = sorted(
        ((str(name), float(score)) for name, score in (probabilities or {}).items()),
        key=lambda item: item[1],
        reverse=True,
    )
    top_candidates = [
        {"label": candidate_label, "score": round(candidate_score, 4)}
        for candidate_label, candidate_score in sorted_candidates[:3]
    ]
    margin = None
    if len(sorted_candidates) >= 2:
        margin = round(sorted_candidates[0][1] - sorted_candidates[1][1], 4)

    accepted = True
    reason = "accepted"
    if confidence is None:
        accepted = False
        reason = "probability_unavailable"
    elif confidence < DEFAULT_CONFIDENCE_THRESHOLD:
        accepted = False
        reason = "low_confidence"
    elif margin is not None and margin < DEFAULT_MARGIN_THRESHOLD:
        accepted = False
        reason = "small_margin"

    hotspots = _extract_confusion_hotspots(metrics)
    confusing_pairs = {
        (item["actual"], item["predicted"])
        for item in hotspots
    } | {
        (item["predicted"], item["actual"])
        for item in hotspots
    }
    if accepted and len(sorted_candidates) >= 2:
        top1, top2 = sorted_candidates[0][0], sorted_candidates[1][0]
        if (top1, top2) in confusing_pairs and margin is not None and margin < (DEFAULT_MARGIN_THRESHOLD + 0.04):
            accepted = False
            reason = "ambiguous_confusion_pair"

    return {
        "accepted": accepted,
        "reason": reason,
        "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
        "margin_threshold": DEFAULT_MARGIN_THRESHOLD,
        "confidence": round(float(confidence), 4) if confidence is not None else None,
        "margin": margin,
        "top_candidates": top_candidates,
    }


def _resolve_artifact_bundle() -> Dict[str, Any]:
    for candidate in ARTIFACT_CANDIDATES:
        metrics = _read_metrics(candidate["metrics_path"])
        if candidate["model_path"].exists():
            return {
                **candidate,
                "metrics": metrics,
                "selected": True,
            }
    fallback = ARTIFACT_CANDIDATES[0]
    return {
        **fallback,
        "metrics": _read_metrics(fallback["metrics_path"]),
        "selected": False,
    }


def svm_artifact_status() -> Dict[str, Any]:
    selected = _resolve_artifact_bundle()
    metrics = selected.get("metrics") or {}
    verified_classes = [str(item) for item in (metrics.get("public_verified_classes") or metrics.get("classes") or [])]
    return {
        "available": selected["model_path"].exists(),
        "model_path": str(selected["model_path"]),
        "metrics_path": str(selected["metrics_path"]),
        "evidence_tier": selected.get("evidence_tier"),
        "verified_classes": verified_classes,
        "class_count": len(verified_classes),
        "metrics": metrics,
        "runtime_guardrails": build_runtime_guardrails(metrics),
        "artifact_candidates": [
            {
                "model_path": str(candidate["model_path"]),
                "metrics_path": str(candidate["metrics_path"]),
                "available": candidate["model_path"].exists(),
                "evidence_tier": candidate["evidence_tier"],
            }
            for candidate in ARTIFACT_CANDIDATES
        ],
    }


@lru_cache(maxsize=1)
def _load_model_bundle() -> Optional[Dict[str, Any]]:
    selected = _resolve_artifact_bundle()
    model_path = selected["model_path"]
    if not model_path.exists():
        return None
    try:
        import joblib
    except Exception:
        return None
    try:
        bundle = joblib.load(model_path)
        metadata = dict(bundle.get("metadata") or {})
        metadata.setdefault("model_path", str(model_path))
        metadata.setdefault("metrics_path", str(selected["metrics_path"]))
        metadata.setdefault("evidence_tier", selected.get("evidence_tier"))
        bundle["metadata"] = metadata
        return bundle
    except Exception:
        return None


def predict_pose_class(landmarks: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    bundle = _load_model_bundle()
    if not bundle:
        return {
            "success": False,
            "error": "SVM model artifact is unavailable. Run scripts/train_pose_svm.py first.",
            "status": svm_artifact_status(),
        }

    features = extract_pose_features(landmarks)
    model = bundle["model"]
    label = str(model.predict([features])[0])
    confidence = None
    probabilities = {}
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba([features])[0]
        classes = [str(item) for item in model.classes_]
        probabilities = {classes[i]: round(float(proba[i]), 4) for i in range(len(classes))}
        confidence = max(probabilities.values()) if probabilities else None
    metrics = _read_metrics(Path(str(bundle.get("metadata", {}).get("metrics_path", ""))))
    guardrail = evaluate_prediction_guardrails(label, confidence, probabilities, metrics)

    return {
        "success": True,
        "label": label,
        "accepted": guardrail["accepted"],
        "confidence": confidence,
        "probabilities": probabilities,
        "features": dict(zip(FEATURE_NAMES, features)),
        "guardrail": guardrail,
        "metadata": bundle.get("metadata", {}),
    }
