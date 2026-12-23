"""SMPL-H feature extraction for the FIT3D 52-joint pose archive.

The FIT3D archive used by this project (``<subject>/smplh_52/*.npz``) does
not contain MediaPipe landmarks or 3D joint positions. Each file stores
SMPL-H axis-angle pose parameters of shape ``(num_frames, 156)`` plus
auxiliary arrays (``trans``/``transl`` are all zero after the MotionHub floor
conversion). Therefore the existing 15 MediaPipe landmark features in
``pose_svm_classifier.extract_pose_features`` cannot be computed from this
data without an external SMPL-H body model.

This module defines the alternative, fully reproducible input used by the
FIT3D SVM pipeline:

* 21 rotation-angle magnitudes (degrees) of SMPL-H body joints 1..21;
* pelvis tilt and spine-chain tilt relative to the world vertical (degrees);
* 6D rotation representation (first two rotation-matrix columns) of seven
  direction-carrying joints: left/right hip, spine1, spine2, neck and
  left/right shoulder.

A 65-dimensional frame vector is summarised over sliding windows with six
statistics (mean, std, min, max, p10, p90) -> 390 window features.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

FEATURE_VERSION = "fit3d_smplh52_rot6d_v1"

FPS = 30
WINDOW_LENGTH_FRAMES = 90
WINDOW_STRIDE_FRAMES = 45
WINDOW_SECONDS = WINDOW_LENGTH_FRAMES / FPS
WINDOW_STRIDE_SECONDS = WINDOW_STRIDE_FRAMES / FPS

WINDOW_STATS = ("mean", "std", "min", "max", "p10", "p90")

# SMPL-H 52-joint layout: joints 0..21 are body joints (0 = pelvis/root).
SMPL_H_BODY_JOINT_NAMES: Tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)

# Joint indices (SMPL-H) whose local rotation angle magnitude is used.
ROT_ANGLE_JOINTS: Tuple[int, ...] = tuple(range(1, 22))

# Joints with 3 DOF where rotation direction matters (arms raise direction,
# hip flexion/abduction, spine and neck posture).
ROT6D_JOINTS: Tuple[int, ...] = (1, 2, 3, 6, 12, 16, 17)

TILT_FEATURES: Tuple[str, ...] = (
    "pelvis_tilt_from_vertical_deg",
    "torso_chain_tilt_from_vertical_deg",
)

CLIP_FILENAME_RE = re.compile(r"^(?P<label>.+)_slice_(?P<slice_index>\d+)\.npz$")

UP_AXIS = np.array([0.0, 1.0, 0.0], dtype=np.float64)


def frame_feature_names() -> List[str]:
    names = [f"{SMPL_H_BODY_JOINT_NAMES[j]}_rot_angle_deg" for j in ROT_ANGLE_JOINTS]
    names.extend(TILT_FEATURES)
    for joint in ROT6D_JOINTS:
        base = SMPL_H_BODY_JOINT_NAMES[joint]
        names.extend(f"{base}_rot6d_{i}" for i in range(6))
    return names


FRAME_FEATURE_NAMES: List[str] = frame_feature_names()


def window_feature_names() -> List[str]:
    names: List[str] = []
    for stat in WINDOW_STATS:
        for name in FRAME_FEATURE_NAMES:
            names.append(f"{name}__{stat}")
    return names


WINDOW_FEATURE_NAMES: List[str] = window_feature_names()


def rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    """Convert axis-angle rotation vectors ``(..., 3)`` to rotation matrices."""
    rotvec = np.asarray(rotvec, dtype=np.float64)
    if rotvec.shape[-1] != 3:
        raise ValueError(f"Expected last dimension 3 for rotvec, got {rotvec.shape}")
    theta = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    small = theta < 1e-8
    safe = np.where(small, 1.0, theta)
    axis = rotvec / safe

    k = np.zeros(rotvec.shape[:-1] + (3, 3), dtype=np.float64)
    k[..., 0, 1] = -axis[..., 2]
    k[..., 0, 2] = axis[..., 1]
    k[..., 1, 0] = axis[..., 2]
    k[..., 1, 2] = -axis[..., 0]
    k[..., 2, 0] = -axis[..., 1]
    k[..., 2, 1] = axis[..., 0]

    sin = np.sin(theta)[..., None]
    cos = np.cos(theta)[..., None]
    matrices = np.eye(3, dtype=np.float64) + sin * k + (1.0 - cos) * (k @ k)
    # For tiny angles the identity matrix above is already accurate to O(1e-16).
    return matrices


def _tilt_from_vertical_deg(rotations: np.ndarray) -> np.ndarray:
    """Angle (deg) between the rotated local +Y axis and world +Y."""
    cos = np.clip(rotations[..., 1, 1], -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def extract_frame_features(poses: np.ndarray) -> np.ndarray:
    """Extract 65 per-frame features from SMPL-H axis-angle pose parameters.

    Parameters
    ----------
    poses:
        Array with shape ``(num_frames, 156)`` (or at least 66 columns):
        global orient in ``[:, :3]``, 21 body joints in ``[:, 3:66]`` and
        hand joints afterwards (ignored).
    """
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] < 66:
        raise ValueError(f"Expected poses with shape (T, 156) or at least (T, 66), got {poses.shape}")
    if not np.isfinite(poses).all():
        raise ValueError("Pose array contains NaN or infinite values")

    num_frames = poses.shape[0]
    body = poses[:, :66].reshape(num_frames, 22, 3)

    local_rotations = rotvec_to_matrix(body[:, 1:22])  # (T, 21, 3, 3)
    trace = np.trace(local_rotations, axis1=-2, axis2=-1)
    angles = np.degrees(np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0)))

    root_rotation = rotvec_to_matrix(body[:, 0])  # (T, 3, 3)
    pelvis_tilt = _tilt_from_vertical_deg(root_rotation)

    # Spine chain: pelvis -> spine1 (j3) -> spine2 (j6) -> spine3 (j9).
    torso_chain = root_rotation @ local_rotations[:, 2] @ local_rotations[:, 5] @ local_rotations[:, 8]
    torso_tilt = _tilt_from_vertical_deg(torso_chain)

    sixd_parts: List[np.ndarray] = []
    for joint in ROT6D_JOINTS:
        rotation = local_rotations[:, joint - 1]
        # 6D representation = first two rotation-matrix columns, flattened row-wise.
        sixd_parts.append(rotation[..., :, 0])
        sixd_parts.append(rotation[..., :, 1])
    sixd = np.concatenate(sixd_parts, axis=-1) if sixd_parts else np.zeros((num_frames, 0))

    return np.concatenate(
        [angles, pelvis_tilt[:, None], torso_tilt[:, None], sixd],
        axis=1,
    )


def build_window_features(
    frame_features: np.ndarray,
    window_length: int = WINDOW_LENGTH_FRAMES,
    stride: int = WINDOW_STRIDE_FRAMES,
) -> Tuple[np.ndarray, np.ndarray]:
    """Summarise frame features over sliding windows.

    Returns ``(window_matrix, window_start_frames)``. Clips shorter than
    ``window_length`` produce a single window spanning the whole clip.
    """
    frames = np.asarray(frame_features, dtype=np.float64)
    if frames.ndim != 2:
        raise ValueError(f"frame_features must be 2D, got {frames.shape}")
    total_frames = frames.shape[0]
    if total_frames == 0:
        raise ValueError("frame_features is empty")

    if total_frames >= window_length:
        starts = list(range(0, total_frames - window_length + 1, stride))
        if starts[-1] != total_frames - window_length and total_frames - window_length not in starts:
            # Ensure the tail of long clips is covered by one trailing window.
            if starts[-1] + window_length < total_frames:
                starts.append(total_frames - window_length)
    else:
        starts = [0]

    rows: List[np.ndarray] = []
    for start in starts:
        window = frames[start:start + window_length] if total_frames >= window_length else frames
        stats = [
            window.mean(axis=0),
            window.std(axis=0),
            window.min(axis=0),
            window.max(axis=0),
            np.percentile(window, 10, axis=0),
            np.percentile(window, 90, axis=0),
        ]
        rows.append(np.concatenate(stats))
    return np.vstack(rows).astype(np.float32), np.asarray(starts, dtype=np.int32)


def parse_clip_path(path: Path) -> Dict[str, Any]:
    """Parse ``<root>/<subject>/smplh_52/<label>_slice_<n>.npz`` metadata."""
    path = Path(path)
    match = CLIP_FILENAME_RE.match(path.name)
    if not match:
        raise ValueError(f"Unexpected FIT3D clip filename: {path.name}")
    label = match.group("label")
    slice_index = int(match.group("slice_index"))
    parent = path.parent
    subject = parent.parent.name if parent.name == "smplh_52" else parent.name
    return {
        "path": str(path),
        "file_name": path.name,
        "subject": subject,
        "label": label,
        "slice_index": slice_index,
        "clip_id": f"{subject}__{label}__slice{slice_index}",
    }


def list_fit3d_clip_paths(root: Path) -> List[Path]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"FIT3D root not found: {root}")
    paths = sorted(root.glob("**/*.npz"))
    if not paths:
        raise FileNotFoundError(f"No .npz clips found under: {root}")
    return paths


def load_fit3d_clip(path: Path) -> Dict[str, Any]:
    """Load one FIT3D npz clip and return metadata plus frame features."""
    meta = parse_clip_path(path)
    with np.load(path, allow_pickle=True) as data:
        poses = np.asarray(data["poses"], dtype=np.float64)
        num_frames = int(data["num_frames"]) if "num_frames" in data else int(poses.shape[0])
        fps = int(data["mocap_framerate"]) if "mocap_framerate" in data else FPS
        trans = np.asarray(data["trans"], dtype=np.float64) if "trans" in data else None
        source_path = str(data["source_path"]) if "source_path" in data else ""
        conversion_version = str(data["conversion_version"]) if "conversion_version" in data else ""
    if num_frames != poses.shape[0]:
        num_frames = int(poses.shape[0])
    pose_bytes = np.ascontiguousarray(poses, dtype=np.float64).tobytes()
    pose_md5 = hashlib.md5(pose_bytes).hexdigest()
    frame_features = extract_frame_features(poses).astype(np.float32)
    meta.update({
        "num_frames": num_frames,
        "fps": fps,
        "source_path": source_path,
        "conversion_version": conversion_version,
        "translation_all_zero": bool(trans is None or np.abs(trans).max() < 1e-8),
        "pose_md5": pose_md5,
        "frame_features": frame_features,
    })
    return meta


def is_named_exercise_label(label: str) -> bool:
    """``warmup_*`` labels are warm-up segments without standard action names."""
    return not str(label).startswith("warmup_")


def labels_for_scope(all_labels: Iterable[str], scope: str) -> List[str]:
    ordered = sorted({str(label) for label in all_labels})
    if scope == "all47":
        return ordered
    if scope == "named28":
        return [label for label in ordered if is_named_exercise_label(label)]
    raise ValueError(f"Unknown label scope: {scope}")


def clip_label_scope_flags(label: str) -> List[str]:
    flags: List[str] = []
    if str(label).startswith("warmup_"):
        flags.append("label_semantics_unclear:warmup_segment")
    return flags


def describe_feature_schema() -> Dict[str, Any]:
    return {
        "feature_version": FEATURE_VERSION,
        "input_format": "FIT3D SMPL-H 52-joint npz: poses (T, 156) axis-angle; global_orient [:, :3]; body joints [:, 3:66]; hands ignored",
        "per_frame_feature_count": len(FRAME_FEATURE_NAMES),
        "window_feature_count": len(WINDOW_FEATURE_NAMES),
        "frame_feature_names": FRAME_FEATURE_NAMES,
        "window_stats": list(WINDOW_STATS),
        "window_feature_names": WINDOW_FEATURE_NAMES,
        "window": {
            "fps": FPS,
            "length_frames": WINDOW_LENGTH_FRAMES,
            "stride_frames": WINDOW_STRIDE_FRAMES,
            "length_seconds": WINDOW_SECONDS,
            "stride_seconds": WINDOW_STRIDE_SECONDS,
        },
        "rotation_angle_definition": "geodesic angle of each SMPL-H local joint rotation (axis-angle magnitude) in degrees",
        "rot6d_definition": "first two columns of the local rotation matrix [R00,R10,R20,R01,R11,R21]",
        "tilt_definition": "angle between rotated +Y axis and world +Y (SMPL +Y is up); torso chain = R_root @ R_spine1 @ R_spine2 @ R_spine3",
    }
