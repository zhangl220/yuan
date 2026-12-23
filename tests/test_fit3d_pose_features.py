"""Unit tests for FIT3D feature extraction (synthetic data only, no raw dataset)."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fit3d_pose_features import (  # noqa: E402
    FRAME_FEATURE_NAMES,
    WINDOW_FEATURE_NAMES,
    build_window_features,
    extract_frame_features,
    labels_for_scope,
    parse_clip_path,
    rotvec_to_matrix,
)


class Fit3DPoseFeaturesTest(unittest.TestCase):
    def test_rotvec_to_matrix_handles_identity_and_right_angle(self):
        identity = rotvec_to_matrix(np.zeros((1, 3)))
        self.assertTrue(np.allclose(identity[0], np.eye(3), atol=1e-12))

        quarter_turn = rotvec_to_matrix(np.array([[0.0, 0.0, np.pi / 2]]))[0]
        rotated = quarter_turn @ np.array([1.0, 0.0, 0.0])
        self.assertTrue(np.allclose(rotated, np.array([0.0, 1.0, 0.0]), atol=1e-8))

    def test_zero_pose_yields_zero_angles_and_tilts(self):
        poses = np.zeros((12, 156), dtype=np.float32)
        features = extract_frame_features(poses)
        self.assertEqual(features.shape, (12, 65))
        self.assertEqual(len(FRAME_FEATURE_NAMES), 65)
        angle_indices = list(range(21)) + [21, 22]
        self.assertTrue(np.allclose(features[:, angle_indices], 0.0, atol=1e-5))
        # 6D representation of the identity rotation: [1,0,0, 0,1,0] per joint.
        sixd = features[:, 23:]
        self.assertEqual(sixd.shape[1], 42)
        self.assertTrue(np.allclose(sixd[:, 0], 1.0, atol=1e-8))
        self.assertTrue(np.allclose(sixd[:, 4], 1.0, atol=1e-8))
        self.assertTrue(np.allclose(sixd[:, 1:4], np.array([[0.0, 0.0, 0.0]]), atol=1e-8))

    def test_global_tilt_is_detected(self):
        poses = np.zeros((1, 156), dtype=np.float32)
        poses[0, 0] = np.pi / 2  # rotate root 90 degrees about X: +Y tilts away from world +Y
        features = extract_frame_features(poses)
        tilt_index = FRAME_FEATURE_NAMES.index("pelvis_tilt_from_vertical_deg")
        self.assertAlmostEqual(float(features[0, tilt_index]), 90.0, delta=1e-3)

    def test_window_features_cover_clip_and_have_expected_shape(self):
        rng = np.random.default_rng(7)
        frames = rng.normal(size=(360, 65)).astype(np.float32)
        windows, starts = build_window_features(frames, window_length=90, stride=45)
        self.assertEqual(windows.shape, (7, 390))
        self.assertEqual(starts.tolist(), [0, 45, 90, 135, 180, 225, 270])
        self.assertEqual(len(WINDOW_FEATURE_NAMES), 390)
        self.assertTrue(np.isfinite(windows).all())

        constant = np.ones((200, 65), dtype=np.float32)
        windows, starts = build_window_features(constant, window_length=90, stride=45)
        self.assertEqual(windows.shape[1], 390)
        # std/p10/p90 of a constant signal are 0; mean/min/max are 1.
        std_block = windows[:, 65:130]
        self.assertTrue(np.allclose(std_block, 0.0, atol=1e-6))

    def test_short_clip_produces_single_window(self):
        frames = np.zeros((30, 65), dtype=np.float32)
        windows, starts = build_window_features(frames, window_length=90, stride=45)
        self.assertEqual(windows.shape, (1, 390))
        self.assertEqual(starts.tolist(), [0])

    def test_parse_clip_path_extracts_subject_label_and_slice(self):
        meta = parse_clip_path(Path("D:/dataset/fit3d/s03/smplh_52/squat_slice_2.npz"))
        self.assertEqual(meta["subject"], "s03")
        self.assertEqual(meta["label"], "squat")
        self.assertEqual(meta["slice_index"], 2)
        self.assertEqual(meta["clip_id"], "s03__squat__slice2")

    def test_label_scopes(self):
        labels = ["squat", "warmup_1", "pushup", "warmup_2"]
        self.assertEqual(labels_for_scope(labels, "named28"), ["pushup", "squat"])
        self.assertEqual(labels_for_scope(labels, "all47"), ["pushup", "squat", "warmup_1", "warmup_2"])


if __name__ == "__main__":
    unittest.main()
