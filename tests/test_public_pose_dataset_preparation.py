import csv
import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "prepare_public_pose_datasets.py"


def load_module():
    spec = importlib.util.spec_from_file_location("prepare_public_pose_datasets", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PublicPoseDatasetPreparationTest(unittest.TestCase):
    def test_public_dataset_label_mapping_covers_core_actions(self):
        module = load_module()

        self.assertEqual(module.normalize_public_label("squats_down"), "squat")
        self.assertEqual(module.normalize_public_label("pushups_up"), "push_up")
        self.assertEqual(module.normalize_public_label("left_bicep"), "bicep_curl")
        self.assertEqual(module.normalize_public_label("right_shoulder"), "later_raise")
        self.assertIsNone(module.normalize_public_label("rest"))

    def test_prepare_public_pose_dataset_writes_svm_feature_csv(self):
        module = load_module()
        output = ROOT / "runtime_data" / "test_public_samples.csv"
        if output.exists():
            output.unlink()

        summary = module.prepare_public_pose_dataset(
            source_root=ROOT / "datasets" / "public_action_sources",
            output_path=output,
            max_per_label=40,
        )

        self.assertTrue(output.exists())
        self.assertGreater(summary["written_rows"], 0)
        self.assertTrue({"squat", "push_up", "bicep_curl", "later_raise"}.issubset(summary["labels"]))
        self.assertIn("kaggle:muhannadtuameh/exercise-recognition-time-series", summary["source_counts"])

        with output.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))

        self.assertTrue(rows)
        self.assertTrue({"sample_id", "label", "source", "left_knee_angle", "right_elbow_angle"}.issubset(rows[0]))


if __name__ == "__main__":
    unittest.main()
