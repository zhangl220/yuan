import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.evaluate_meal_calibration import evaluate


def result(total, items, **extra):
    return {"status": "completed", "total_g": total, "components_g": items, "seconds": 8, **extra}


def meal(id_, **changes):
    return {"meal_id": id_, "group_id": id_, "split": "held_out",
            "reference": {"total_g": 100, "components_g": {"rice": 70, "chicken": 30},
                          "major_ids": ["rice", "chicken"], "nutrition_reference_kcal": 140},
            "conditions": {"photo": result(110, {"rice": 80, "beans": 30}, kcal=150),
                           "quick": result(98, {"rice": 70, "chicken": 28}),
                           "3d": result(100, {"rice": 70, "chicken": 30}, kcal=140)},
            **changes}


def test_paired_metrics_and_failures_are_independent():
    complete, partial = meal("meal-A"), meal("meal-B")
    partial["conditions"]["3d"] = {"status": "abandoned", "reason": "left page"}
    partial["reference"] = {"total_g": 98}
    report = evaluate([complete, partial], "held_out")
    assert report["paired_meals"] == 1
    assert report["conditions"]["3d"]["abandonment_rate"] == 0.5
    assert report["conditions"]["3d"]["incomplete"][0]["meal_id"] == "meal-B"
    photo = report["paired_conditions"]["photo"]
    assert photo["total_weight_wmape"] == 0.1
    assert photo["ingredient_wmape"] == 0.7
    assert photo["major_recall"] == 0.5
    assert photo["nutrition_reference_signed_error_median_kcal"] == 10
    assert report["paired_conditions"]["quick"]["nutrition_reference_pairs"] == 0
    assert report["meets_held_out_collection_target"] is False


def test_repeated_groups_are_counted_once_and_cannot_cross_splits():
    rows = [meal(str(i), group_id="one-group") for i in range(60)]
    assert evaluate(rows, "held_out")["groups"] == 1
    with pytest.raises(ValueError, match="crosses splits"):
        evaluate(rows + [meal("extra", split="development", group_id="one-group")], "held_out")
    assert evaluate([meal(str(i)) for i in range(50)], "held_out")["meets_held_out_collection_target"]


def test_cli_reads_jsonl_and_emits_machine_readable_report(tmp_path):
    data = tmp_path / "meal.jsonl"
    data.write_text(json.dumps(meal("sample")) + "\n", encoding="utf-8")
    repo = Path(__file__).resolve().parents[1]
    proc = subprocess.run([sys.executable, "-X", "utf8", "scripts/evaluate_meal_calibration.py", str(data)],
                          cwd=repo, text=True, capture_output=True, check=True)
    assert json.loads(proc.stdout)["paired_meals"] == 1
    data.write_text('{"meal_id": "unfinished"}', encoding="utf-8")
    failed = subprocess.run([sys.executable, "scripts/evaluate_meal_calibration.py", str(data)],
                            cwd=repo, text=True, capture_output=True)
    assert failed.returncode == 2
    assert "Missing meal, group or split ID" in failed.stderr
