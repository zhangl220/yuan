"""Export MediaPipe landmark JSONL samples to SVM feature CSV.

Input JSONL format, one sample per line:
{"sample_id":"squat_001","label":"squat","source":"camera","landmarks":[{"x":0.1,"y":0.2,"z":0,"visibility":0.9}, ...]}
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pose_svm_classifier import FEATURE_NAMES, extract_pose_features


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="JSONL file containing label + landmarks")
    parser.add_argument("--output", default=str(ROOT / "datasets" / "pose_svm_real_samples.csv"))
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with input_path.open("r", encoding="utf-8") as src, output_path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow(["sample_id", "label", "source", *FEATURE_NAMES])
        for line_number, line in enumerate(src, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            label = str(item.get("label") or "").strip()
            landmarks = item.get("landmarks") or []
            if not label or not isinstance(landmarks, list) or len(landmarks) < 17:
                raise ValueError(f"Invalid sample at line {line_number}")
            sample_id = item.get("sample_id") or f"sample_{line_number:05d}"
            source = item.get("source") or input_path.name
            features = extract_pose_features(landmarks)
            writer.writerow([sample_id, label, source, *[round(value, 6) for value in features]])
            count += 1

    print(json.dumps({"output": str(output_path), "samples": count}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
