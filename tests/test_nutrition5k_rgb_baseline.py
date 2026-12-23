import hashlib
import json

import cv2
import numpy as np
import pytest

from scripts.nutrition5k_rgb_baseline import features, nearest, partition


def test_partition_purges_recipe_and_image_across_days():
    rows = [dict(dish_id=f"dish_{d * 86400}", split="development",
                 recipe_group_id=str(d), image_sha256=str(d)) for d in range(5)]
    rows[1]["recipe_group_id"] = rows[4]["recipe_group_id"]
    rows[2]["image_sha256"] = rows[4]["image_sha256"]
    assert partition(rows) == ([rows[0], rows[3]], [rows[4]])
    rows[4]["split"] = "held_out"
    with pytest.raises(ValueError, match="development"):
        partition(rows)


def test_features_verify_before_decode(tmp_path):
    path = tmp_path / "菜.png"
    raw = cv2.imencode(".png", np.full((72, 96, 3), 45, np.uint8))[1].tobytes()
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    assert features(path, digest).shape == (324,)
    path.write_bytes(raw + b"changed")
    with pytest.raises(ValueError, match="digest"):
        features(path, digest)


def test_predictions_only_read_training_labels():
    rows = [dict(dish_id=str(i), total_mass_g=i+1, total_calories=2*i+2,
                 components_json=json.dumps({"x": i+1})) for i in range(16)]
    bank = np.arange(16, dtype=np.float32)[:, None]
    aggregate, source, prediction = nearest(np.array([15]), bank, rows)
    assert aggregate == {"total_mass_g": 9, "total_calories": 18}
    assert source == "15"
    assert prediction["components_g"] == {"x": 16}
    assert prediction["total_g"] == 16
    assert prediction["kcal"] == 32
