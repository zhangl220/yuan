import hashlib

import cv2
import numpy as np
import pytest

from scripts.nutrition5k_rgb_baseline import features
from scripts.nutrition5k_rgb_regression import describe, errors, estimate, read_image
from threadpoolctl import threadpool_limits


def test_foreground_descriptor_and_replayed_baseline(tmp_path):
    bgr = np.zeros((144, 192, 3), dtype=np.uint8)
    bgr[30:90, 40:140] = (50, 120, 210)
    image = tmp_path / "rgb.png"
    assert cv2.imwrite(str(image), bgr)
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    row = {"image_path": image.name, "image_sha256": digest, "dish_id": "dish_test"}

    grid, descriptor = read_image(tmp_path, row)

    np.testing.assert_array_equal(grid, features(image, digest))
    assert descriptor.shape == (190,)
    assert np.isfinite(descriptor).all()
    _, blank_descriptor = describe(np.zeros((72, 96, 3), np.uint8))
    assert np.isfinite(blank_descriptor).all()
    assert not np.array_equal(descriptor, blank_descriptor)

    row["image_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="image digest mismatch"):
        read_image(tmp_path, row)


def test_benchmark_reports_absolute_errors_and_explicit_zero_denominator():
    result = errors(np.array([10, 30]), np.array([15, 15]))
    assert result == {"mae": 10, "median_absolute_error": 10, "wmape": .5}
    assert errors(np.array([0]), np.array([4]))["wmape"] is None


def test_two_targets_are_learned_independently_and_remain_nonnegative():
    features = np.arange(200).reshape(-1, 1)
    targets = np.column_stack((features[:, 0], 500 - 2 * features[:, 0]))
    with threadpool_limits(limits=2):
        predicted = estimate(features, targets, [[30], [170]])
    assert predicted.shape == (2, 2)
    assert (predicted >= 0).all()
    assert predicted[0, 0] < predicted[1, 0]
    assert predicted[0, 1] > predicted[1, 1]
