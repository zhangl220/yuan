import pytest

from scripts.nutrition5k_rgb_holdout import assert_disjoint


@pytest.mark.parametrize("key", ["dish_id", "recipe_group_id", "image_sha256"])
def test_official_holdout_rejects_each_type_of_overlap(key):
    train = {"dish_id": "train", "recipe_group_id": "group-a", "image_sha256": "digest-a"}
    test = {"dish_id": "test", "recipe_group_id": "group-b", "image_sha256": "digest-b"}
    assert_disjoint([train], [test])
    test[key] = train[key]
    with pytest.raises(ValueError, match=key):
        assert_disjoint([train], [test])
