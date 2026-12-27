import numpy as np
import pytest

from echo_alibi.metrics import auc, eer, separation


def test_perfect_separation():
    value, threshold = eer([0, 1, 2], [5, 6, 7])
    assert value == 0 and 2 < threshold < 5


def test_identical_scores_are_chance():
    assert eer([1, 1, 1, 1], [1, 1, 1, 1])[0] == pytest.approx(0.5)


def test_reversed_scores_are_worse_than_chance():
    assert eer([5, 6, 7], [0, 1, 2])[0] == pytest.approx(1.0)


def test_known_overlap():
    # 真人 4 条里 1 条偏高，合成 4 条里 1 条偏低
    assert eer([0, 1, 2, 6], [3, 7, 8, 9])[0] == pytest.approx(0.25)


def test_auc_is_the_share_of_pairs_in_the_right_order():
    assert auc([0, 1], [2, 3]) == 1 and auc([2, 3], [0, 1]) == 0
    assert auc([1, 1], [1, 1]) == 0.5  # 分数相同算一半
    assert auc([0, 2], [1, 3]) == 0.75


def test_interval_contains_the_estimate():
    rng = np.random.default_rng(0)
    result = separation(rng.normal(0, 1, 60), rng.normal(1.5, 1, 60), rounds=300)
    assert result.low <= result.eer <= result.high and result.high - result.low > 0.05


def test_empty_side_is_an_error():
    with pytest.raises(ValueError):
        eer([], [1])
