import numpy as np
import pytest

from echo_alibi.scorers import ANTI_SPOOF, NAMES, RISK_RANGE, WINDOW, fixed_window, preemphasis
from echo_alibi.judge import Thresholds


def test_short_clips_are_looped_and_long_ones_cut():
    looped = fixed_window(np.arange(30_000, dtype=np.float32))
    assert looped.size == WINDOW and looped[30_000] == 0 and looped[60_001] == 1
    assert np.array_equal(fixed_window(np.arange(WINDOW + 5)), np.arange(WINDOW))


def test_preemphasis_matches_its_definition():
    assert preemphasis([1.0, 2.0, 3.0], 0.97) == pytest.approx([1.0, 2 - 0.97, 3 - 1.94])
    assert preemphasis([1.0, 2.0, 3.0], 0.0) == pytest.approx([1.0, 2.0, 3.0])


def test_every_detector_has_a_name_a_range_and_a_threshold():
    for table in (NAMES, RISK_RANGE, Thresholds().risk):
        assert set(table) == set(ANTI_SPOOF)
