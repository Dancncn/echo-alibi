import numpy as np
import pytest

from echo_alibi.scorers import ANTI_SPOOF, GATES, NAMES, REPLAY, RISK_RANGE, WINDOW, AntiSpoof, Robust, RobustRisk, fixed_window, preemphasis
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
        assert set(table) == {"robust", REPLAY, *ANTI_SPOOF}
    assert set(Thresholds().block) == {"robust", REPLAY} and set(GATES) <= set(NAMES)


@pytest.mark.parametrize("name, amount", [("spectra-aasist", 0.97), ("aasist", 0.0)])
def test_public_models_get_the_input_their_authors_used(name, amount):
    heard = []

    class Session:
        def run(self, _outputs, inputs):
            heard.append(inputs["wav"])
            return [np.array([[0.0, 2.5]])]

    detector, wave = AntiSpoof(name), np.random.default_rng(0).normal(0, 0.1, 9000).astype(np.float32)
    detector._session = Session()
    assert detector.risk(wave) == -2.5  # “真人”得分取反
    assert np.array_equal(heard[0][0], fixed_window(preemphasis(wave, amount)))


def test_both_risks_come_from_one_pass():
    torch = pytest.importorskip("torch")
    sizes = []

    class Network:
        layer_weights = torch.zeros(1)

        def __call__(self, batch):
            sizes.append(batch.shape[1])
            return torch.tensor([[3.0, 1.0]]), torch.tensor([[0.0, 4.0]])

    network = Robust()
    network._model = Network()
    for seconds in (0.5, 9.0):
        wave = np.full(int(seconds * 16_000), seconds, np.float32)
        assert [RobustRisk(network, index).risk(wave) for index in (0, 1)] == [2.0, -4.0]
    assert sizes == [16_000, 64_000]  # 每条只推理一次；太短的补到 1 秒，太长的取前 4 秒
