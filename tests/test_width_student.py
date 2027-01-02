import pytest


def test_width_student_returns_two_risk_logits_for_variable_length():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    from echo_alibi.training.width_student import WidthStudent

    model = WidthStudent(width=128, layers=2, heads=2).eval()
    with torch.inference_mode():
        fake, replay = model(torch.randn(2, 4_000))
    assert fake.shape == replay.shape == (2, 2)


def test_width_student_rejects_non_divisible_attention_width():
    pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    from echo_alibi.training.width_student import WidthStudent

    with pytest.raises(ValueError, match="heads"):
        WidthStudent(width=130, layers=2, heads=3)


def test_width_student_has_a_pretrained_base_compatible_preset():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    from echo_alibi.training.width_student import WidthStudent

    model = WidthStudent(width=128, layers=2, heads=2, preset="wav2vec2_base").eval()
    with torch.inference_mode():
        fake, replay = model(torch.randn(1, 4_000))
    assert fake.shape == replay.shape == (1, 2)
