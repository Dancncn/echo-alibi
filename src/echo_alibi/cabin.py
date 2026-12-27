"""车内前端对防伪的影响：真实车内噪声、麦克风阵列、神经降噪，逐项叠加。

噪声来自 DEMAND 数据集，是在行驶的车内用麦克风阵列录的。语音直接叠加在噪声上，没有模拟
车内混响，也没有经过扬声器，所以这里只回答“前端处理会不会影响防伪”，不代表真车成绩。
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import butter, istft, sosfilt, sosfiltfilt, stft

from .audio import TARGET_DBFS, BadAudio, prepare, read_audio, rms_dbfs, set_level
from .cfad import COMMAND_S, subset
from .config import MODELS, SAMPLE_RATE
from .judge import Judge
from .metrics import Rate, separation
from .models import CABIN, fetch
from .scorers import ANTI_SPOOF, NAMES
from .store import Store

NOISE_URL = "https://zenodo.org/records/1227121/files/TCAR_16k.zip?download=1"
NOISE_MD5 = "4d930012796bd298932245a26189f973"
NOISE_FILE = MODELS / "cabin" / "TCAR_16k.zip"

@dataclass(frozen=True)
class Stage:
    title: str
    highpass: bool = True
    noisy: bool = True
    array: bool = False
    denoiser: str = ""


STAGES = (
    Stage("原始语音", highpass=False, noisy=False),
    Stage("只过高通滤波", noisy=False),
    Stage("车内噪声，单麦"),
    Stage("单麦 + 传统降噪", denoiser="wiener"),
    Stage("单麦 + 神经降噪", denoiser="neural"),
    Stage("车内噪声，4 麦阵列", array=True),
    Stage("阵列 + 传统降噪", array=True, denoiser="wiener"),
    Stage("阵列 + 神经降噪", array=True, denoiser="neural"),
)
MICS = 4
SNR_DB = 10.0  # 单个麦克风上 300–3400 Hz 的信噪比
_SPEECH_BAND = butter(4, (300, 3400), btype="bandpass", fs=SAMPLE_RATE, output="sos")
_HIGHPASS = butter(2, 100, btype="highpass", fs=SAMPLE_RATE, output="sos")  # 车内噪声 99% 的能量低于 100 Hz
_PAD = SAMPLE_RATE // 2
_CONTEXT = 2 * SAMPLE_RATE
_FRAME = 512


def load_noise() -> np.ndarray:
    """返回 (麦克风数, 采样点) 的真实车内噪声。第一次使用时下载，约 130 MB。"""
    if not NOISE_FILE.is_file():
        data = urllib.request.urlopen(NOISE_URL, timeout=120).read()
        if hashlib.md5(data).hexdigest() != NOISE_MD5:
            raise RuntimeError("车内噪声下载不完整，请重试")
        NOISE_FILE.parent.mkdir(parents=True, exist_ok=True)
        NOISE_FILE.write_bytes(data)
    with zipfile.ZipFile(NOISE_FILE) as archive:
        names = sorted(name for name in archive.namelist() if name.endswith(".wav"))[:MICS]
        return np.stack([sf.read(io.BytesIO(archive.read(name)), dtype="float32")[0] for name in names])


def band_level(wave: np.ndarray) -> float:
    """语音频段内的响度，dBFS。"""
    return rms_dbfs(sosfiltfilt(_SPEECH_BAND, wave))


def beamform(noise: np.ndarray, context: int) -> np.ndarray:
    """MVDR 波束形成，返回 context 之后的残余噪声。

    只处理噪声：假设说话人正对阵列、语音同时到达每个麦克风，这时 MVDR 不改变语音。
    噪声统计量只用开口之前的 context 段估计，和真实系统一样。这是阵列的理想情况。
    """
    _, times, spectrum = stft(noise, fs=SAMPLE_RATE, nperseg=_FRAME)
    before = spectrum[:, :, times < context / SAMPLE_RATE]
    covariance = np.einsum("mft,nft->fmn", before, before.conj()) / before.shape[2]
    power = np.trace(covariance, axis1=1, axis2=2).real / len(noise)
    covariance += (0.01 * power + 1e-12)[:, None, None] * np.eye(len(noise))
    weights = np.linalg.solve(covariance, np.ones((len(covariance), len(noise), 1)))[..., 0]
    weights /= weights.sum(axis=1, keepdims=True)
    _, output = istft(np.einsum("fm,mft->ft", weights.conj(), spectrum), fs=SAMPLE_RATE, nperseg=_FRAME)
    return output[context: noise.shape[1]]


def wiener(wave: np.ndarray) -> np.ndarray:
    """传统降噪：决策引导的维纳滤波，用开口前的一段估计噪声，最多压低 20 dB。"""
    hop = _FRAME // 4
    _, times, spectrum = stft(wave, fs=SAMPLE_RATE, nperseg=_FRAME, noverlap=_FRAME - hop)
    power = np.abs(spectrum) ** 2
    noise = power[:, times < (_PAD - 0.05 * SAMPLE_RATE) / SAMPLE_RATE].mean(axis=1) + 1e-14
    output, previous = np.empty_like(spectrum), np.zeros(len(noise))
    for index in range(spectrum.shape[1]):
        prior = 0.98 * previous + 0.02 * np.maximum(power[:, index] / noise - 1, 0)
        output[:, index] = np.maximum(prior / (1 + prior), 0.1) * spectrum[:, index]
        previous = np.abs(output[:, index]) ** 2 / noise
    return istft(output, fs=SAMPLE_RATE, nperseg=_FRAME, noverlap=_FRAME - hop)[1][: wave.size]


class NeuralDenoiser:
    """MetricGAN+，一个公开的神经降噪模型。它训练时见过 DEMAND 的车内噪声，降噪效果偏乐观。"""

    def __init__(self) -> None:
        import torch
        from speechbrain.inference.enhancement import SpectralMaskEnhancement
        from speechbrain.utils.fetching import LocalStrategy

        fetch(CABIN, log=lambda _text: None)
        folder = str(CABIN[0].path.parent)
        self._torch = torch
        self._model = SpectralMaskEnhancement.from_hparams(
            source=folder, savedir=folder, local_strategy=LocalStrategy.NO_LINK,
            run_opts={"device": "cuda:0" if torch.cuda.is_available() else "cpu"})

    def __call__(self, wave: np.ndarray) -> np.ndarray:
        batch = self._torch.from_numpy(np.ascontiguousarray(set_level(wave, TARGET_DBFS)))[None]
        with self._torch.inference_mode():
            return self._model.enhance_batch(batch, lengths=self._torch.ones(1)).squeeze().cpu().numpy()


class Cabin:
    def __init__(self, noise: np.ndarray, denoisers: dict, snr_db: float = SNR_DB) -> None:
        self.noise, self.denoisers, self.snr_db = noise, denoisers, snr_db

    def process(self, stage: Stage, speech: np.ndarray, seed: int) -> np.ndarray:
        """返回和 speech 等长的结果。同一个 seed 用同一段噪声，各条件之间只差处理方式。"""
        wave = np.pad(speech, _PAD).astype(np.float64)
        if stage.noisy:
            start = int(np.random.default_rng(seed).integers(self.noise.shape[1] - _CONTEXT - wave.size))
            block = self.noise[:, start: start + _CONTEXT + wave.size]
            single = block[0, _CONTEXT:]
            gain = 10 ** ((band_level(speech) - self.snr_db - band_level(single)) / 20)
            wave += gain * (beamform(block, _CONTEXT) if stage.array else single)
        if stage.highpass:
            wave = sosfilt(_HIGHPASS, wave)
        if stage.denoiser:
            wave = self.denoisers[stage.denoiser](wave.astype(np.float32))
        return set_level(np.asarray(wave[_PAD: _PAD + speech.size], dtype=np.float32), TARGET_DBFS)


def run(store: Store, snr_db: float = SNR_DB, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 (本人样本, 公开数据) 两张表。没有本人样本时第一张为空。"""
    cabin = Cabin(load_noise(), {"wiener": wiener, "neural": NeuralDenoiser()}, snr_db)
    judge = Judge(store)
    # 用 judge 已经加载的模型。再加载一份会占满显存，慢到跑不完
    limits, detectors = judge.limits, {name: model for name, model in judge.detectors.items() if name in ANTI_SPOOF}
    owner = judge.owner_voiceprint()
    mine = [(row.group, prepare(*read_audio(store.file(row))).wave)
            for group in "AB" for row in store.samples(group=group)] if owner is not None else []
    public = []
    for data, label in subset(log=log)[["flac", "label"]].itertuples(index=False):
        try:
            clip = prepare(*sf.read(io.BytesIO(data), dtype="float32"))
        except BadAudio:
            continue
        public.append((int(label) == 1, clip.wave[: int(COMMAND_S * SAMPLE_RATE)]))
    spoof = np.array([is_spoof for is_spoof, _ in public])

    own_rows, public_rows = [], []
    for stage in STAGES:
        waves = [cabin.process(stage, wave, index) for index, (_, wave) in enumerate(public)]
        for name, detector in detectors.items():
            risk = np.array([detector.risk(wave) for wave in waves])
            result = separation(risk[~spoof], risk[spoof])
            public_rows.append({
                "条件": stage.title, "模型": NAMES[name], "等错误率": result.eer, "区间下限": result.low,
                "区间上限": result.high, "误伤": float((risk[~spoof] >= limits.risk[name]).mean()),
                "漏判": float((risk[spoof] < limits.risk[name]).mean())})
        if mine:
            waves = [cabin.process(stage, wave, index) for index, (_, wave) in enumerate(mine)]
            clone = np.array([group == "B" for group, _ in mine])
            like = np.array([float(judge.encoder.embed(wave) @ owner) for wave in waves]) >= limits.speaker
            row = {"条件": stage.title, "真声过声纹": str(Rate(int((like & ~clone).sum()), int((~clone).sum()))),
                   "克隆过声纹": str(Rate(int((like & clone).sum()), int(clone.sum())))}
            for name, detector in detectors.items():
                bad = np.array([detector.risk(wave) for wave in waves]) >= limits.risk[name]
                row[f"{NAMES[name]} 拦下克隆"] = str(Rate(int((bad & like & clone).sum()), int((like & clone).sum())))
                row[f"{NAMES[name]} 误伤真声"] = str(Rate(int((bad & ~clone).sum()), int((~clone).sum())))
            own_rows.append(row)
        log(f"{stage.title} 测完")
    return pd.DataFrame(own_rows), pd.DataFrame(public_rows)
