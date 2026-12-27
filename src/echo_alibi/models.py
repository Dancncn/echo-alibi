"""模型文件清单：来源、固定版本、校验值，以及下载。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from .config import MODELS


@dataclass(frozen=True)
class ModelFile:
    model: str
    repo: str
    revision: str
    filename: str
    local: str
    sha256: str | None = None
    repo_type: str = "model"

    @property
    def path(self) -> Path:
        return MODELS / self.local


_AASIST = ("SpeechAntiSpoofingBenchmarks/AASIST", "7953a1ef6af1e077b8744a26709a4c39572cae5c")
_SPECTRA = ("lab260/Spectra-AASIST", "2961936f66a873e015ad10e082d561b4ae470ca5")
_SLS = ("SpeechAntiSpoofingBenchmarks/XLSR-SLS", "c2b3c7a3f9419a071a47d2b1f8a12ea1e9b1e59b")
_ECAPA = ("speechbrain/spkrec-ecapa-voxceleb", "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286")
_CFAD = ("SpeechAntiSpoofingBenchmarks/CFAD", "e2c346baea6525be7051c51f1243dd3660a4c87e")
_GSV = ("lj1995/GPT-SoVITS", "8f8857563c040d542de108a2c18b0425abd6c9c5")
_CFAD_SCORES = ".eval_results/SpeechAntiSpoofingBenchmarks/CFAD/scores.txt"

DETECTION: tuple[ModelFile, ...] = (
    ModelFile("spectra-aasist", *_SPECTRA, "spectra-aasist.onnx", "spectra-aasist/spectra-aasist.onnx",
              "85b217c72cf2ff1fc820827fa65e3dc49891fba49746931b06f1a5ad8a336a9b"),
    ModelFile("aasist", *_AASIST, "aasist.onnx", "aasist/aasist.onnx",
              "130e536266b7c537f9a13029e1612a9f392fd1cc827783683b6d1c062a3db5e1"),
    ModelFile("xlsr-sls", *_SLS, "xlsr-sls.onnx", "xlsr-sls/xlsr-sls.onnx",
              "0aa36298a1a893bfb58a8d721dd30d046157f559da1165f95d2a0b69988c1bbd"),
    *(
        ModelFile("ecapa", *_ECAPA, name, f"ecapa/{name}")
        for name in ("hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt",
                     "classifier.ckpt", "label_encoder.txt")
    ),
)

# 微调的起点：和上面的 Spectra-AASIST 是同一个模型，PyTorch 格式
TRAINING: tuple[ModelFile, ...] = (
    ModelFile("spectra-torch", *_SPECTRA, "model.safetensors", "candidates/spectra-torch/model.safetensors",
              "2e2727a7397f78d28b0a2a2b8ee031ff08143b9c431ea7f06fc29a808b0180db"),
)

# 用来核对推理代码的公开分数和标签
REFERENCE: tuple[ModelFile, ...] = (
    ModelFile("reference", *_SPECTRA, _CFAD_SCORES, "reference/cfad_scores_spectra-aasist.txt"),
    ModelFile("reference", *_AASIST, _CFAD_SCORES, "reference/cfad_scores_aasist.txt"),
    ModelFile("reference", *_SLS, _CFAD_SCORES, "reference/cfad_scores_xlsr-sls.txt"),
    ModelFile("reference", *_CFAD, "data/labels.parquet", "reference/cfad_labels.parquet",
              repo_type="dataset"),
)

# 生成 B 组用；放在本项目里，不改动 GPT-SoVITS 目录
CLONING: tuple[ModelFile, ...] = tuple(
    ModelFile("gpt-sovits", *_GSV, name, f"gpt-sovits/{name}")
    for name in ("s1v3.ckpt", "v2Pro/s2Gv2ProPlus.pth", "sv/pretrained_eres2netv2w24s4ep4.ckpt")
)

# 车内实验用的降噪模型
CABIN: tuple[ModelFile, ...] = tuple(
    ModelFile("metricgan", "speechbrain/metricgan-plus-voicebank", "a196ce26b3bdace6fa1d819017584bdbcce462a8",
              name, f"cabin/metricgan/{name}")
    for name in ("hyperparams.yaml", "enhance_model.ckpt")
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def missing(files: tuple[ModelFile, ...]) -> list[ModelFile]:
    return [item for item in files if not item.path.is_file()]


def fetch(files: tuple[ModelFile, ...], log=print) -> None:
    """下载缺少的文件。已有的跳过；校验不一致时删除坏文件并报错。"""
    from huggingface_hub import hf_hub_download

    for item in files:
        if item.path.is_file():
            log(f"已有  {item.local}")
            continue
        log(f"下载  {item.repo}/{item.filename}")
        cached = hf_hub_download(item.repo, item.filename, revision=item.revision,
                                 repo_type=item.repo_type, local_dir=MODELS / "_download" / item.model)
        if item.sha256 and file_sha256(Path(cached)) != item.sha256:
            Path(cached).unlink()
            raise RuntimeError(f"{item.local} 校验失败，已删除，请重新下载")
        item.path.parent.mkdir(parents=True, exist_ok=True)
        Path(cached).replace(item.path)
        log(f"完成  {item.local}  {item.path.stat().st_size / 1e6:.1f} MB")
