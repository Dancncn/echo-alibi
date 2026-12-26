"""在 GPT-SoVITS 自己的环境里运行，由 echo_alibi.clone 调用，不要直接执行。

以 @@ 开头的行是给调用方看的 JSON，其余输出是 GPT-SoVITS 自己的日志。
"""

import json
import os
import sys
from pathlib import Path


def emit(**event):
    print("@@" + json.dumps(event, ensure_ascii=False), flush=True)


def main():
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    home, weights, output = Path(job["home"]), Path(job["weights"]), Path(job["output"])
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(home)
    sys.path[:0] = [str(home), str(home / "GPT_SoVITS")]
    sys.path.append(job["extra"])
    sys.argv = sys.argv[:1]  # TTS.py 会把最后一个参数当成界面语言
    os.environ["bert_path"] = str(home / "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large")

    # 下面三个模型默认写进 GPT-SoVITS 目录，这里改到本项目的 models/ 下
    from text.g2pw import onnx_api

    download = onnx_api.download_and_decompress
    g2pw = weights / "G2PWModel"
    if not g2pw.exists():
        emit(note="首次使用，正在下载中文多音字模型")

    def fetch_g2pw(_folder=None):
        path = download(str(g2pw))
        (weights / "G2PWModel_1.1.zip").unlink(missing_ok=True)
        return path

    onnx_api.download_and_decompress = fetch_g2pw

    import fast_langdetect
    import text.LangSegmenter  # noqa: F401  它会设置一次缓存目录，必须先导入再覆盖

    cache = weights / "fast_langdetect"
    cache.mkdir(parents=True, exist_ok=True)
    fast_langdetect.infer._default_detector = fast_langdetect.infer.LangDetector(
        fast_langdetect.infer.LangDetectConfig(cache_dir=cache))

    import sv

    sv.sv_path = str(weights / "sv/pretrained_eres2netv2w24s4ep4.ckpt")

    import soundfile as sf
    import torch
    import torchaudio
    from TTS_infer_pack.TTS import TTS, TTS_Config

    def load_wav(path, *_args, **_options):
        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), rate

    torchaudio.load = load_wav  # 新版 torchaudio 读文件要装 FFmpeg，参考音频只有 WAV，用不着

    emit(note="正在加载 GPT-SoVITS")
    engine = TTS(TTS_Config(job["config"]))
    seed = job["first_seed"]
    last_seed = seed + len(job["tasks"]) * 5 + 10
    for index, task in enumerate(job["tasks"]):
        reference, text = task["reference"], task["text"]
        low, high = 0.12 * len(text), 1 + 0.4 * len(text)  # 每个字 0.12–0.4 秒算正常语速，首尾多留 1 秒
        while True:
            seed += 1
            if seed > last_seed:
                raise RuntimeError("连续生成的语音时长都不正常，请换一条克隆参考")
            rate, wave = next(engine.run({
                "text": text + "。", "text_lang": "all_zh",
                "ref_audio_path": reference["audio"], "prompt_text": reference["text"], "prompt_lang": "all_zh",
                "text_split_method": "cut0", "batch_size": 1, "seed": seed, "parallel_infer": False,
            }))
            seconds = len(wave) / rate
            if low <= seconds <= high:
                break
            emit(note=f"“{text}”seed {seed} 生成了 {seconds:.1f} 秒，时长不正常，换一个重试")
        path = output / f"{seed}.wav"
        sf.write(str(path), wave, rate, subtype="PCM_16")
        emit(path=str(path), seed=seed, task=index)


if __name__ == "__main__":
    main()
