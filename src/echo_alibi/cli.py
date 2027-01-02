"""命令行入口。运行 echo-alibi --help 查看用法。"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .config import DATA, OUTPUTS, PHRASE, PHRASES
from .store import ENROLL, GROUPS, OWNER, REFERENCE, TRIAL, Store


def _progress(index: int, total: int, name: str) -> None:
    print(f"\r{index + 1}/{total}  {name}          ", end="" if index + 1 < total else "\n", flush=True)


def fetch(args) -> None:
    from . import models

    models.fetch(models.DETECTION + models.REFERENCE)
    if args.cloning:
        from .clone import install_extra

        models.fetch(models.CLONING)
        install_extra()


def verify(_args) -> None:
    from .cfad import verify as check

    table = check()
    print(table.set_index("模型").T.to_string(float_format=lambda value: f"{value:.4f}"))
    if (table["与公开分数最大差"] > 0.2).any():
        sys.exit("分数和公开结果对不上，先不要用这套环境做实验")
    print("分数和公开结果一致")


def bench(_args) -> None:
    from .cfad import bench as run

    table = run()
    print(table.to_string(index=False, float_format=lambda value: f"{value:.1%}"))


def cabin(args) -> None:
    from .cabin import run

    own, public = run(Store(args.data), args.snr)
    print(own.to_string(index=False) if len(own) else "没有本人样本，只测了公开数据")
    print()
    print(public.to_string(index=False, float_format=lambda value: f"{value:.1%}"))


def attacks(args) -> None:
    from .attacks import run

    run(OUTPUTS / "attacks", args.remasc)


def train(args) -> None:
    from . import models
    from .training import calibrate, car_acoustics, car_speech, clones, far_speech, phone_speech, pools, spoof_speech
    from .training.train import Plan, train as run

    models.fetch(models.TRAINING)
    for prepare in (car_speech.build, car_acoustics.build, spoof_speech.build, far_speech.build, phone_speech.build,
                    clones.build, pools.fetch_echofake):
        prepare(log=print)
    pools.build()
    if not args.prepare:
        calibrate.install(run(Plan(name=args.name, steps=args.steps)) / f"step{args.steps}.pt")


def train_lite(args) -> None:
    from .training.lite_train import Plan, train as run

    run(Plan(name=args.name, steps=args.steps, width=args.width, batch=args.batch, workers=args.workers,
             check_every=args.check_every, teacher=args.teacher, distill_weight=args.distill_weight))


def eval_lite(args) -> None:
    from .training.lite_train import evaluate

    evaluate(args.checkpoint, args.width, args.count, args.batch, args.workers)


def train_v2(args) -> None:
    from .training.v2_train import Plan, train as run

    run(Plan(name=args.name, steps=args.steps, width=args.width, batch=args.batch, workers=args.workers,
             check_every=args.check_every, teacher=args.teacher, logit_weight=args.logit_weight,
             feature_weight=args.feature_weight))


def eval_v2(args) -> None:
    from .training.v2_train import evaluate

    evaluate(args.checkpoint, args.width, args.count, args.batch, args.workers)


def train_quality(args) -> None:
    from .training.truncated_train import Plan, train as run

    run(Plan(name=args.name, steps=args.steps, layers=args.layers, batch=args.batch, workers=args.workers,
             check_every=args.check_every, teacher=args.teacher, distill_weight=args.distill_weight))


def train_v3(args) -> None:
    from .training.v3_train import Plan, train as run

    run(Plan(name=args.name, steps=args.steps, width=args.width, batch=args.batch, workers=args.workers,
             check_every=args.check_every, teacher=args.teacher))


def train_pretrained(args) -> None:
    from .training.pretrained_train import Plan, train as run

    run(Plan(name=args.name, steps=args.steps, layers=args.layers, train_last_layers=args.train_last_layers,
             batch=args.batch, workers=args.workers, check_every=args.check_every, teacher=args.teacher,
             distill_weight=args.distill_weight, start=args.start, learning_rate=args.learning_rate))


def train_compress(args) -> None:
    from .training.compress_train import Plan, train as run

    run(Plan(name=args.name, steps=args.steps, source_layers=args.source_layers, target_layers=args.target_layers,
             train_last_layers=args.train_last_layers, batch=args.batch, workers=args.workers,
             check_every=args.check_every, teacher=args.teacher, distill_weight=args.distill_weight))


def train_width(args) -> None:
    from .training.width_train import Plan, train as run

    run(Plan(name=args.name, steps=args.steps, width=args.width, layers=args.layers, preset=args.preset,
             train_last_layers=args.train_last_layers, batch=args.batch, workers=args.workers,
             check_every=args.check_every, teacher=args.teacher, learning_rate=args.learning_rate,
             logit_distill_weight=args.logit_distill_weight,
             feature_distill_weight=args.feature_distill_weight))


def trial(args) -> None:
    from .training.trial import run

    result, apart = run(Store(args.data), OUTPUTS / "trial")
    print(result.to_string(index=False))
    print("\n和拦截松紧无关的分数。等错误率越低越好，50% 等于瞎猜；AUC 满分是 1，0.5 等于瞎猜")
    print(apart.to_string(index=False, formatters={name: "{:.3f}".format if "AUC" in name else "{:.1%}".format
                                                   for name in apart.columns[3:]}))


def speed(args) -> None:
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # 必须在加载 torch 之前
    from .speed import run

    table, device = run(threads=args.threads)
    print(f"{device}\n耗时，毫秒：")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.0f}"))


def devices(_args) -> None:
    from .recorder import devices as listing

    for kind, label in (("input", "麦克风"), ("output", "扬声器")):
        print(label)
        for item in listing(kind):
            print(f"  {item.name}  {item.rate} Hz")


def add(args) -> None:
    from .audio import describe_import, prepare, read_audio

    store = Store(args.data)
    role = {"enroll": ENROLL, "ref": REFERENCE}.get(args.group, TRIAL)
    source = store.get(args.source) if args.source else None
    for path in args.files:
        wave, rate = read_audio(path)
        prepare(wave, rate)  # 不能用的音频在入库前就报错
        row = store.add(wave, rate, role, args.group if role == TRIAL else "", args.speaker, source,
                        args.text, describe_import(path))
        print(f"{row.sample_id}  ←  {path}")


def record(args) -> None:
    from .audio import prepare
    from .recorder import find, record as capture

    store = Store(args.data)
    role = {"enroll": ENROLL, "ref": REFERENCE}.get(args.group, TRIAL)
    input(f"准备好后按回车，听到提示再说：{args.text}")
    result = capture(args.seconds, find("input", args.mic), args.note, on_ready=lambda: print("请说"))
    prepare(result.wave, result.rate)
    row = store.add(result.wave, result.rate, role, args.group if role == TRIAL else "", args.speaker,
                    text=args.text, capture=result.condition)
    print(f"已保存 {row.sample_id}：{result.condition}")


def clone(args) -> None:
    from .clone import clone as generate

    generate(Store(args.data), args.count, args.phrases, _progress_done, replace=args.replace)


def _progress_done(done: int, total: int, name: str) -> None:
    print(f"{done}/{total}  {name}", flush=True)


def replay(args) -> None:
    from .audio import read_audio
    from .recorder import RecordError, find, replay as play
    from .store import REPLAY_AS

    store = Store(args.data)
    speaker, mic = find("output", args.speaker_device), find("input", args.mic)
    waiting = store.pending_replays()[: args.limit]
    print(f"用“{speaker.name}”播放、“{mic.name}”录音，共 {len(waiting)} 条")
    for row in waiting:
        try:
            result = play(*read_audio(store.file(row)), speaker, mic, args.note)
        except RecordError as exc:
            print(f"{row.sample_id} 跳过：{exc}")
            continue
        made = store.add(result.wave, result.rate, TRIAL, REPLAY_AS[row.group], row.speaker, row, row.text,
                         result.condition)
        print(f"{row.sample_id} → {made.sample_id}")


def score(args) -> None:
    from .evaluate import run
    from .judge import Judge

    store = Store(args.data)
    folder = run(store, Judge(store), args.tune, args.out, _progress)
    print(f"结果在 {folder}")


def app(args) -> None:
    from .app import launch

    launch(Store(args.data), args.port, not args.no_browser)


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="echo-alibi", description="声纹与语音防伪比对台")
    parser.add_argument("--data", type=Path, default=DATA, help="数据目录。换设备做新一轮实验时另指定一个")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, handler, text: str) -> argparse.ArgumentParser:
        item = commands.add_parser(name, help=text)
        item.set_defaults(handler=handler)
        return item

    command("fetch", fetch, "下载模型").add_argument("--cloning", action="store_true", help="同时下载 GPT-SoVITS 权重")
    command("verify", verify, "用 CFAD 公开分数核对本机推理")
    command("bench", bench, "用 CFAD 测播放链路每种变化的影响，不需要自己的录音")
    command("cabin", cabin, "测车内噪声、麦克风阵列和降噪对防伪的影响").add_argument(
        "--snr", type=float, default=10.0, help="单个麦克风上语音频段的信噪比，单位 dB")
    command("attacks", attacks, "用公开的真实录音，从头走完声纹和防伪两关，不出声").add_argument(
        "--remasc", help="只测车内场景：ReMASC 的下载链接（加引号），或 remasc.zip 的路径")
    item = command("train", train, "用公开数据微调防伪模型，再定阈值并装进工作台")
    item.add_argument("--prepare", action="store_true", help="只准备数据，不训练")
    item.add_argument("--steps", type=int, default=9000)
    item.add_argument("--name", default="robust", help="这一轮的名字，结果存在 models/train/runs 下")
    item = command("train-lite", train_lite, "训练端侧轻量双头模型")
    item.add_argument("--steps", type=int, default=1000)
    item.add_argument("--name", default="lite-smoke")
    item.add_argument("--width", type=int, default=192)
    item.add_argument("--batch", type=int, default=32)
    item.add_argument("--workers", type=int, default=6)
    item.add_argument("--check-every", type=int, default=200)
    item.add_argument("--teacher", default="", help="教师模型权重路径，用于分数蒸馏")
    item.add_argument("--distill-weight", type=float, default=0.25)
    item = command("train-quality", train_quality, "训练保留教师中间层的质量优先模型")
    item.add_argument("--steps", type=int, default=2000)
    item.add_argument("--name", default="xlsr8-quality")
    item.add_argument("--layers", type=int, default=8)
    item.add_argument("--batch", type=int, default=16)
    item.add_argument("--workers", type=int, default=6)
    item.add_argument("--check-every", type=int, default=250)
    item.add_argument("--teacher", default="models/train/runs/third/step6000.pt")
    item.add_argument("--distill-weight", type=float, default=0.15)
    item = command("train-pretrained", train_pretrained, "训练预训练 XLS-R 截断学生模型")
    item.add_argument("--steps", type=int, default=3000)
    item.add_argument("--name", default="xlsr16-head")
    item.add_argument("--layers", type=int, default=16)
    item.add_argument("--train-last-layers", type=int, default=4)
    item.add_argument("--batch", type=int, default=4)
    item.add_argument("--workers", type=int, default=6)
    item.add_argument("--check-every", type=int, default=250)
    item.add_argument("--teacher", default="models/train/runs/third/step6000.pt")
    item.add_argument("--distill-weight", type=float, default=0.10)
    item.add_argument("--start", default="")
    item.add_argument("--learning-rate", type=float, default=1e-4)
    item.add_argument("--condition", default="random", choices=["random", "clean", "noisy"])
    item = command("train-compress", train_compress, "压缩质量学生模型")
    item.add_argument("--steps", type=int, default=1500)
    item.add_argument("--name", default="xlsr8-compress")
    item.add_argument("--source-layers", type=int, default=16)
    item.add_argument("--target-layers", type=int, default=8)
    item.add_argument("--train-last-layers", type=int, default=4)
    item.add_argument("--batch", type=int, default=2)
    item.add_argument("--workers", type=int, default=6)
    item.add_argument("--check-every", type=int, default=250)
    item.add_argument("--teacher", default="models/train/pretrained_runs/xlsr16-noise-finetune/step2000.pt")
    item.add_argument("--distill-weight", type=float, default=0.15)
    item = command("train-width", train_width, "训练同时压缩层数和隐藏宽度的质量学生")
    item.add_argument("--steps", type=int, default=2000)
    item.add_argument("--name", default="base12x768-quality")
    item.add_argument("--width", type=int, default=768)
    item.add_argument("--layers", type=int, default=12)
    item.add_argument("--preset", choices=["wav2vec2_base", "xlsr_prefix"], default="wav2vec2_base",
                      help="wav2vec2-base 预训练编码器，或裁剪 XLS-R 通道")
    item.add_argument("--train-last-layers", type=int, default=0,
                      help="0 为全量微调；非 0 时只训练末端 Transformer 层")
    item.add_argument("--batch", type=int, default=2)
    item.add_argument("--workers", type=int, default=6)
    item.add_argument("--check-every", type=int, default=250)
    item.add_argument("--teacher", default="models/train/pretrained_runs/xlsr16-noise-finetune/step2000.pt")
    item.add_argument("--learning-rate", type=float, default=1e-5)
    item.add_argument("--logit-distill-weight", type=float, default=0.15)
    item.add_argument("--feature-distill-weight", type=float, default=0.05)
    item = command("train-v3", train_v3, "训练合成和回放任务分支学生模型")
    item.add_argument("--steps", type=int, default=3000)
    item.add_argument("--name", default="standard-v3")
    item.add_argument("--width", type=int, default=512)
    item.add_argument("--batch", type=int, default=8)
    item.add_argument("--workers", type=int, default=6)
    item.add_argument("--check-every", type=int, default=250)
    item.add_argument("--teacher", default="models/train/runs/third/step6000.pt")
    item = command("train-v2", train_v2, "训练波形和频谱双分支 Standard v2")
    item.add_argument("--steps", type=int, default=1000)
    item.add_argument("--name", default="standard-v2-smoke")
    item.add_argument("--width", type=int, default=320)
    item.add_argument("--batch", type=int, default=16)
    item.add_argument("--workers", type=int, default=6)
    item.add_argument("--check-every", type=int, default=200)
    item.add_argument("--teacher", default="models/train/runs/third/step6000.pt")
    item.add_argument("--logit-weight", type=float, default=0.35)
    item.add_argument("--feature-weight", type=float, default=0.35)
    item = command("eval-v2", eval_v2, "评估 Standard v2")
    item.add_argument("checkpoint", type=Path)
    item.add_argument("--width", type=int, default=320)
    item.add_argument("--count", type=int, default=40)
    item.add_argument("--batch", type=int, default=16)
    item.add_argument("--workers", type=int, default=6)
    item = command("eval-lite", eval_lite, "用更大的验证集评估端侧轻量模型")
    item.add_argument("checkpoint", type=Path)
    item.add_argument("--width", type=int, default=192)
    item.add_argument("--count", type=int, default=40)
    item.add_argument("--batch", type=int, default=32)
    item.add_argument("--workers", type=int, default=6)
    command("trial", trial, "在没参与训练的语音上，比较改造前后的防伪效果")
    item = command("speed", speed, "量一次判断要花多久、占多少显存")
    item.add_argument("--cpu", action="store_true", help="不用显卡")
    item.add_argument("--threads", type=int, default=0, help="处理器线程数，默认由 PyTorch 决定")
    command("devices", devices, "列出麦克风和扬声器")

    groups = ["enroll", "ref", *GROUPS]
    item = command("add", add, "导入已有音频")
    item.add_argument("group", choices=groups)
    item.add_argument("files", nargs="+", type=Path)
    item.add_argument("--speaker", default=OWNER)
    item.add_argument("--source", help="C、D 组必填：重录的是哪条原件，例如 A_003")
    item.add_argument("--text", default=PHRASE, help="录音里说的话。克隆参考必须和实际内容一致")

    item = command("record", record, "录一条")
    item.add_argument("group", choices=["enroll", "ref", "A", "E", "F"])
    item.add_argument("--seconds", type=float, default=3.0)
    item.add_argument("--mic")
    item.add_argument("--speaker", default=OWNER)
    item.add_argument("--text", default=PHRASE)
    item.add_argument("--note", default="", help="采集条件，例如 距离 50 厘米，音量 40")

    item = command("clone", clone, "用 GPT-SoVITS 生成 B 组")
    item.add_argument("--count", type=int, default=15, help="每句生成几条")
    item.add_argument("--phrases", nargs="+", default=list(PHRASES), help="默认是内置的全部口令")
    item.add_argument("--replace", action="store_true", help="生成后把原来的 B 和对应的 D 移到回收站")

    item = command("replay", replay, "用扬声器播放 A、B 并重录成 C、D")
    item.add_argument("--speaker-device")
    item.add_argument("--mic")
    item.add_argument("--limit", type=int)
    item.add_argument("--note", default="")

    item = command("score", score, "批量打分，导出 CSV 和图")
    item.add_argument("--tune", action="store_true", help="先用调阈值样本重新定阈值")
    item.add_argument("--out", type=Path)

    item = command("app", app, "打开网页工作台")
    item.add_argument("--port", type=int, default=7860)
    item.add_argument("--no-browser", action="store_true")

    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (ValueError, KeyError, RuntimeError, FileNotFoundError) as exc:
        sys.exit(f"没有完成：{exc.args[0] if exc.args else exc}")
