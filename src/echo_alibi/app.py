"""网页工作台。只在本机运行，录音由后端直接读声卡，不经过浏览器。"""

from __future__ import annotations

import html
import json
import threading
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from . import dashboard
from .audio import BadAudio, describe_import, prepare, read_audio
from .clone import CloneError, clone
from .config import OUTPUTS, PHRASE, PHRASES
from .evaluate import run
from .judge import ADVICE, BLOCK, CONFIRM, PASS, Judge, Verdict
from .recorder import (Microphone, RecordError, describe, devices, find, refresh_devices, replay)
from .scorers import GATES, NAMES, RISK_RANGE
from .store import ENROLL, GROUPS, OWNER, REFERENCE, REPLAY_AS, TRIAL, Sample, Store

TRY = "试一下（不保存）"
KINDS = {
    TRY: (None, ""),
    "注册本人声纹": (ENROLL, ""),
    "克隆参考": (REFERENCE, ""),
    **{f"{group} {GROUPS[group]}": (TRIAL, group) for group in "AEF"},
}
PROMPTS = {
    "注册本人声纹": ("打开后备厢。我要把行李放进去，麻烦快一点。", 5),
    "克隆参考": ("今天下午我把车停在地下二层，等会儿下楼，记得提醒我拿后座上的文件。", 9),
}
# 定阈值会用掉三分之一。60 条剩 40 条，全对时才够仪表盘给出“做到了”
TARGETS = {ENROLL: 3, REFERENCE: 1, "A": 60, "B": 60, "C": 60, "D": 60, "E": 60, "F": 30}
SCALES = {"similarity": (-0.2, 1.0), **RISK_RANGE}

CSS = """
.verdict {border:1px solid var(--border-color-primary); border-radius:10px; padding:18px 20px}
.verdict h2 {margin:0; font-size:1.7rem}
.verdict .why {margin:2px 0 14px; color:var(--neutral-500)}
.verdict.pass h2 {color:#1f8a5b} .verdict.confirm h2 {color:#a87f0f} .verdict.block h2 {color:#c2571a} .verdict.unsure h2 {color:#7a7f87}
.meter {display:grid; grid-template-columns:11em 1fr 11em; gap:12px; align-items:center; margin:9px 0}
.meter .track {position:relative; height:8px; border-radius:4px; background:var(--border-color-primary)}
.meter .fill {position:absolute; inset:0 auto 0 0; border-radius:4px; background:#2f6b9a}
.meter .fill.bad {background:#d9722e}
.meter .limit {position:absolute; top:-5px; bottom:-5px; width:2px; background:var(--body-text-color)}
.meter .number {font-variant-numeric:tabular-nums}
.muted {color:var(--neutral-500)}
.counts {display:flex; flex-wrap:wrap; gap:8px}
.counts span {border:1px solid var(--border-color-primary); border-radius:8px; padding:5px 11px}
.counts .done {border-color:#1f8a5b}
.status {min-height:3.2em; font-size:1.25rem}
"""


def _meter(label: str, value: float | None, limit: float, scale: str, high_is_bad: bool, digits: int) -> str:
    if value is None:
        return f'<div class="meter"><div>{label}</div><div class="track"></div><div class="muted">没有分数</div></div>'
    low, high = SCALES[scale]
    share = lambda number: 100 * float(np.clip((number - low) / (high - low), 0, 1))  # noqa: E731
    bad = value >= limit if high_is_bad else value < limit
    return (f'<div class="meter"><div>{label}</div><div class="track">'
            f'<div class="fill{" bad" if bad else ""}" style="width:{share(value):.1f}%"></div>'
            f'<div class="limit" style="left:{share(limit):.1f}%"></div></div>'
            f'<div class="number">{value:.{digits}f} <span class="muted">阈值 {limit:.{digits}f}</span></div></div>')


def render(verdict: Verdict, judge: Judge, title: str = "") -> str:
    limits = judge.limits
    look = {PASS: "pass", CONFIRM: "confirm", BLOCK: "block"}.get(verdict.decision, "unsure")
    rows = [_meter("声纹相似度", verdict.similarity, limits.speaker, "similarity", False, 2)]
    for name in judge.detectors:
        label = f"{NAMES[name]} 风险" + ("" if name in GATES else "（对照）")
        rows.append(_meter(label, verdict.risk.get(name), limits.risk[name], name, True, 1))
    facts = [title] if title else []
    if verdict.clip:
        facts.append(f"有效语音 {verdict.clip.voiced_s:.1f} 秒")
        if verdict.clip.snr_db is not None:
            facts.append(f"信噪比 {verdict.clip.snr_db:.0f} dB")
    if verdict.ms:
        facts.append(f"推理 {sum(verdict.ms.values()):.0f} 毫秒")
    if verdict.detail:
        facts.append(verdict.detail)
    why = "。".join(filter(None, (verdict.reason, ADVICE.get(verdict.decision))))
    return (f'<div class="verdict {look}"><h2>{verdict.decision}</h2>'
            f'<div class="why">{html.escape(why)}</div>{"".join(rows)}'
            f'<div class="muted">{html.escape("　".join(facts))}</div></div>')


def counts(store: Store, judge: Judge) -> str:
    rows, limits = store.samples(), judge.limits
    cells = []
    for key, target in TARGETS.items():
        have = sum((row.group or row.role) == key for row in rows)
        name = f"{key} {GROUPS[key]}" if key in GROUPS else key
        cells.append(f'<span class="{"done" if have >= target else ""}">{name} {have}/{target}</span>')
    lines = "　".join(f"{NAMES[name]}阈值 {limits.risk[name]:.1f}" for name in GATES)
    return (f'<div class="counts">{"".join(cells)}</div><p class="muted">声纹阈值 {limits.speaker:.2f}'
            f'（{limits.speaker_origin}）　{lines}（{limits.risk_origin}）</p>')


def sample_table(store: Store) -> pd.DataFrame:
    return pd.DataFrame(
        [[row.sample_id, row.role if row.role != TRIAL else f"{row.group} {GROUPS[row.group]}", row.text, row.speaker,
          row.split, row.created_at.replace("T", " "), row.capture] for row in reversed(store.samples())],
        columns=["编号", "用途", "内容", "说话人", "分组", "时间", "采集条件"])


def _suggest_speaker(names: list[str], microphone: str | None) -> str | None:
    """优先选和麦克风不是同一台设备的扬声器，避免设备自带的回声消除把重录声音消掉。"""
    hardware = microphone.partition("(")[2] if microphone else ""
    return next((name for name in names if not hardware or name.partition("(")[2] != hardware),
                names[0] if names else None)


def _keep(store: Store, kind: str, person: str, wave, rate: int, text: str, capture: str) -> Sample | None:
    """检查音频并入库；“试一下”只检查不保存。"""
    role, group = KINDS[kind]
    clip = prepare(wave, rate)
    if role == REFERENCE and clip.voiced_s > 10:
        raise BadAudio(f"克隆参考最长 10 秒，这条是 {clip.voiced_s:.1f} 秒")
    if role is None:
        return None
    return store.add(wave, rate, role, group, person.strip() if group == "F" else OWNER, text=text, capture=capture)


def _clean(phrases: list[str] | None) -> list[str]:
    """去掉空白、句末标点和重复，避免“打开车窗”和“打开车窗。”被当成两句。"""
    return list(dict.fromkeys(filter(None, (text.strip(" 　。！!，,.") for text in phrases or []))))


def _lines(kind: str, phrases: list[str] | None) -> list[str]:
    """这一轮要说的话。注册和克隆参考念固定的句子，其余按选中的口令轮流。"""
    return [PROMPTS[kind][0]] if kind in PROMPTS else _clean(phrases)


def _prompt(kind: str, phrases: list[str] | None) -> str:
    lines = _lines(kind, phrases)
    if not lines:
        return "先选一句口令"
    return ("轮流说：" if len(lines) > 1 else "请说：") + "、".join(f"**{line}**" for line in lines)


def _phrase_picker(store: Store, info: str | None = None) -> gr.Dropdown:
    known = [*PHRASES, *(row.text for row in store.samples(TRIAL))]
    return gr.Dropdown(list(dict.fromkeys(known)), value=[PHRASE], multiselect=True, allow_custom_value=True,
                       label="口令", info=info)


def build(store: Store, judge: Judge) -> gr.Blocks:
    stop = threading.Event()
    speakers = [item.name for item in devices("output")]
    microphones = [item.name for item in devices("input")]
    microphone_default = microphones[0] if microphones else None

    def check_person(kind: str, person: str) -> None:
        if KINDS[kind][1] == "F" and not person.strip():
            raise gr.Error("先填说话人代号，例如 F1")

    def on_kind(kind: str, phrases):
        return (_prompt(kind, phrases), PROMPTS.get(kind, ("", 3))[1], gr.update(visible=KINDS[kind][1] == "F"),
                gr.update(visible=kind not in PROMPTS))

    def on_record(kind, phrases, person, seconds, repeat, microphone, note):
        check_person(kind, person)
        lines = _lines(kind, phrases)
        if not lines:
            raise gr.Error("先选一句口令")
        stop.clear()
        script, saved = lines * int(repeat), 0
        for index, text in enumerate(script):
            # 轮流说几句时多留一拍，好看清下一句是什么
            for left in (3, 2, 1) if index == 0 else (2, 1) if len(lines) > 1 else (1,):
                yield f"准备，{left}　　下一句：**{text}**", gr.skip(), gr.skip(), gr.skip()
                time.sleep(0.7)
            if stop.is_set():
                break
            order = f"第 {index + 1}/{len(script)} 条，" if len(script) > 1 else ""
            try:
                with Microphone(find("input", microphone)) as source:
                    yield f"🔴 {order}请说：**{text}**", gr.skip(), gr.skip(), gr.skip()
                    wave = source.take(seconds)
                    if source.overflowed:
                        raise RecordError("录音时有数据丢失，请重录")
                    rate, capture = source.device.rate, describe(source, note=note)
                row = _keep(store, kind, person, wave, rate, text, capture)
            except (RecordError, BadAudio) as exc:
                yield f"{order}没有保存：{exc}", gr.skip(), gr.skip(), gr.skip()
                time.sleep(1.5)
                continue
            saved += row is not None
            verdict = judge.score(wave, rate)
            message = f"已保存 {row.sample_id}" if row else "录好了，没有保存"
            pcm = (np.clip(wave, -1, 1) * 32767).astype(np.int16)
            yield message, (rate, pcm), render(verdict, judge, row.sample_id if row else ""), counts(store, judge)
        if len(script) > 1:
            yield f"录完了，保存了 {saved} 条", gr.skip(), gr.skip(), counts(store, judge)

    def on_import(kind, phrases, spoken, person, files):
        check_person(kind, person)
        if not files:
            raise gr.Error("先选择音频文件")
        if kind in PROMPTS:
            text = spoken.strip()
            if KINDS[kind][0] == REFERENCE and not text:
                raise gr.Error("填上录音里说的话，要和录音一字不差，克隆时要用")
        else:
            lines = _lines(kind, phrases)
            if len(lines) != 1:
                raise gr.Error("一次只能导入同一句口令，请只选一句")
            text = lines[0]
        notes, panel = [], gr.skip()
        for path in files:
            name = Path(path).name
            try:
                wave, rate = read_audio(path)
                row = _keep(store, kind, person, wave, rate, text, describe_import(path))
            except BadAudio as exc:
                notes.append(f"{name} 没有导入：{exc}")
                continue
            notes.append(f"{name} → {row.sample_id if row else '没有保存'}")
            if row and row.role == REFERENCE and prepare(wave, rate).voiced_s < 3:
                notes.append("这条参考不到 3 秒。克隆时会和其他短参考拼在一起；只有一条就重复凑够，像不像会打折扣")
            panel = render(judge.score(wave, rate), judge, name)
        return "\n\n".join(notes), panel, counts(store, judge)

    def on_clone(count, phrases, replace, progress=gr.Progress()):
        lines = _clean(phrases)
        if not lines:
            raise gr.Error("先选一句口令")
        progress(0, desc="正在启动 GPT-SoVITS")
        try:
            made = clone(store, int(count), lines, lambda done, total, name: progress((done, total), desc=name),
                         lambda text: progress(0, desc=text), replace)
        except (CloneError, BadAudio) as exc:
            raise gr.Error(str(exc), duration=None) from exc
        return f"生成了 {len(made)} 条：{made[0].sample_id} 到 {made[-1].sample_id}", counts(store, judge)

    def on_replay_test(speaker, microphone, note):
        rows = [row for row in store.samples(TRIAL) if row.group in REPLAY_AS]
        if not rows:
            raise gr.Error("先录 A 或生成 B，才有东西可以播放")
        try:
            result = replay(*read_audio(store.file(rows[0])), find("output", speaker), find("input", microphone), note)
        except RecordError as exc:
            raise gr.Error(str(exc)) from exc
        clip = prepare(result.wave, result.rate)
        quality = f"信噪比 {clip.snr_db:.0f} dB" if clip.snr_db is not None else "信噪比测不出"
        advice = "可以开始" if clip.snr_db and clip.snr_db >= 15 else "建议调高音箱音量或靠近麦克风"
        pcm = (np.clip(result.wave, -1, 1) * 32767).astype(np.int16)
        return f"试播了 {rows[0].sample_id}，{quality}，{advice}", (result.rate, pcm)

    def on_replay(speaker, microphone, note):
        stop.clear()
        waiting = store.pending_replays()
        if not waiting:
            raise gr.Error("没有需要重录的样本：A、B 都已经有重录版本，或者还没有 A、B")
        lines: list[str] = []
        for index, row in enumerate(waiting):
            if stop.is_set():
                lines.append("已停止，下次会从没录的继续")
                break
            yield f"正在播放 {row.sample_id}（{index + 1}/{len(waiting)}），请保持安静", "\n".join(lines), gr.skip()
            try:
                result = replay(*read_audio(store.file(row)), find("output", speaker), find("input", microphone), note)
                made = store.add(result.wave, result.rate, TRIAL, REPLAY_AS[row.group], row.speaker, row, row.text,
                                 result.condition)
                lines.append(f"{row.sample_id} → {made.sample_id}")
            except (RecordError, BadAudio) as exc:
                lines.append(f"{row.sample_id} 跳过：{exc}")
        yield "重录结束", "\n".join(lines), counts(store, judge)

    def on_select(event: gr.SelectData):
        sample_id = event.row_value[0]
        sample = store.get(sample_id)
        return sample_id, str(store.file(sample)), render(judge.score_sample(sample), judge, sample_id)

    def on_remove(sample_id):
        if not sample_id:
            raise gr.Error("先在表里点一条样本")
        gone = store.remove(sample_id)
        gr.Info(f"已移到 {store.trash}：{'、'.join(gone)}")
        return "", None, "", sample_table(store), counts(store, judge)

    def on_evaluate(retune, progress=gr.Progress()):
        try:
            folder = run(store, judge, retune, progress=lambda index, total, name: progress((index, total), desc=name))
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        summary = pd.read_csv(folder / "summary.csv")
        done = summary["status"] == "已测"
        percent = lambda column: summary[column].map("{:.0%}".format).where(summary[column].notna(), "")  # noqa: E731
        table = pd.DataFrame({
            "比较": summary["comparison"], "模型": summary["model"].map(NAMES),
            "真人/对照": summary["negative_group"] + " " + summary["n_negative"].astype(str) + " 条",
            "合成/回放": summary["positive_group"] + " " + summary["n_positive"].astype(str) + " 条",
            "等错误率": percent("eer").where(~done, percent("eer") + "（" + percent("eer_low") + "–" + percent("eer_high") + "）").where(done, "待测"),
            "误报": percent("false_alarm"), "漏报": percent("miss"), "回答什么问题": summary["question"],
        })
        notes = json.loads((folder / "run.json").read_text(encoding="utf-8"))["threshold_notes"]
        files = [str(folder / name) for name in ("figure.png", "figure.svg", "scores.csv", "summary.csv", "phrases.csv", "run.json")]
        return "\n\n".join([f"结果保存在 {folder}", *notes]), str(folder / "figure.png"), table, files, counts(store, judge)

    def on_refresh():
        refresh_devices()
        outputs, inputs = ([item.name for item in devices(kind)] for kind in ("output", "input"))
        chosen = inputs[0] if inputs else None
        return gr.update(choices=outputs, value=_suggest_speaker(outputs, chosen)), gr.update(choices=inputs, value=chosen)

    with gr.Blocks(title="echo-alibi", analytics_enabled=False, fill_width=True) as page:
        gr.Markdown("# echo-alibi\n同一句口令，声纹认得出是谁，防伪认得出真假吗。结果只是模拟授权，不连接车辆。")
        overview = gr.HTML(counts(store, judge))

        with gr.Tab("仪表盘") as dashboard_tab:
            board = gr.HTML('<p class="muted">正在加载模型并计算，第一次大约要十几秒</p>')

        with gr.Tab("录音比对"):
            with gr.Row(equal_height=True):
                microphone = gr.Dropdown(microphones, value=microphone_default,
                                         label="麦克风（全程不要换）", scale=4)
                note = gr.Textbox(label="采集条件", placeholder="例如 距离 50 厘米，音箱音量 40，书房", scale=5)
                refresh = gr.Button("刷新设备", scale=1)
            with gr.Row():
                with gr.Column(scale=5):
                    kind = gr.Radio(list(KINDS), value=TRY, label="这条录音用来做什么")
                    phrases = _phrase_picker(store, "选多句会轮流录。想加新口令，直接输入后按回车")
                    person = gr.Textbox(label="说话人代号", placeholder="例如 F1，不用写真名", visible=False)
                    prompt = gr.Markdown(_prompt(TRY, [PHRASE]))
                    with gr.Row():
                        seconds = gr.Slider(2, 10, value=3, step=0.5, label="每条录几秒")
                        repeat = gr.Slider(1, 25, value=1, step=1, label="每句录几条")
                    with gr.Row():
                        record_button = gr.Button("开始录音", variant="primary", size="lg", scale=3)
                        record_stop = gr.Button("停止", size="lg", scale=1)
                    status = gr.Markdown(elem_classes="status")
                    with gr.Accordion("导入已有音频", open=False):
                        files = gr.File(file_count="multiple", file_types=["audio"], label="音频文件")
                        spoken = gr.Textbox(label="录音里说的话", placeholder="只有导入“克隆参考”时必填")
                        import_button = gr.Button("导入并比对")
                with gr.Column(scale=6):
                    result = gr.HTML('<div class="verdict unsure"><h2>等待录音</h2><div class="why">'
                                     '第一次用，先录 3 条“注册本人声纹”</div></div>')
                    player = gr.Audio(label="刚才的录音", interactive=False, format="wav")

        with gr.Tab("克隆与重录"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### 生成 B 组\n用“克隆参考”录音让 GPT-SoVITS 说同样的口令。只克隆本人授权的声音。")
                    clone_phrases = _phrase_picker(store)
                    clone_count = gr.Slider(1, 60, value=15, step=1, label="每句生成几条")
                    clone_replace = gr.Checkbox(label="生成后，把这几句原来的 B 和对应的 D 移到回收站（换了克隆参考时勾选）")
                    clone_button = gr.Button("生成克隆语音", variant="primary")
                    clone_status = gr.Markdown()
                with gr.Column():
                    gr.Markdown("### 重录 C、D 组\n逐条播放 A、B 并录回来，**会出声**。A、B 交替播放，响度统一。"
                                "麦克风和采集条件沿用“录音比对”页的选择。")
                    speaker = gr.Dropdown(speakers, value=_suggest_speaker(speakers, microphone_default),
                                          label="扬声器（不要选和麦克风同一台设备）")
                    with gr.Row():
                        test_button = gr.Button("试播一条")
                        replay_button = gr.Button("开始重录", variant="primary")
                        replay_stop = gr.Button("停止")
                    replay_status = gr.Markdown(elem_classes="status")
                    replay_audio = gr.Audio(label="试播录回来的声音", interactive=False, format="wav")
                    replay_log = gr.Textbox(label="记录", lines=8, interactive=False)

        with gr.Tab("样本") as samples_tab:
            chosen = gr.State("")
            with gr.Row():
                table = gr.Dataframe(sample_table(store), interactive=False, show_search="filter", max_height=520,
                                     label="点一行试听并查看分数")
                with gr.Column():
                    sample_player = gr.Audio(label="试听", interactive=False)
                    sample_result = gr.HTML()
                    remove_button = gr.Button("移到回收站")

        with gr.Tab("评测与出图"):
            with gr.Row():
                retune = gr.Checkbox(value=True, label="先用“调阈值”样本重新定阈值")
                evaluate_button = gr.Button("运行批量评测", variant="primary")
            evaluate_status = gr.Markdown()
            figure = gr.Image(show_label=False, interactive=False, format="png")
            summary_table = gr.Dataframe(interactive=False, wrap=True, label="各项比较")
            downloads = gr.File(label="下载", interactive=False, file_count="multiple")

        audio_line = {"concurrency_id": "sound-card", "concurrency_limit": 1}
        refresh.click(on_refresh, None, [speaker, microphone], **audio_line)
        kind.change(on_kind, [kind, phrases], [prompt, seconds, person, phrases], show_progress="hidden")
        phrases.change(_prompt, [kind, phrases], prompt, show_progress="hidden")
        record_button.click(on_record, [kind, phrases, person, seconds, repeat, microphone, note],
                            [status, player, result, overview], show_progress="hidden", **audio_line)
        record_stop.click(stop.set, queue=False)
        import_button.click(on_import, [kind, phrases, spoken, person, files], [status, result, overview])
        clone_button.click(on_clone, [clone_count, clone_phrases, clone_replace], [clone_status, overview], concurrency_limit=1)
        test_button.click(on_replay_test, [speaker, microphone, note], [replay_status, replay_audio], **audio_line)
        replay_button.click(on_replay, [speaker, microphone, note], [replay_status, replay_log, overview],
                            show_progress="hidden", **audio_line)
        replay_stop.click(stop.set, queue=False)
        samples_tab.select(lambda: sample_table(store), None, table, show_progress="hidden")
        table.select(on_select, None, [chosen, sample_player, sample_result])
        remove_button.click(on_remove, chosen, [chosen, sample_player, sample_result, table, overview])
        evaluate_button.click(on_evaluate, retune, [evaluate_status, figure, summary_table, downloads, overview],
                              concurrency_limit=1)
        for event in (page.load, dashboard_tab.select):
            event(lambda: (dashboard.render(store, judge), counts(store, judge)), None, [board, overview],
                  show_progress="minimal", concurrency_id="dashboard", concurrency_limit=1)
    return page


def launch(store: Store, port: int = 7860, open_browser: bool = True) -> None:
    judge = Judge(store)
    threading.Thread(target=judge.warm_up, daemon=True).start()
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    store.root.mkdir(parents=True, exist_ok=True)
    build(store, judge).queue().launch(
        server_name="127.0.0.1", server_port=port, inbrowser=open_browser, share=False, show_error=True,
        allowed_paths=[str(OUTPUTS), str(store.root)], theme=gr.themes.Default(), css=CSS + dashboard.CSS)
