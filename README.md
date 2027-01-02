# echo-alibi

面向车载语音控制的声音克隆防伪研究平台。

![仪表盘](docs/images/dashboard.png)

## 1. 项目介绍

### 背景与痛点

车载语音控制通常依靠声纹确认说话人身份，但声纹只判断“是否像本人”，不判断声音真伪，由此带来三个问题：

- **声纹无法识别克隆语音。** 本项目用本人数秒录音生成 60 条克隆语音，全部通过了声纹验证。
- **现有防伪模型难以适应真实环境。** 公开防伪模型对克隆文件的拦截率为 90%，经音箱播放后降至 1%–12%。
- **录音回放缺少防护。** 录下本人说话再用音箱播放，现有模型几乎无法识别。

### 项目内容

本项目在声纹验证之外增加合成检测和回放检测，并针对音箱播放、车内噪声和降噪进行专项训练，主要包括：

- **防伪模型：** 一次推理同时识别合成语音和音箱播放。
- **网页工作台：** 支持录音、克隆、重录、批量评测，并以仪表盘展示量化结果。
- **训练与评测流程：** 数据准备、训练、阈值标定和检验均可通过命令行执行。

系统输出的“模拟放行”仅用于演示，不连接真实车辆。

## 2. 技术路线

~~~mermaid
flowchart LR
  A[语音输入] --> V[声纹验证<br>是否为本人]
  A --> S[合成检测<br>是否为机器合成]
  A --> P[回放检测<br>是否由音箱播放]
  V --> D{三档判定}
  S --> D
  P --> D
  D --> E[放行]
  D --> F[需要确认]
  D --> G[拦截]
~~~

1. **身份验证。** 采用 [ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) 提取声纹，与注册声纹比对。
2. **双重防伪。** 以公开模型 [Spectra-AASIST](https://huggingface.co/lab260/Spectra-AASIST) 为基础微调，合成检测和回放检测共用 [XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m) 编码器。
3. **真实条件训练。** 使用 89,516 条、共 79 小时语音，训练时随机叠加实测的音箱响应、车内声学响应和车内噪声，以及降噪和压缩编码。
4. **分级处置。** 风险较低时放行，存在疑点时要求二次确认，风险较高时直接拦截，兼顾安全性和可用性。

**训练数据来源**

| 类别 | 数据集 |
|---|---|
| 真人语音 | [AISHELL-3](https://huggingface.co/datasets/AISHELL/AISHELL-3)、[AISHELL-5](https://www.openslr.org/159/)、[HI-MIA](https://www.openslr.org/85/)、[MobvoiHotwords](https://www.openslr.org/87/)、[AMI](https://huggingface.co/datasets/edinburghcstr/ami)、[ST-CMDS](https://www.openslr.org/38/)、[MAGICDATA](https://www.openslr.org/68/)、[Primewords](https://www.openslr.org/47/) |
| 合成与克隆语音 | [DECRO](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/DECRO)、[MLAAD-tiny](https://huggingface.co/datasets/mueller91/MLAAD-tiny)，以及使用 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 生成的克隆语音 |
| 音箱回放 | [EchoFake](https://huggingface.co/datasets/EchoFake/EchoFake)、[ASVspoof 2017](https://datashare.ed.ac.uk/handle/10283/3055)、[ReplayDF](https://huggingface.co/datasets/mueller91/ReplayDF)、[VOiCES](https://iqtlabs.github.io/voices/) |
| 车内声学响应和噪声 | [CAVEMOVE](https://zenodo.org/records/17404917)、[AISHELL-5](https://www.openslr.org/159/) |

部分数据集同时包含多类语音，表中按主要用途归类。版本、条数和训练步骤见[技术文档](docs/technical.md#2-模型训练)。

## 3. 数据成果

### 3.1 测试数据

测试集共 **26,241 条**语音，12 小时，由 6,520 条原始录音及其模拟处理版本组成，未用于训练和阈值标定。

| 数据来源 | 语言 | 内容 | 原始录音 | 测试条数 |
|---|---|---|---|---|
| 本人 | 中文 | 3 条真声和 60 条 GPT-SoVITS 克隆，4 句车控口令 | 63 | 4,968 |
| [CFAD](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/CFAD) | 中文 | 真人和合成语音，截取至 1.2 秒 | 550 | 10,710 |
| [AISHELL-5](https://www.openslr.org/159/) | 中文 | 8 人在真车内说话，车门和近讲麦克风实录 | 652 | 3,509 |
| [ASVspoof 2017](https://datashare.ed.ac.uk/handle/10283/3055) | 英文 | 真人短句，以及 10 组设备的真实回放 | 1,669 | 2,388 |
| [EchoFake](https://huggingface.co/datasets/EchoFake/EchoFake) | 英文 | 真人、合成及其真实回放，含未知设备和合成工具 | 1,996 | 1,996 |
| [ReplayDF](https://huggingface.co/datasets/mueller91/ReplayDF) | 6 种欧洲语言 | 真人和合成语音，45 组未知设备真实重录 | 540 | 1,620 |
| [J-SpAW](https://github.com/takamichi-lab/j-spaw) | 日文 | 40 人在 4 种环境中说话，含真实回放和克隆 | 1,050 | 1,050 |

ReplayDF 的朗读者和 AISHELL-5 的车辆与训练数据相同，其余来源的说话人和设备均未参与训练。

### 3.2 攻击拦截率

拦截率指攻击语音未被放行的比例，包括“需要确认”和“直接拦截”。基线为公开模型 Spectra-AASIST，与本方案使用同一批语音。

| 攻击场景 | 录音方式 | 条数 | 基线 | 本方案 | 其中直接拦截 |
|---|---|---|---|---|---|
| 本人克隆，直接输入 | 文件 | 60 | 90% | **97%** | 90% |
| 本人克隆，音箱播放 | 模拟 | 360 | 4% | **99%** | 87% |
| 本人克隆，音箱播放 + 车内噪声 | 模拟 | 360 | 1% | **93%** | 61% |
| 本人克隆，音箱播放 + 车内噪声 + 降噪 | 模拟 | 1,440 | 12% | **75%** | 29% |
| 本人克隆，车内便携音箱播放 | 模拟 | 1,078 | 19% | **66%** | 18% |
| 本人克隆，车载音响播放 | 模拟 | 1,080 | 21% | **47%** | 18% |
| 他人克隆与合成语音，直接输入（J-SpAW） | 文件 | 320 | 100% | **99%** | 98% |
| 他人合成语音，音箱播放（ReplayDF） | 真实重录 | 269 | 52% | **99%** | 95% |
| 真人录音回放（ASVspoof 2017） | 真实重录 | 949 | 0% | **57%** | 34% |

“模拟”基于 37 组真实音箱和 2 辆真车的实测声学响应，叠加真实车内噪声；“真实重录”为音箱播放后由麦克风录制。

直接输入文件时，本方案与基线基本持平：按工作台流程评测同样 60 条本人克隆，基线拦截 93%（56/60），本方案拦截 92%（55/60）。

### 3.3 真人通过率

真人通过率指真人语音直接放行的比例。未放行的语音进入“需要确认”或被直接拦截，后者单独列出。

| 真人场景 | 条数 | 基线 | 本方案 | 被直接拦截 |
|---|---|---|---|---|
| 真车实录（AISHELL-5，车辆与训练相同） | 391 | 97% | **97%** | 1% |
| 真车实录 + 降噪（同上） | 1,598 | 87% | **94%** | 3% |
| 未参与训练的车辆（CFAD，模拟） | 266 | 97% | **88%** | 1% |
| 手机近讲（ASVspoof 2017） | 717 | 99% | **99%** | 0% |
| 手机和平板录音，4 种环境（J-SpAW） | 479 | 100% | **41%** | 39% |

### 3.4 模型区分能力

等错误率（EER）为误拦率与漏拦率相等时的错误率，越低越好；AUC 衡量区分真伪的能力，满分为 1。

| 对照 | EER，基线 | EER，本方案 | AUC，基线 | AUC，本方案 |
|---|---|---|---|---|
| 合成语音，直接输入（CFAD） | 5.7% | **7.9%** | 0.992 | **0.944** |
| 合成语音，音箱播放（EchoFake） | 13.8% | **5.6%** | 0.941 | **0.987** |
| 真人录音回放（ASVspoof 2017） | 49.1% | **13.1%** | 0.503 | **0.951** |
| 全部 14 组对照平均 | 18.9% | **14.6%** | 0.867 | **0.918** |

判断一句 1.5 秒的口令，在 RTX 4080 Laptop 显卡上约需 41 毫秒，占用显存 1.4 GB；在 i9-13900HX 处理器上约需 278 毫秒。

### 3.5 适用范围与局限

- **车载音响播放：** 拦截率仅 47%，尚未满足使用要求。
- **设备适应性：** 更换车辆或麦克风后，真人通过率下降，部署前应使用目标设备重新标定。
- **模拟数据：** 本人克隆的音箱和车内结果由实测声学数据模拟得到，尚未在真车或自有音箱上实录验证。
- **样本范围：** 本人数据仅包含 1 名说话人、3 条真声和 1 种克隆工具，结果不能直接推广。
- **评估偏差：** 各轮训练补充的数据参考了检验结果，指标可能偏乐观。
- **部署条件：** 已在 Qualcomm SA8295P ADP 上完成 FP32 和 INT8 编译与推理性能验证，尚未接入真实车机音频链路。

完整结果见[技术文档](docs/technical.md#4-实验结果)。

### 3.6 端侧部署验证（当前暂缓性能任务）

当前工作顺序是**先验收学生模型质量，再提交 AI Hub 性能任务**。现有质量候选是 16 层 XLS-R 学生模型，约 **2.16 亿参数**；12 层压缩版约 **1.65 亿参数**，INT8 ONNX 仍约 **170 MB**，因此还不能称为最终端侧模型。

端侧质量门槛暂定为：核心合成攻击拦截率不低于 90%，真人误拦维持在约 5%，并在完整 26,241 条固定检验集上复核。只有通过这道门槛，才继续做 ONNX、INT8 和 Qualcomm AI Hub 测速。

此前 2.05M 参数随机轻量模型在 SA8295P ADP 上得到过 FP32 76.1 ms、INT8 18.4 ms 的历史结果，但它的防伪质量不足，**不能作为当前方案的部署结论**。完整记录见[端侧部署文档](docs/edge_deployment.md)。

当前 12 层质量学生虽然在直接克隆和普通音箱攻击上达到 90% 以上拦截率，但在 J-SpAW 真人设备/环境样本上误拦 258/480（53.8%），尚未达到全局真人误拦约 5% 的要求。这个结果进一步证明：下一轮应先补齐设备域难例和蒸馏策略，而不是继续做 AI Hub 测速。

## 4. 快速开始

运行环境：Windows 10 或 11、conda、支持 CUDA 12.8 的 NVIDIA 显卡。仅检测时可不使用显卡，但速度较慢；克隆和训练需要显卡。检测模型约 2.6 GB。

~~~powershell
git clone https://github.com/Dancncn/echo-alibi.git
cd echo-alibi
conda create -n echo-alibi --override-channels -c conda-forge python=3.11
conda activate echo-alibi
pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
echo-alibi fetch     # 下载公开模型。无法连接时设置 $env:HF_ENDPOINT = "https://hf-mirror.com"
echo-alibi verify    # 核对本机推理结果
echo-alibi app       # 打开工作台
~~~

仓库不包含微调后的权重。未训练时，工作台使用公开的 Spectra-AASIST，仅提供合成检测。复现上述结果需执行：

~~~powershell
echo-alibi train     # 准备数据、训练、标定阈值并安装到工作台
echo-alibi trial     # 在固定检验集上评测
echo-alibi speed     # 测量本机耗时
~~~

在工作台中依次完成录音、[克隆](docs/technical.md#配置克隆)、重录和批量评测后，即可在仪表盘查看结论。

## 5. 使用规范与许可

- 仅可克隆本人或已明确授权的声音。录音和评分仅保存在本机。
- 本项目为研究演示，不构成可直接用于车辆的安全方案。
- 代码采用 [MIT 许可](LICENSE)。Spectra-AASIST 及部分数据集**仅限非商用**，由其微调得到的权重受同样限制，详见[许可清单](docs/technical.md#8-模型和数据许可)。
