本 README 由 Qwen4-Max 编写，Gemini-4-Neon 修订更新。

```mermaid
flowchart TB
  subgraph DEPLOY["部署推理路径（实线：逐句演唱运行）"]
    SCORE["乐谱 JSON<br/>已对齐音素（词表内带语言前缀）<br/>目标歌手身份 / 身份强度"]
    VARONNX["VAR 图 model.onnx<br/>VarianceSinger"]
    VOUT["逐音素时长 · F0 · 清浊<br/>19 维发声状态"]
    ACOONNX["ACO 图 model.onnx<br/>AcousticSinger<br/>独立歌手身份条件（声学 + Reflow/归一化调制）"]
    COARSE["粗 Mel"]
    REFINE["全谱 Flow / Heun 细化<br/>步数固化在导出图内"]
    VOCODER["独立冻结声码器<br/>内部激励 + 有界声门补充头"]
    WAV["output/example.wav"]
    SCORE --> VARONNX
    VARONNX --> VOUT
    VOUT --> ACOONNX
    SCORE --> ACOONNX
    ACOONNX --> COARSE
    COARSE --> REFINE
    REFINE --> VOCODER
    VOCODER --> WAV
  end

  subgraph TRAIN["离线准备与训练（虚线）"]
    REC["录音与标注<br/>transcriptions.csv + wavs/<br/>按歌曲 / 成对组别 group"]
    BIN["scripts.binarize<br/>features.data（VAR / ACO 共用）"]
    ANALYZER["外部辅助分析器（仅准备与监督）<br/>analyzer_model / pitch_model ONNX"]
    ANADATA["analysis.data<br/>弱相对观测 + 有效掩码"]
    VARTRAIN["VAR 训练与验收<br/>configs/variance.yaml"]
    CACHE["scripts.prepare_training_cache<br/>--variance-checkpoint<br/>原始监督波形 + 冻结 VAR 条件"]
    ACOTRAIN["ACO 训练<br/>Mel / Flow 各自目标<br/>source_only 仅更新声门补充头"]
    EXPORT["scripts.export<br/>model.onnx / config.yaml / manifest.json / 词表 / .emb"]
    EXTW["外部声码器权重与 config（自行获取）"]
  end

  REC -.-> BIN
  REC -.-> ANALYZER
  ANALYZER -.-> ANADATA
  BIN -.-> VARTRAIN
  ANADATA -.-> VARTRAIN
  VARTRAIN -.-> CACHE
  BIN -.-> CACHE
  CACHE -.-> ACOTRAIN
  ANADATA -.-> ACOTRAIN
  EXTW -.-> ACOTRAIN
  VARTRAIN -.-> EXPORT
  ACOTRAIN -.-> EXPORT
  EXPORT -.-> VARONNX
  EXPORT -.-> ACOONNX
  EXTW --> VOCODER

  classDef solid fill:#e8f0fe,stroke:#3355aa,color:#111;
  classDef dashed fill:#f6f6f6,stroke:#888,stroke-dasharray: 5 4,color:#333;
  class SCORE,VARONNX,VOUT,ACOONNX,COARSE,REFINE,VOCODER,WAV,EXTW solid;
  class REC,BIN,ANALYZER,ANADATA,VARTRAIN,CACHE,ACOTRAIN,EXPORT dashed;
```

## 来源与许可

本项目自身源码见根目录 `LICENSE`（Apache-2.0）。第三方运行库、改编模块及外部模型分别遵守其自身许可；依赖声明文件不改变依赖库的许可。以下外部框架、模块与模型的名称仅在本节列出，本项目不将外部代码宣称为原创，也不移除任何原始版权信息。

- 项目框架基于 openvpi/diffsinger：https://github.com/openvpi/DiffSinger
- 音高提取使用 rmvpe：https://github.com/Dream-High/RMVPE
- 声码器使用 pc-nsf-hifigan：https://github.com/openvpi/vocoders
- 训练辅助观测使用 Multimodal-Phonation-and-Articulation-Data-Transformation-model：https://github.com/sennsennsennshuu/Multimodal-Phonation-and-Articulation-Data-Transformation-model

外部权重需自行从上述项目获取，并在使用前核对许可条款与音频 / 特征规格。**本项目许可不涵盖任何外部权重，本仓库也不提供模型或运行库下载。**

# Chaosinger v2

Chaosinger v2 是一个歌声合成（Singing Voice Synthesis）源码仓库。当前正式流程拆分为两个任务：

- **VAR（VarianceSinger）**：接收乐谱、带语言前缀的已对齐音素与目标歌手身份，输出逐音素时长、F0、清浊标记，以及 19 维发声状态（12 个连续操作轴 + 4 个独立声区强度 + 3 个起音权重）。
- **ACO（AcousticSinger）**：使用同一份乐谱与音素时间轴，接收外部传入的 F0、清浊与发声状态，并另有独立的歌手身份条件进入声学网络与 Reflow/归一化调制，生成粗 Mel；随后经全谱 Flow / Heun 细化，交由**独立且冻结的声码器**合成波形。声门补充头在声码器内部激励之上做**有界补充**。

仓库提供数据声明、预处理、训练、缓存准备、导出与双 ONNX 推理的完整脚本链路，以及可编辑的配置示例。

`configs/base.yaml` 是唯一共同配置，`configs/variance.yaml` 与 `configs/acoustic.yaml`
直接继承它。音频、模型、优化器及目标权重对照已选 VAR 68k、ACO 60512 步
权重的内嵌配置。ACO 的正式 Flow 纹理监督采用真实八步输出，每步抽取 1 条完整乐句，
沿用 3000 步开始、6000 步渐入的原纹理日程；保留 `source_only` 波形边界。

## 仓库边界（请先阅读）

- 本仓库只公开**源码与配置示例**，**不发布任何 wheel、runtime 归档或模型资产**：没有训练语料、原始音频、模型 / 声库 / 预训练权重 / 自训权重 / embedding / ONNX 模型、训练断点，也没有本地实验回执。
- 之所以连运行库归档也不分发：原先使用的 ONNX Runtime wheel 内部含有三个示例 ONNX 模型。为严格遵守「不上传任何模型」的边界，运行库归档同样不随仓库分发，需由使用者按下文自行准备。
- 因此 **fresh clone 不能直接生成歌声**，也不能直接完成安装。在缺少运行库文件、外部资产与自训断点的情况下，只能进行源码阅读、配置检查、控制契约（维度、词表、身份表）核对等工作。
- 输入是**已对齐的音素序列**，仓库不附带歌词自动音素化器。
- 词表与身份表**绑定训练断点**；遇到未知音素应当报错，而不是静默映射。
- 支持中文 / 日语 / 英语的**数据声明**（`zh` / `ja` / `en`），这只是声明语言的能力，**不等于附带歌词转音素**，也不保证任意语言的任意数据可以直接通用。
- 许可：本项目自身源码见根目录 `LICENSE`（Apache-2.0）；第三方运行库、改编模块及外部模型分别遵守其自身许可。依赖声明文件（`requirements.txt`）**不改变任何依赖库的许可**，本项目许可也不覆盖任何外部权重。

## 音频与特征规格

| 项目 | 默认值 |
| --- | --- |
| 采样率 | 44100 Hz |
| Mel bins | 128 |
| FFT 长度 | 2048 |
| hop length | 512 |
| fmin | 40 Hz |
| fmax | 16000 Hz |

修改规格必须与声码器的**真实配置和权重**匹配。仅改采样率并不会带来细节提升，也不能据此宣称音质改善。

## 发声状态：19 维控制契约

**12 个连续操作轴**

`breath_support`、`vocal_effort`、`adduction`、`breathiness`、`vocal_weight`、`vowel_openness`、`resonance_brightness`、`twang`、`nasality`、`legato`、`vibrato_rate_hz`、`vibrato_extent_cents`

**4 个独立声区强度**：`chest`、`head`、`mix`、`falsetto`
**3 个起音权重**：`balanced`、`breathy`、`glottal`

正式新流程仅接受 `model.registration_control_revision: 2`。四个声区分别取
0..1，可以同时为 1，彼此不按总和归一化，也不分配剩余份额。图接口中的
`registration_strengths` 和 `registration_mask` 均为 `[B,T,4]`；每一项的
mask 独立表示是否覆盖，显式 0 与自动预测不同。起音仍采用原三类分布。
新 VAR／ACO 导出接口分别为 `chaosinger.v2.onnx.variance.v4` 和
`chaosinger.v2.onnx.acoustic.v4`，供 TLX 2.4.1 使用。旧凸权重声库仅由
独立的 TLX 2.3.5 支持；旧 checkpoint、缓存与状态锚不能用于新流程，
也不能通过修改清单冒充新声库。完整合同见 [docs/reference.md](docs/reference.md#一四轴独立声区正式合同revision-2)。

关于这 19 维，必须明确以下限制：

- 它们是**模型相对控制量 / 操作目标**，不是由麦克风直接测得的生理百分比。
- 其语义与听觉效果需要通过标注、独立测量、成对录音与听评来确立；**不能把 19 维接口存在等同于模型已全部学会这些控制**。
- 辅助分析器与音高模块给出的观测**不是真实 MRI / EGG 测量，也不是声区真值**。相关监督是由真实证据与有效掩码约束的**弱相对监督**；基础 F0 与清浊仍保持原有提取观察。
- 歌声质量与生理层面的泛化**尚未全面验收**，本 README 不做此类承诺。

## 歌手身份与身份强度

- **0%**：本模型完整训练说话人表的**等权平均 embedding**。
- **100%**：目标声线的原始向量。
- **中间强度**：在上述二者之间混合。
- VAR 与 ACO 使用**各自的底模**计算该平均，不新增任何学习型“中立”参数。
- 训练阶段的身份采样概率为 **0**。

## 准备外部资产及运行库（安装前提）

当前单机参考环境为 **Windows x64 + 标准 CPython 3.15 + 项目内 `env`**。PyTorch / CUDA 版本以 `requirements.txt` 的实际固定声明为准；`requirements.txt` 是真实且唯一的依赖清单，本项目不做改动。其它平台的整套安装流程未做验收。

### 1. 两份本地运行库 wheel（必须自行准备）

`requirements.txt` 中当前 Python 3.15 / Windows 组合所需的两份 wheel，需要使用者**自行按相同版本与 ABI 构建或提供**，并放到以下确切的项目相对路径：

```
runtime/wheels/onnxruntime-1.32.0-cp315-cp315-win_amd64.whl
runtime/dependencies/h5py/h5py-3.16.0-cp315-cp315-win_amd64.whl
```

- 实测 PyPI 上这两个版本**均没有 cp315 / win_amd64 的 wheel**，因此**不能声称直接 pip 就能装全**，本 README 也不提供任何下载地址。
- `scripts/setup_env.ps1` 已增加前置核验：**先检查这两份文件是否存在**；缺少时会在**尚未创建或改动 `env`、也尚未开始安装**之前明确报错退出。
- 这两份文件是运行库，不是模型或权重；仓库不附带它们，也不附带整个 runtime 环境。

### 2. 外部模型资产（本库不提供模型下载）

外部模型请自行从对应上游项目获取，并**逐项核对许可与规格**（采样率、Mel 维度、hop、频带范围等）。来源见文首 [来源与许可](#来源与许可)。

在 `configs/base.yaml` 中配置：

- `pe_ckpt`：音高提取模型路径。
- `vocoder_ckpt`：声码器权重路径（需同时准备其配套 config）。
- `analysis` 段仅公开两个 ONNX 路径：`analyzer_model`、`pitch_model`。请把与这两个 ONNX **配套的元信息 JSON** 一并放好，并与配置中的路径保持一致；元信息相关的内部默认路径沿用现有约定。

外部辅助分析器**只用于数据准备与训练监督**，不是逐句演唱推理的依赖；正式演唱运行只依赖 VAR 图、ACO 图与独立声码器权重。

### 3. doctor 自检的额外前提

`setup_env.ps1` 末尾的 `doctor` 自检，除运行库外**还需要已配置好的声码器权重与 config**。请先完成上面两步，再运行 / 重跑自检，否则会因缺文件报错并造成误导。

## 安装

已有 Python 3.15 时，在项目根目录执行：

```powershell
py -3.15 -m venv env
.\scripts\setup_env.ps1
```

`setup_env.ps1` 会复用已存在的 `env`，优先使用清华 / 阿里镜像，**不会自动更换 Python 解释器**；并如上所述先核验两份本地 wheel 是否就位。

## 源码准备与发布检查

仓库附带参考文档 [docs/reference.md](docs/reference.md#二公开源码边界与发布检查)，可先阅读其中的公开边界与检查项。在无外部模型权重的情况下，可直接运行公开打包审计与四轴独立声区 CPU/ONNX 合同验证：

```powershell
.\env\Scripts\python.exe -B -m unittest test.test_github_release -v
.\env\Scripts\python.exe -B -m test.test_registration_v2_suite
.\env\Scripts\python.exe -m scripts.prepare_github
```

`scripts.prepare_github` 用于**本地源码准备**，**不执行推送**。本地 TODO、历史 `use.md` 与研究文档不入库。

## 数据集配置

仅在本地配置尚不存在时，从示例复制，避免覆盖你已有的配置：

```powershell
if (-not (Test-Path configs/datasets.yaml)) { Copy-Item configs/dataset.yaml configs/datasets.yaml }
```

随后编辑这份未跟踪的本地配置 `configs/datasets.yaml`。

示例默认指向 `data/raw/YourSinger`，`speaker` 为 `YourSinger`，`language` 为 `zh`；如需日语 / 英语，请新增明确的 `ja` / `en` 条目。**语言由数据配置显式给出**。

每个数据目录需包含 `transcriptions.csv` 与 `wavs/`。CSV 至少包含六列：

| 列 | 说明 |
| --- | --- |
| `name` | 条目名，与 `wavs/` 中音频对应 |
| `ph_seq` | **原始音素列表**，不需要自行添加语言前缀 |
| `ph_dur` | 逐音素时长，单位**秒** |
| `ph_num` | 仅保留原始的音素—音符归属证据 |
| `note_seq` | 音符序列 |
| `note_dur` | 逐音符时长，单位**秒** |
| `note_slur` | 可选，连音标记 |

说明：

- **带语言前缀的词表由预处理建立**，用户不要在 CSV 里手工加前缀。
- `ph_num` 只是原始归属证据，**不强制音素与音符边界对齐**。
- **谱面与音素是两条独立时间轴**，不要假设二者长度或边界一致。

请按歌曲 / 成对组别正确配置 `group`，以避免训练与验证之间的泄漏；仓库**不宣称默认配置每次都实现了歌曲隔离**，需要自行核对。

列出已识别的数据集：

```powershell
.\env\Scripts\python.exe -m scripts.binarize --config configs/base.yaml --list-datasets
```

## 预处理与辅助分析

基础预处理（生成 VAR / ACO 共用的 `features.data`）：

```powershell
.\env\Scripts\python.exe -m scripts.binarize --config configs/base.yaml
```

追加辅助分析观测（生成额外的 `analysis.data`）：

```powershell
.\env\Scripts\python.exe -m scripts.binarize --config configs/base.yaml --append-analysis
```

核验辅助分析结果：

```powershell
.\env\Scripts\python.exe -m scripts.binarize --config configs/base.yaml --check-analysis
```

## 训练 VAR

先做预检，再正式训练；**VAR 需先训练并验收**，之后才能进入 ACO 阶段。

```powershell
.\env\Scripts\python.exe -m scripts.train --config configs/variance.yaml --exp_name my_variance --dry-run
```

```powershell
.\env\Scripts\python.exe -m scripts.train --config configs/variance.yaml --exp_name my_variance
```

## 准备 ACO 训练缓存

从验证结果中挑选一个**真实存在**的 VAR 断点，替换下面的占位路径（步数与 ID 以实际保存文件为准，不要照抄任何示例数字）：

```powershell
$teacher='checkpoints/my_variance/step_<实际保存步数>_<实际ID>.pt'
.\env\Scripts\python.exe -m scripts.prepare_training_cache --config configs/acoustic.yaml --variance-checkpoint $teacher --replace
```

该命令把**原始监督波形与冻结的 VAR 条件写入同一份 `features.data`**，因此 ACO 训练每一步都不需要再建立教师网络。重新生成缓存必须显式加 `--replace`。

## 训练 ACO

```powershell
.\env\Scripts\python.exe -m scripts.train --config configs/acoustic.yaml --exp_name my_acoustic --hparams "training.variance_checkpoint=$teacher" --dry-run
```

```powershell
.\env\Scripts\python.exe -m scripts.train --config configs/acoustic.yaml --exp_name my_acoustic --hparams "training.variance_checkpoint=$teacher"
```

关于波形梯度模式：`source_only` **只更新声门补充头**，该头在 `hidden.detach` 之上重算，不向 ACO / Mel 反传；Mel 与 Flow 由各自的目标函数学习。`direct_trimmed` 是终点执行优化的默认模式，但其 GPU 速度表现**未做验收**，本 README 不给出任何速度结论。

## 续训、重置与微调

- 已存在的实验会自动读取该实验冻结的 `config.yaml` 并续训；命令行上新传入的 `--config` **不会覆盖旧快照**。
- 需要从零开始时，请使用**新的实验名**，或显式使用 `--reset`（归档旧运行，新建优化器 / LR / RNG 状态）。
- `--resume` 表示**严格恢复完整状态**；它与「微调」不是同一件事，不要混用。

## 检查点保留与学习率

两个任务使用同一套规则：

- **保留策略**：步数为 10k 正整数倍的检查点永久保留，同时保留最近 5 次完整提交，最终取二者**并集**。
- **学习率**：独立于最终 `max_updates`。预热之后、20k 之前按固定参考做缓降；此后每 5k 步乘 0.8，长期趋近 0。

## 可视化与异步验证

启动 TensorBoard：

```powershell
.\env\Scripts\python.exe -m scripts.tensorboard --logdir checkpoints --host 127.0.0.1 --port 6006
```

图与音频按 `preview` / `sample` 分组；ACO 每句提供 `aux` / `diff` / `gt` 三路对照。

启用 `async_validation` 时，在停止训练或重新训练之前，先查看收割脚本的实际参数说明（不要凭猜测传 `--exp` / `--config`）：

```powershell
.\env\Scripts\python.exe -m scripts.validate_snapshot --help
```

确认后按其说明使用 `--publish-results` 收割待发布结果，避免丢失未落盘的验证产物。

## 导出 ONNX

导出属于**离线准备**步骤，不在逐句演唱运行时执行。每个任务导出一张 `model.onnx`。**输出目录必须是新目录**：已存在的目录会被拒绝覆盖，请另选新目录，或先自行备份迁走旧产物（导出脚本没有覆盖开关）。

```powershell
.\env\Scripts\python.exe -m scripts.export --exp my_acoustic --out artifacts/YourSinger/aco --export_spk YourSinger --include-vocoder
```

```powershell
.\env\Scripts\python.exe -m scripts.export --exp my_variance --out artifacts/YourSinger/var --export_spk YourSinger
```

输出内容包括 `model.onnx`、`config.yaml`、`manifest.json`、词表以及相应的 `.emb`；使用 `--include-vocoder` 时，声码器输出位于 `artifacts/YourSinger/vocoder/`。**声库、`.emb`、ONNX 均不纳入本仓库。**

常用参数：

| 参数 | 作用 |
| --- | --- |
| `--ckpt` | 指定已保留的步数 |
| `--checkpoint` | 指定项目相对路径的完整 PT 文件 |
| `--steps` | 指定导出图内的 Flow 步数 |
| `--export_spk` | 导出指定歌手，可重复传入 |
| `--freeze_spk` | 与 `--export_spk` 二选一 |
| `--emb_name` | 修改 embedding 文件名 |
| `--vocoder_out` | 指定同级声码器输出目录 |
| `--acoustic-reference` | 新版颤音 VAR 显式配对既有 ACO 目录；仅绑定图 SHA 并转换接收坐标，不复制 ACO |

## 合成推理

先把示例乐谱复制为本地文件，再修改其中的 `speaker` 为 `YourSinger`，并使 `language` 与 `phonemes` 与导出包内的词表一致（词表中的音素带语言前缀）：

```powershell
Copy-Item samples/example_score.json samples/score.json
```

然后执行：

```powershell
.\env\Scripts\python.exe -m scripts.infer --variance artifacts/YourSinger/var --acoustic artifacts/YourSinger/aco --score samples/score.json --output output/example.wav
```

注意：

- 当前双 ONNX 命令行使用 **ONNX Runtime CPU** 执行；Flow 步数已固化在图内。
- 因此**不能**给 `scripts.infer` 传 `--device cuda` 或 `--steps`。
- 底层原生训练路径可以使用 CUDA，这与上面的 ONNX 推理路径是两回事，不要混淆。

## TuneLab 插件（GitHub Releases）

Windows x64 版 TuneLab 插件（.NET 8 / TuneLab 2.1.1 / SDK 1.1）通过 GitHub Releases 单独发布，两个正式版本**互斥**，请按声库合同选择：

- `chaosingerfortunelab-2.3.5.tlx`：**旧声库专版**（仅支持旧凸权重声库，不加载新独立声区声库）。
- `chaosingerfortunelab-2.4.1.tlx`：**新独立声区专版**（仅支持 `revision 2` / VAR & ACO v4 导出声库）。

安装包不含声库、RMVPE 或训练数据；配套构音与分析工具跟随原版 TuneLab 启动。

## 目录结构（公开路径）

| 路径 | 内容 |
| --- | --- |
| `artifacts/` | 声库导出目录，仅含空 `.gitkeep` |
| `checkpoints/` | 权重与训练断点目录，仅含空 `.gitkeep` |
| `data/` | 本地语料及二值化目录，仅含空 `.gitkeep` |
| `basics/` | 基础组件与公共定义 |
| `configs/` | 配置与示例配置 |
| `deployment/` | 部署相关内容 |
| `dictionaries/` | 词表相关资源 |
| `docs/` | 公开参考文档（`docs/reference.md`：四轴独立声区合同与发布边界） |
| `inference/` | 推理侧实现 |
| `modules/` | 模型与网络模块 |
| `preprocessing/` | 预处理实现 |
| `scripts/` | 命令行入口脚本 |
| `training/` | 训练侧实现 |
| `utils/` | 通用工具 |
| `samples/` | 示例乐谱等输入样例 |
| `test/` | 测试 |

## 已知限制汇总

- 不发布任何 wheel / runtime 归档与模型资产；两份 cp315 / win_amd64 运行库 wheel 需自行构建或提供并放到指定路径，缺失时安装脚本会在改动环境前报错。
- 无训练语料、无任何权重与断点；无模型时只能做源码 / 配置 / 控制契约层面的检查。
- 不附带歌词自动音素化器；未知音素报错；词表与身份表绑定断点。
- 19 维发声状态为相对控制目标，语义与听感需另行标注、测量与听评，未全面验收。
- 辅助分析观测非真实生理测量，亦非声区真值；相关监督为掩码约束下的弱相对监督。
- 仅 Windows x64 + CPython 3.15 的单机参考环境经过实际使用，其它平台整套安装未验收。
- `direct_trimmed` 的 GPU 速度、以及歌声与生理泛化效果，均未通过质量验收，本文不给出任何性能数字或效果结论。
