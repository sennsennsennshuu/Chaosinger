本 README 由 Gemini-4-Carbon 编写。

> Flash 目录约定：仅正式训练达到 `max_steps` 时发布 `artifacts/weights/` 下的最终 PT；声库导出到 `artifacts/export/`。续训断点、日志、门禁、验证导出和推理样音均在 `work/`，正式特征缓存位于 `data/binary/`。

```mermaid
flowchart TB
  subgraph DEPLOY["部署推理路径（实线：逐句演唱运行 · chaosinger.v3.onnx.v1）"]
    SCORE["乐谱 JSON（schema_version=3）<br/>词典查表 / 显式音素 · 全局音素与跨语种共享词表<br/>元音起拍与延音 · 歌手身份 / 身份强度<br/>可选 32 维物理覆盖与 mouth_opening 手柄"]
    VARONNX["VAR 图 model.onnx（单文件内联，<2 GiB）<br/>VarianceSinger（384d 全独立层）"]
    VOUT["逐音素时长 · F0 · 清浊<br/>32 维物理状态（分解音高 / 渐起颤音 / 接触商<br/>高频谐波与非周期 / 150ms 起音 / 3 维动态 / 4 轴口腔投影）"]
    ACOONNX["ACO 图 model.onnx（单文件内联，<2 GiB）<br/>AcousticSinger（384d 全独立层）<br/>逐层歌手身份 + 动态轨迹 + 口腔动作投影 FiLM 调制"]
    COARSE["粗 Mel + 4x 亚帧双极性宏观包络"]
    REFINE["全谱 8 步 Heun Reflow 细化 Mel<br/>+ 12 维微观激励头（source_filter_revision=3<br/>声门谐波残差 <=0.25 + 有声周期锁相气声门控，清音 alpha=0）"]
    VOCODER["Vocoder 图 model.onnx<br/>独立冻结 PC-NSF-HiFiGAN + 周期锁相微观激励层"]
    WAV["单声道 44.1 kHz WAV"]

    SCORE --> VARONNX
    VARONNX --> VOUT
    VOUT --> ACOONNX
    SCORE --> ACOONNX
    ACOONNX --> COARSE
    COARSE --> REFINE
    REFINE --> VOCODER
    VOCODER --> WAV
  end

  subgraph TRAIN["离线双轨准备、两阶段耦合训练与导出路径（虚线）"]
    FULL["完整标注轨 data/full_label<br/>transcriptions.csv + wavs/"]
    RAW["无标签纯音频轨 data/no_label<br/>原始干声 wavs/"]
    V2M["无标签预处理流水线（Vocal2Midi 2.0）<br/>整曲纯线性 LUFS 对齐 -> 12-36s 呼吸前/长静音灵活切片<br/>-> Qwen3-ASR / G2P -> TiFA 对齐 -> GAME 离散音符"]
    DICT["跨语种词表策略（configs/dataset.yaml）<br/>global_phonemes（AP/SP/EP/GS/VF）+ merged_phoneme_groups<br/>并查集共享唯一 Token ID"]
    RMVPE["RMVPE 音高提取<br/>两轨唯一连续线性 F0 与基础 voiced"]
    VRSEP["VR 谐波/非周期分离（checkpoints/vr）<br/>harmonic / aperiodic 两轨同频段 STFT<br/>-> 6-20 kHz 八维高频实声与气声能量（dB）"]
    ANALYZER["外部物理与构音分析器（仅准备与监督）<br/>analyzer.onnx（独有接触商与构音观测）+ pitch.onnx（周期置信）<br/>-> 口腔动作直接投影（R3MOE 净唇距加权与圆唇闭合扣减）及三值极性"]
    BIN["scripts.binarize 增量可编辑双缓存<br/>features.data + analysis.data + tables.json + manifest.json<br/>（记录同源相邻句索引 · 支持增量增删改与离线紧缩）"]
    VARTRAIN["两阶段 VAR 训练与验收（Pretrain -> Finetune）<br/>0-4s 同歌手同音色只读前窗 + 0.15-0.3s SP 跨句衔接 · Muon_AdamW"]
    ACOTRAIN["两阶段 ACO 在线教师条件训练（Pretrain -> Finetune）<br/>0-4s 只读前窗 + 32 维非 F0/voiced 状态微高斯抖动（std 0.01-0.02）<br/>coupled 冻结声码器 VJP 波形反传（纯净目标音频与目标 Mel）"]
    EXPORT["scripts.export + deployment.ort_validate<br/>三图 suite.json / CPU 与 CUDA ORT 零回退数值验真"]
    EXTW["外部声码器权重与配置（自行获取）"]
  end

  RAW -.-> V2M
  FULL -.-> BIN
  V2M -.-> BIN
  DICT -.-> BIN
  FULL -.-> RMVPE
  RAW -.-> RMVPE
  RMVPE -.-> BIN
  FULL -.-> VRSEP
  RAW -.-> VRSEP
  VRSEP -.-> BIN
  FULL -.-> ANALYZER
  RAW -.-> ANALYZER
  ANALYZER -.-> BIN
  BIN -.-> VARTRAIN
  BIN -.-> ACOTRAIN
  VARTRAIN -.-> ACOTRAIN
  EXTW -.-> ACOTRAIN
  VARTRAIN -.-> EXPORT
  ACOTRAIN -.-> EXPORT
  EXTW -.-> EXPORT
  EXPORT -.-> VARONNX
  EXPORT -.-> ACOONNX
  EXPORT -.-> VOCODER

  classDef solid fill:#e8f0fe,stroke:#3355aa,color:#111;
  classDef dashed fill:#f6f6f6,stroke:#888,stroke-dasharray: 5 4,color:#333;
  class SCORE,VARONNX,VOUT,ACOONNX,COARSE,REFINE,VOCODER,WAV solid;
  class FULL,RAW,V2M,DICT,RMVPE,VRSEP,ANALYZER,BIN,VARTRAIN,ACOTRAIN,EXPORT,EXTW dashed;
```

## 参考项目与许可

本项目自身源码见根目录 `LICENSE`（Apache-2.0）。第三方运行库、改编模块及外部模型分别遵守其自身许可；依赖声明文件（`requirements.txt`）不改变依赖库的许可。以下列出本项目参考或调用的上游开源项目，本项目不将外部代码或模型宣称为原创，也不移除任何原始版权信息：

- 项目架构参考 `openvpi/diffsinger`：https://github.com/openvpi/DiffSinger
- 无标签预处理流水线使用 `vocal2midi2`（`Xiantaidu/Vocal2Midi`）：https://github.com/Xiantaidu/Vocal2Midi
- F0 提取使用 `rmvpe`：https://github.com/Dream-High/RMVPE
- 口腔动作的直接投影参数优化参考 `r3moe`：https://github.com/KakaruHayate/R3MOE
- 声码器使用 `pc-nsf-hifigan`：https://github.com/openvpi/vocoders
- 高频谐波与非周期分离标签计算使用 OpenVPI `vr`（`CascadedNet` HN-SEP）：https://github.com/openvpi/DiffSinger
- 部分物理参数提取使用 `Multimodal-Phonation-and-Articulation-Data-Transformation-model`：https://github.com/sennsennsennshuu/Multimodal-Phonation-and-Articulation-Data-Transformation-model

外部权重与原生运行库需由使用者自行从上述上游项目获取，并在使用前逐项核对许可条款与音频/特征规格。**本项目许可不涵盖任何外部权重，本仓库也不分发任何语料、模型权重或运行库归档。**

# Chaosinger v3-flash

Chaosinger v3 是一个面向物理耦合发声建模与跨语种预训练的歌声合成（Singing Voice Synthesis）源码仓库。完整推理与训练链路由三个组件构成：

- **VAR（VarianceSinger）**：接收 `schema_version=3` 乐谱、共享词表音素序列、元音起拍时轴与目标歌手身份，预测逐音素时长、实唱连续 `F0`、清浊标记，以及 **32 维物理发声与构音投影状态**（分解音高、周期锁相清晰度、渐起颤音、声门接触商、高频谐波与非周期分离能量、150 ms 起音轨迹、3 维句内动态轨迹与 4 轴口腔动作直接投影）。
- **ACO（AcousticSinger）**：共享同一份音素与谱面时间轴，接收 `VAR` 输出（或乐谱显式覆盖）的 `F0`、清浊与 32 维物理状态，在每一层通过歌手身份、动态轨迹与口腔动作投影的 FiLM 条件调制生成粗 `Mel` 与 `4x` 亚帧双极性宏观包络，再经 **8 步 Heun Reflow** 细化全频带 `Mel`，并同步输出 12 维 `source_filter_revision=3` 微观声门激励参数。
- **Vocoder（独立冻结声码器包）**：基于冻结 `PC-NSF-HiFiGAN` 主干与周期锁相微观激励层合成 `44.1 kHz` 单声道波形。在训练阶段，`ACO` 采用 `coupled` 耦合波形梯度模式，样本域波形损失经冻结声码器反向传播，同时更新粗 `Mel`、`8` 步 `Reflow` 真实终点与微观激励头。

仓库采用单一正式大模型规格（`384d` 隐藏维、`6` 注意力头、`FFN x4`、`6/3/12/6` 全独立层，在 500 唯一音素 ID、20 歌手、3 语言基准下 `VAR` 为 `124,830,029` 参数、`ACO` 为 `129,226,648` 参数，双模型合计约 **254.06M** 参数），并提供双轨数据注册、无标签自动标注、两阶段训练（`Pretrain -> Finetune`）、小于 `2 GiB` 的默认单文件三图 ONNX 导出（`external_data: []`，可选 `--external-data`）及跨解释器 CPU/CUDA ORT 验真工具链。

## 仓库边界（请先阅读）

- 本仓库只公开**源码、词典文本与配置示例**，**不发布任何训练语料、原始音频、预训练底模、自训检查点、导出的 ONNX 声库包或二进制 wheel / 运行库归档**。
- `data/`、`checkpoints/` 与 `artifacts/` 在公开仓库中仅保留目录结构占位（`.gitkeep`）；二值化特征缓存写入 `binary_data_dir`（默认 `data/binary/`），`artifacts/` 仅用于存放训练完成的检查点、导出声库与权重，不污染原始输入目录。
- 因此 **fresh clone 不能直接训练或直接合成歌声**。在未按本文准备好 Python 环境、原生共享库、外部冻结输入模型与自训权重前，仓库仅可用于源码审计、配置契约校验与小结构单元测试。
- `schema_version=3`、模型持久化标量 `_chaosinger_contract_revision=3` 与部署接口 `chaosinger.v3.onnx.v1` 执行严格版本隔离：任何 `v2` 权重、19 维状态缓存或未声明字段均会被直接拒绝，不提供静默降级或 `UNK` 未知音素替换。

## 音频与模型规格

| 项目 | 正式规格 |
| --- | --- |
| 音频采样率 / 声道 | `44100 Hz` / 单声道（多声道原录音仅在显式配置 `channel_policy: mean` 时于读入阶段等权转单声道） |
| STFT / Mel 规格 | `n_fft=2048`, `win_size=2048`, `hop_size=512`, `num_mels=128`, `fmin=40 Hz`, `fmax=16000 Hz` |
| 隐藏维 / 注意力头 / FFN | `hidden_size=384`, `num_heads=6` (`head_dim=64`), `ffn_multiplier=4`, `kernel_size=15` |
| 网络层数（全层独立权重） | `encoder_layers=6`, `state_layers=3`, `phonator_layers=12`, `flow_layers=6` |
| Reflow 步数与微观激励 | `flow_steps=8`（Heun 求解），`source_filter_revision=3`（谐波残差预算 `0.25` + 有声周期锁相气声门控） |
| 优化器与精度 | `Muon_AdamW`（内部二维矩阵走 `Muon`，嵌入/归一化/一维参数与全部输出头走 `AdamW`），`BF16` SDPA |

正式配置仅保留 `configs/base.yaml`、`configs/variance.yaml`、`configs/acoustic.yaml`、`configs/dataset.yaml` 四份 YAML，不设置 cloud/local/XL 档。训练默认 `max_batch_size=48`、`max_batch_frames=50000`；波形窗与完整 8 步 Flow 终点各无放回抽取最多 2 条有效乐句，单条短批安全裁剪为 1 条。残差按总计 27 层缩放初始化，逐层 DropPath 最高 0.10，身份/FiLM 增量保持零初始化。

波形训练仅使用连续有效音频窗，内部缺失区间保留安全上下文；局部声码器复用整句声门相位。多卡时分别按两类目标的全局实际抽样句数归一，微批抽样由可恢复计数寻址。缓存读取同时核对顶层阶段与冻结生成阶段，禁止通过改写清单把预训练缓存冒充精调缓存。

| 500 音素 / 20 歌手 / 3 语言基准 | 总参数 | Muon 张量 / 参数 | AdamW 张量 / 参数 |
| --- | ---: | ---: | ---: |
| VAR | 124,830,029 | 237 / 124,013,952 | 401 / 816,077 |
| ACO | 129,226,648 | 260 / 128,462,976 | 392 / 763,672 |

`pretrain` 使用 `full_label + no_label`；`finetune` 仅使用符合质量条件的 `full_label`。正式训练共享 `data/binary/` 与三张身份表，分别读取 `index_pretrain.json` 和 `index_finetune.json`。

## 32 维物理状态、口腔动作直接投影与跨语种共享词表

### 1. 唯一 32 维物理状态契约（`basics/contract.py`）

`v3` 采用由 `RMVPE`、`checkpoints/vr` 谐噪分离同频段 STFT、原音频波形及外部辅助分析器（保留 `analyzer.onnx` 负责独有的声门接触商与口腔构音观测槽，配合 `quality_scores * valid_frames` 门控，严禁读取未训练的空输出头）直接支撑的 9 组共 **32 维物理状态**（不包含无直接真值支撑的四声区标签与主观具名控制轴）：

| 切片区间 | 维度 | 字段名 | 物理含义与监督来源 |
| --- | --- | --- | --- |
| `0..4` | 4 | `f0`, `base_cents`, `transition_cents`, `vibrato_cents` | `RMVPE` 连续线性基频与音符基准/过渡/颤音音分分解 |
| `4..7` | 3 | `voiced`, `voicing_probability`, `local_probability_mass` | `RMVPE` 基础清浊与 `pitch.onnx` 周期概率/局部概率集中度 |
| `7..9` | 2 | `vibrato_rate_hz`, `vibrato_extent_cents` | 音符内渐起绽放颤音速率（Hz）与幅度（音分），保留慢轮廓与动态耦合 |
| `9..10` | 1 | `egg_contact_quotient` | `analyzer.onnx` 独有声门接触商代理观测（按质量分数与有效帧加权） |
| `10..18` | 8 | `hf_harmonic_db_0..3`, `hf_aperiodic_db_0..3` | `checkpoints/vr` 分离出的 `harmonic` 与 `aperiodic` 两轨按 `6-20 kHz` 四子带同频段 STFT 直接计算（dB） |
| `18..25` | 7 | `onset_glide_cents`, `onset_attack_slope`, `onset_glottal_stiffness`, `onset_breathy_ratio`, `onset_balanced/breathy/glottal` | 音符/元音起始 `0-150 ms` 滑音斜率、响度爬升率、声门起音刚度、气起音比及兼容三态起音分布 |
| `25..28` | 3 | `dyn_log_rms`, `dyn_velocity`, `dyn_sf_ring` | 帧级对数能量包络、能量变化速度与 `2.4-4.5 kHz` 歌手共振峰相对中低频能量差（dB） |
| `28..32` | 4 | `jaw_lip_aperture`, `tongue_constriction_glide`, `pharyngeal_resonance_expansion`, `glottal_air_polarity` | 跨歌手局部去均值口腔动作直接投影连续轴（`[-1, 1]`），训练期配合 `{-1, 0, +1}` 三值运动极性监督 |

客观边界说明：上述由声学分析模型提取的构音描述子与接触商属于受有效掩码约束的**相对代理观测**，不等同于对新歌手做过临床解剖尺寸或真实硬件传感器校准；工程接口连通也不替代训练收敛后的听感验收。

### 2. 口腔动作直接投影优化与前端 `mouth_opening` 手柄

- **净唇口开度加权与圆唇闭合扣减**：参考 `R3MOE` 的净辐射开口建模思想，第 1 轴 `jaw_lip_aperture` 优先加权双唇垂直净距（`UL_y - LL_y`）与前唇气道槽位，并在双唇前突（`UL_x, LL_x`）与前唇收窄证据同时有效时扣除撮唇/圆唇闭合量，避免 `/u/`、`/m/` 及复合元音归韵时因下颌未全闭而高估有效辐射开度。低质量或无声几何帧通过 `oral_mask=False` 排除，有效死区 `0` 表示稳态而非强制闭嘴。
- **防“响度等于张嘴”伪相关的成对增益解耦**：`ACO` 训练以 `25%` 概率执行上限 `3 dB` 的同录音固定构音增益成对干预，在保持构音投影与音高不变的条件下监督 `Mel` 的对应增益变化，抑制模型将呼吸声压与张嘴开度混为同一自由度（推理与导出图不引入任何随机扰动）。
- **直观单轴别名 `mouth_opening`**：乐谱 `state` 支持用 `mouth_opening` 直接覆盖 `jaw_lip_aperture`（二者互斥）。默认按 `signed` 范围 `[-1, 1]` 解析；若使用 `[0, 1]` 归一化开度，显式写为 `{"range": "unit", "value": 0.4}` 或在折线字典中声明 `"range": "unit"`。

### 3. 全局音素与跨语种合并音素组

`configs/dataset.yaml` 顶层显式声明各语种词典（`zh`、`ja`、`en`、`ko`、`nan`、`yue`，其中英语使用 `dictionaries/dictionary-en.txt`，韩语使用 `dictionaries/dictionary-ko.txt`，粤语使用 `dictionaries/dictionary-yue.txt`）、`global_phonemes`（`[AP, SP, EP, GS, VF]`，不加语种前缀，全语种共享同一全局 ID）与 8 组 `merged_phoneme_groups`（基于词典真实音素通过并查集传递闭包将跨语种等价音素映射到同一共享正整数 Token ID，同时保留句级 `language_id` 区分语种韵律）。`ph_seq` 支持在同一条标注中显式混写 `lang/phone`（如 `en/iy`）跨语种前缀，未加前缀的裸音素默认归属当前句 `language`；全局音素禁止加前缀。`<pad>` 独占 `0`，模型 Embedding 维度严格按去重后的唯一 ID 数 `vocab_size` 构造，并在缓存、检查点与导出声库包（`phonemes.json`、`phonemes.meta.json`、`tables.json`）间双向校验。

## 歌手身份与身份强度

- **`speaker_strength = 0.0`**：使用该模型完整训练说话人表的**等权平均身份向量**。
- **`speaker_strength = 1.0`**：使用目标歌手的原始身份向量。
- **中间值 `(0.0, 1.0)`**：在等权平均底模与目标歌手之间线性插值，`ACO` 各层独立身份 FiLM 分支同步接收同一插值强度。

## 耦合波形学习（`coupled` VJP + `source_filter_revision: 3`）

- **打通声码器波形梯度**：波形损失不截断主干与频谱梯度。每步从批内选取有效乐句保留完整上下文计算 `8` 步 Heun `Reflow` 终点，裁取 `0.5-1.0 s` 中心窗经冻结 `PC-NSF-HiFiGAN` 反传 VJP，梯度同时优化粗 `Mel`、`Reflow` 终点与微观激励头。
- **窄带谐波谷底与声门锁相气声**：样本域联合监督 `256 / 512 / 1024 / 2048 / 4096` 五尺度 STFT、`2-10 kHz` F0 梳状谐波间谷底抑制（抑制谐波间隙噪声雾）、高频包络基频周期调制以及 `4x` 亚帧正峰/负峰/RMS 双极性宏观包络。`source_filter_revision=3` 将相位对齐声门脉冲谐波残差上限设为 `0.25`（零初始化起步），并对有声段噪声施加声门周期锁相调制门（清音帧强制关闭周期调制）。

## 环境与外部资产准备

### 1. 准备外部冻结模型（放置于项目内 `checkpoints/`）

请从文首 [参考项目与许可](#参考项目与许可) 对应上游获取模型并核对规格，按 `configs/base.yaml` 与 `configs/dataset.yaml` 相对路径放置：

- `checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/`：`model.ckpt`、`config.json` 及原始许可声明文件（`NOTICE.txt` / `NOTICE.zh-CN.txt`）。
- `checkpoints/rmvpe/model.pt`：`RMVPE` 音高提取权重。
- `checkpoints/vr/`：`model.pt` 与 `config.yaml`（`CascadedNet` 谐波/非周期分离权重，用于按同频段 STFT 精确提取 `6-20 kHz` 的 `hf_harmonic_db_0..3` 与 `hf_aperiodic_db_0..3` 高频实声及气声标签）。
- `checkpoints/analyzer/`：`analyzer.onnx`、`analyzer_metadata.json`、`pitch.onnx`、`pitch_metadata.json`（负责 `egg_contact_quotient`、4 轴口腔动作投影及周期置信门控；仅数据预处理与训练监督使用，部署推理不依赖）。
- `checkpoints/vocal2midi2/`（使用 `data/no_label` 无标签自动标注轨时必需）：`Qwen3-ASR-1.7B-dml`、`tifa-1.0-onnx`、`GAME-1.0.3-medium-onnx`、`kashi-g2p-onnx`、`pinyinASR`、`romajiASR`。

### 2. 安装 Python 环境与原生共享库

所有命令均在项目根目录下执行。安装脚本默认优先使用清华与阿里云 PyPI 镜像（PyTorch CUDA 轮子从官方源拉取）：

```powershell
# Linux / Windows 通用环境创建与依赖校验（Linux 推荐 CPython 3.12）
python -B -m scripts.setup_env --python <python解释器路径>

# 可选：使用 CPython 3.12 创建独立 CUDA ORT 跨解释器验真环境 env-ort
python -B -m scripts.setup_env --python <cpython312路径> --ort-gpu-only

# 使用无标签自动标注轨前，显式编译/准备 llama.cpp 原生共享库（放入 checkpoints/vocal2midi2/llama_runtime）
./env/Scripts/python.exe -B -m preprocessing.vocal2midi_setup --runtime-dir checkpoints/vocal2midi2/llama_runtime --build-jobs 1
```

注：若在 Windows + CPython 3.15 下使用本机自建环境，需预先准备对应 ABI 的本地 wheel（如 `onnxruntime` 与 `h5py`），再调用 `scripts/setup_env.ps1`。

### 3. 运行环境体检与工程总门禁

```powershell
./env/Scripts/python.exe -B -m scripts.doctor --check-cuda
./env/Scripts/python.exe -B -m unittest discover -s test -p 'test_v3_*.py' -v
./env/Scripts/python.exe -B -m scripts.preflight --run-tests --replay-deployment --finalize
```

## 双轨数据注册与二值化预处理

数据来源统一在 `configs/dataset.yaml` 中显式声明，分为两条物理轨道：

1. **完整标注轨（`data/full_label/<dataset_name>`，`label_mode: full_label`）**：包含原始音频目录与 `transcriptions.csv`（含 `name`、`ph_seq`、`ph_dur`、`ph_num`、`note_seq`、`note_dur` 等标准列，常规音素无需手工加语种前缀，句内混唱外语时可直接写 `lang/phone`）。
2. **无标签纯音频轨（`data/no_label/<dataset_name>`，`label_mode: no_label`，仅参与 `pretrain`）**：若目录下已自带与 `full_label` 同构的 `raw/transcriptions.csv` + `raw/wavs/`，预处理会自动跳过自动标注并直接复用该标注；若仅放入干声音频，则在切片前先对每首完整原曲按有声段积分响度（Gated LUFS，默认 `-19.0 LUFS`，配合 `-1.0 dBTP` 真峰值静态上限，零压缩限幅、零单切片拉升，完整保持微观波形正负不对称与宏观包络）做纯线性增益对齐，再调用 `Vocal2Midi 2.0` 流水线按呼吸前导与长段静音执行 **`12-36 s` 灵活乐句切片**（自然短句下限 `0.25 s`），完成歌词识别、词音素边界对齐与离散音符提取，最后由 `RMVPE` 提取连续线性 `F0`、由 `checkpoints/vr` 分离计算高频谐波/气声 STFT 标签。
3. **参数多样性与二值化增量增删改**：支持全局及单数据集级 `auto_labeling` 细粒度参数覆盖，自动记录同曲/同原录音紧邻前句 `prev_uid`；二值化缓存支持按数据集或 `uid` **增量新增（`--incremental`）、局部修改重算（`--update-dataset` / `--recompute-analysis-only`）、增量删除（`--remove-dataset` / `--prune-removed`）与离线紧缩（`--compact`）**，无需每次全量重新预处理。

```powershell
# 1. 只读扫描双轨目录的已注册/待注册状态（不猜测语种或个人身份）
./env/Scripts/python.exe -B -m scripts.binarize --scan-only

# 2. 批量注册无标签轨数据集（不带 --apply 可先预览候选配置）
./env/Scripts/python.exe -B -m scripts.register_datasets --label-mode no_label --language zh --speaker-template 'source:{dataset_name}' --stage pretrain --apply

# 3. 构建预训练特征缓存（写入 data/binary/pretrain，支持中断续跑）
./env/Scripts/python.exe -B -m scripts.binarize --stage pretrain --output data/binary/pretrain --cpu-threads 4

# 3b. 对已有二值化缓存做增量新增、单数据集参数重算、删除或碎片紧缩（免全量重跑）
./env/Scripts/python.exe -B -m scripts.binarize --stage pretrain --output data/binary/pretrain --incremental --cpu-threads 4
./env/Scripts/python.exe -B -m scripts.binarize --stage pretrain --output data/binary/pretrain --update-dataset <dataset_name> --cpu-threads 4
./env/Scripts/python.exe -B -m scripts.binarize --stage pretrain --output data/binary/pretrain --remove-dataset <dataset_name> --compact

# 4. 构建精调特征缓存（必须通过 --tables-dir 继承预训练完整词表与同曲目划分）
./env/Scripts/python.exe -B -m scripts.binarize --stage finetune --tables-dir data/binary/pretrain --output data/binary/finetune --cpu-threads 4
```

## 两阶段训练、恢复与可视化

VAR 和 ACO **各自累计 80,000 步**：0→50,000 为预训练，50,000→80,000 为精调。分界后只更新 30,000 次。切换数据索引并重建采样器，保留原模型、优化器动量、EMA、随机流及累计步；学习率和各项损失不再预热。无标签数据只进预训练。过程断点保存在 `work/checkpoints/`，验证通过的阶段终点权重发布到 `artifacts/weights/`。

### 单卡 BF16 VAR 紧凑训练

从当前版本根目录运行。先用 `--check` 实测变长注意力的前反向并核对入口、索引是否存在和训练门禁。该检查不加载语料或正式权重，不判断完整批次能否放入显存。

```powershell
./env/Scripts/python.exe -B -m scripts.train_var --stage both --check
# 确认数据、显存与门禁就绪后才运行下一行；只跑一段时用 pretrain 或 finetune。
./env/Scripts/python.exe -B -u -m scripts.train_var --stage both
```

- 使用共享目录的 `index_pretrain.json`、`index_finetune.json`。没有共享索引时兼容旧版阶段目录；只有一个共享索引时，缺少的阶段会报错。
- 仅独立 VAR、同卡验证、`compile: false`。PyTorch 提供变长 Flash Attention；可选 Triton 融合 RoPE、SwiGLU。Windows 以有界线程队列读取，`num_workers: 0` 可关闭后台读取。首次自动测量真实录音参考，之后按身份复用，仍逐句评估完整验证集并记录预览。
- 空目录从零开始；同阶段自动严格恢复 `latest.json`。从当前源码、同配置的本阶段普通断点首次切换时加 `--from-dense`，产生紧凑断点后去掉。不能将历史云端专用的迁移点当成本地通用断点。
- `both` 会核验预训练终点和 EMA 后继续精调。DDP、编译或带 ACO 联动的 VAR 验证仍走普通入口。

### 单卡 BF16 ACO 紧凑训练

在项目根执行。先备好已验收的 VAR 80k 终点（实际 PT、最新指针和绑定其摘要的 `accepted.json`）。预检会读取索引路径、训练门禁与教师文件摘要，实测变长注意力前反向；完整数据身份与优化器状态由启动时的 Trainer 再验。

```powershell
./env/Scripts/python.exe -B -m scripts.train_aco --stage both --check
./env/Scripts/python.exe -B -u -m scripts.train_aco --stage both
```

- 全程固定同一已验收的 80k VAR EMA。50k 验收 ACO 后继续 30k；原始参数与 EMA 各自延续。单独执行时将 `both` 换成 `pretrain` 或 `finetune`。
- ACO 每 1,000 步保存，按累计步数在 10k、20k、30k、40k、50k、60k、70k、80k 进行全量 EMA 验证。50k 与 80k 必须通过阶段验收。`--check` 会列出两阶段的验证与保存间隔。VAR 仍每 2,000 步验证。
- 验证频率属于断点配置。已有旧频率的运行应先用原配置严格恢复，再显式迁移；`--from-dense` 只切换执行方式，不会放宽配置校验。
- 加速入口在后台锁页预取启动前录制 CUDA 图。训练短窗的 7 项波形损失按真实掩码计权，反向重放时为两句分别恢复输入；物理指标和全量验证沿用独立评估路径。只在 384d、至少 30 GiB 且有足够激活预算时，才从帧级预算中拨出空间以保留短音素序列的激活，32 GiB 档两个阶段统一采用 3,000 帧主干、600 帧终点、1,200 个音素位置的免重算上限。
- 当前阶段从**普通完整断点**首次切换时加 `--from-dense`，下一次从紧凑断点恢复时去掉。若正在精调，使用 `--stage finetune`。同一运行目录同时只能有一个训练器。
- 单卡同设备验证，`compile: false`。保留整句八步积分、coupled 波形梯度和全验证集逐句统计。仅跳过尾部补齐计算；遇到句内空洞按原时轴执行。显存充足时双句积分自动使用 CUDA 图，其余情况按预算重算，实际参数记录在阶段目录的 `aco_packed_*.json`。
- 用 `test.test_v3_training_speed_benchmark --task acoustic --frames 192 --mixed-lengths` 配合 `--output work/aco_speed/dense.json` 做合成短批对照；加上 `--packed` 并另选输出文件测紧凑路径。测速不启动正式训练。

- **跨句情绪衔接短前文滑窗与 `0-4 s` 只读增强**：相邻乐句可拼入上一句末尾 `2-4 s` 作为只读上下文（参与自注意力编码，通过 `loss_frame_mask` / `loss_token_mask` 完全排除在 loss 之外），获取跨句呼吸与强弱情绪承接而避免整曲自注意力算力灾难。训练期启用 `0-4 s` 只读前窗数据增强（默认 `25%` 概率 `0 s` 保底无前文推理，其余优先取真实相邻前句 `2-4 s` 或**同一歌手同一音色**样本末尾 `0.5-4 s`），并在前窗与本句之间自动插入 `0.15-0.30 s` 的全局静音 `"SP"`（前窗与 `"SP"` 均只读不计损）。
- **ACO 物理状态输入微高斯抖动**：在 `ACO` 训练前向时，保持目标音频、目标 `Mel`、宏观包络目标与主 `f0` / `voiced`（含 `state[0..4]`）100% 纯净不动，仅对喂给 `ACO` 的其余物理状态输入（如 `hf_*`、`egg`、`dynamics`、`oral_projection` 等）在编码空间 `[-1, 1]` 内施加 `std = 0.01-0.02` 的极轻微高斯抖动并夹回 `[-1, 1]`（验证与推理关闭），提升 `ACO` 对上游 `VAR` 预测微小偏差的鲁棒性与气声细腻度。

### 普通训练入口与恢复

同一任务两个阶段只换数据。两版保留各自的基础学习率与预热设置，本版为 1.5e-4 / 2,500 步。预热仅在整条曲线开始时执行。50k 切换时完整接续，不能把旧版重置过时钟的断点当作连续训练断点。精调可用 `--target-speaker` 收窄数据，完整身份表必须相同。同阶段续训用 `--resume`，不与首次换库的 `--init-checkpoint` 同时指定。

VAR 额外按实唱音分、力度和高频轨迹学习。ACO 两阶段采用相同的逐句随机选择：录音条件比例降到 20% 后，约 40% 使用教师状态配可靠录音音高，约 40% 保留全部预测。未测轴和前窗回退教师预测。粗 Mel 监督整帧谱能与 16 带谱形，单步外推复用流匹配速度，八步终点与波形仍独立反传。验证、试听和推理只使用预测条件。

```powershell
# VAR：两个数据集顺序训练，各自验收，累计至 80k。
./env/Scripts/python.exe -B -m scripts.train --config configs/variance.yaml --stage pretrain --dry-run
./env/Scripts/python.exe -B -m scripts.train --config configs/variance.yaml --stage pretrain
./env/Scripts/python.exe -B -m scripts.train --config configs/variance.yaml --stage finetune --init-checkpoint work/checkpoints/variance/pretrain/latest.json

# ACO：确认 VAR 最终 EMA 已验收后，两段使用同一个教师。
$finalVar = 'work/checkpoints/variance/finetune/latest.json'
./env/Scripts/python.exe -B -m scripts.train --config configs/acoustic.yaml --stage pretrain --variance-checkpoint $finalVar
./env/Scripts/python.exe -B -m scripts.train --config configs/acoustic.yaml --stage finetune --init-checkpoint work/checkpoints/acoustic/pretrain/latest.json --variance-checkpoint $finalVar

# VAR 与 ACO 各一个 run。VAR 只显示标量和图像，ACO 另有 GT、DIFF、AUX 音频。
./env/Scripts/python.exe -B -m scripts.tensorboard --logdir work/checkpoints --port 6006
```

## 三图 ONNX 导出与乐谱合成推理

### 1. 导出 `chaosinger.v3.onnx.v1` 三图包与 CUDA ORT 验真

正式 `384d` 三图默认采用单文件内联 `model.onnx`（`external_data: []`，单模型约499–517 MB且小于 `2 GiB`；可选 `--external-data`），在暂存目录内完成 PyTorch 与 ORT 动态形状逐值校验及 SHA 清单签名后原子发布（输出目录必须是 `artifacts/export/` 下尚不存在的新路径）：

```powershell
# 一次性导出配对核验后的完整声库（对齐 v2 格式：var/、aco/、vocoder/、config.yaml、.emb/base.emb 与 suite.json）
./env/Scripts/python.exe -B -m scripts.export --variance-checkpoint work/checkpoints/variance/finetune/latest.json --acoustic-checkpoint work/checkpoints/acoustic/finetune/latest.json --out artifacts/export/YourSinger_suite

# 可选：跨解释器验证 CUDAExecutionProvider 零计算节点回退与数值等价
./env-ort/Scripts/python.exe -B -m deployment.ort_validate --package artifacts/export/YourSinger_suite/var --output work/reports/variance_cuda_report.json --provider cuda
./env-ort/Scripts/python.exe -B -m deployment.ort_validate --package artifacts/export/YourSinger_suite/aco --output work/reports/acoustic_cuda_report.json --provider cuda
./env-ort/Scripts/python.exe -B -m deployment.ort_validate --package artifacts/export/YourSinger_suite/vocoder --output work/reports/vocoder_cuda_report.json --provider cuda
```

### 2. 乐谱推理（`scripts.infer`）

参照 [samples/example_score.json](samples/example_score.json) 准备 `schema_version=3` 乐谱（支持词典 `lyric` 查表或显式 `phonemes`、延音 `tie`、元音拍点 `vowel_index`、辅音前借 `consonant_lead`，以及 `state` 内任意物理轴或 `mouth_opening` 折线覆盖），可通过三图 `suite`、独立 ONNX 目录或原生 PyTorch 检查点直接合成 `44.1 kHz` WAV：

```powershell
# 使用导出的三图 suite 包推理（--device 支持 cpu 或 cuda）
./env/Scripts/python.exe -B -m scripts.infer --suite artifacts/export/YourSinger_suite --score samples/example_score.json --output work/infer/example.wav --device cpu --overwrite

# 或直接读取已训练的原生 PyTorch 检查点推理
./env/Scripts/python.exe -B -m scripts.infer --variance-checkpoint work/checkpoints/variance/finetune/latest.json --acoustic-checkpoint work/checkpoints/acoustic/finetune/latest.json --score samples/example_score.json --output work/infer/example_native.wav --device cuda --overwrite
```

更多详细命令行参数表与状态编辑细则见 [use.md](use.md)。

## 目录结构（公开路径）

| 路径 | 用途 |
| --- | --- |
| `basics/` | `schema_version=3` 严格配置、32 维物理状态契约、跨语种音素策略与 `mouth_opening` 别名定义 |
| `modules/` | `384d` 全独立层 `VarianceSinger`、`AcousticSinger`、`CascadedNet` VR 谐噪分离、`Muon_AdamW` 优化器与冻结声码器封装 |
| `preprocessing/` | 双轨数据注册、`12-36s` 灵活自动标注、`RMVPE` 与 `VR` 高频分离提取、口腔动作投影与可增量增删改双文件缓存 |
| `training/` | 帧预算采样、`0-4s + SP` 只读前窗增强、ACO 状态微抖动、32 维物理与耦合波形损失及严格事务断点恢复 |
| `inference/` | `schema_version=3` 乐谱规划、物理轨迹覆盖、原生 PyTorch 推理与三图 ONNX 推理 |
| `deployment/` | 默认单文件内联 ONNX 导出（可选外部权重）、公开声库元数据生成与跨解释器 CPU/CUDA ORT 验真 |
| `configs/` | `base.yaml`、`variance.yaml`、`acoustic.yaml` 与 `dataset.yaml` |
| `dictionaries/` | 多语种发音词典文本 |
| `scripts/` | 环境安装、体检预检、数据登记、二值化、训练、TensorBoard、导出、推理与云端同步命令行入口 |
| `samples/` | `schema_version=3` 示例乐谱（`samples/example_score.json`） |
| `test/` | `test_v3_*.py` 单元与全链路契约测试套件 |
| `data/`、`checkpoints/`、`artifacts/` | 原始双轨语料与二值化缓存（`data/binary`）、外部冻结模型及运行库、训练完成的权重与导出声库目录（公开仓库仅含 `.gitkeep`） |

## 云端同步

本地正式开发根为 `v3-flash`，云端按用户确认原位同步到现有 `/root/autodl-tmp/Chaosinger-v3-flash`。`scripts.sync_cloud` 与独立解包器共用固定目录，先校验当前本地总门禁，再逐文件验真；保留云端语料、冻结输入模型、环境与 `checkpoints/vocal2midi2/llama_runtime`。同步后运行体检、双阶段扫描和非重型回归，不自动启动训练。操作命令见 [use.md](use.md)。

## 已知限制汇总

- 本仓库不分发任何音频语料、预训练/自训模型权重、ONNX 声库文件或二进制运行库归档；使用前必须自行按上游许可准备外部模型与运行环境。
- `254.06M` 全独立层规格面向大显存 GPU（如 32 GB 级或以上显卡及多卡 DDP）设计，只保留这一种结构；本机短窗工程前后向不代表48/50000正式批预算的显存或吞吐已验收。
- 32 维状态中的声门接触商、高频能量及 4 轴口腔动作投影均属于由声学模型提取的受掩码约束相对代理量，不代表跨歌手解剖绝对尺度或临床生理真值；工程与数值门禁通过不替代正式训练后的听觉质量验收。
