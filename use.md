# Chaosinger v3-flash 操作指令

> Flash 目录约定：仅正式训练达到 `max_steps` 时发布 `artifacts/weights/` 下的最终 PT；声库导出到 `artifacts/export/`。续训断点、日志、门禁、验证导出和推理样音均在 `work/`，正式特征缓存位于 `data/binary/`。

本文档是 Chaosinger v3 的唯一正式操作手册。所有本机命令必须在 `v3-flash` 项目根目录执行（云端原位使用现有 `Chaosinger-v3-flash`），所有输入参数与输出路径一律使用项目内相对路径（Windows 主环境使用 `./env/Scripts/python.exe`，CUDA ORT 独立验证环境使用 `./env-ort/Scripts/python.exe`，Linux 云端使用 `./env/bin/python`）。优先执行 [docs/SPEC_V3_FLASH.md](docs/SPEC_V3_FLASH.md)，基础物理契约历史见 [docs/SPEC_V3.md](docs/SPEC_V3.md)，整体说明见 [README.md](README.md)。

## 1. 版本契约、模型规格与目录边界

1. **版本与状态硬隔离**：配置、特征缓存、检查点与乐谱统一声明 `schema_version: 3`，模型内置持久化标量 `_chaosinger_contract_revision = 3`，ONNX 部署接口标识为 `chaosinger.v3.onnx.v1`。状态空间采用 `basics/contract.py` 定义的唯一 **32 维物理状态**（不包含四声区 `registration` 与无标签主观控制轴，严禁读取 `analyzer.onnx` 中未训练的空输出头），任何 `v2` 权重、19 维状态缓存与历史迁移参数均被严格拒绝。
2. **唯一正式模型规格**：`hidden_size: 384`、`num_heads: 6`、`ffn_multiplier: 4`、`encoder_layers: 6`、`state_layers: 3`、`phonator_layers: 12`、`flow_layers: 6`，全部层独立权重。按 500 唯一音素 ID、20 歌手、3 语言基准计数，`Variance` 为 `124,830,029` 参数，`Acoustic` 为 `129,226,648` 参数，合计 `254,056,677` 参数（约 `254.06M`）。全流程统一使用该单一规格，正式训练面向云端 RTX 5090 32GB 或多卡 DDP。
3. **只读输入与 `artifacts/` 产物隔离**：`../v2` 与 `../v3` 保持只读归档零改动；本项目 `data/full_label`、`data/no_label` 与 `checkpoints/`（含冻结 PC-NSF 声码器、RMVPE、`checkpoints/vr` 谐波/非周期分离模型、两张分析 ONNX 与 `vocal2midi2` 自动标注模型）仅作为只读输入；二值化特征缓存写入 `binary_data_dir`（默认 `data/binary/`），`artifacts/` 仅用于存放训练完成的检查点、导出声库与权重。

正式配置只保留 `base.yaml`（公共默认）、`variance.yaml`、`acoustic.yaml` 与 `dataset.yaml`（注册/词表/双轨），均在 `configs/`。默认批预算 `max_batch_size=48`、`max_batch_frames=50000`；`waveform_samples=2` 与 `flow_endpoint_samples=2` 无放回抽样，按实际有效乐句数裁剪，B=1 安全。

预训练默认用 `data/full_label + data/no_label`；精调默认只用 `data/full_label`。完整标注（`full_label`）默认参与 `pretrain` 与 `finetune` 两阶段；无标签轨（`no_label`）仅参与 `pretrain` 且禁止精调。`scripts.binarize` 不传 `--output` 时自动选择 `data/binary/<stage>`；训练切阶段时对应切换默认 `prepared_dir`，自定义目录和显式 `--manifest` 优先。

## 2. 环境准备、原生运行库与本地总门禁

### 2.1 创建或修复真实运行环境

依赖安装默认优先走清华与阿里云 PyPI 镜像（PyTorch CUDA 轮子走官方 `cu132` 固定源），所有环境直接建在项目真实目录，严禁放入虚拟沙箱：

```powershell
# Windows PowerShell 5.1 创建或修复主环境 env
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/setup_env.ps1 -PythonPath ./runtime/python315/python.exe

# 使用 CPython 3.12 创建独立 CUDA ORT 跨解释器验真环境 env-ort（不改动主 env）
python -B -m scripts.setup_env --python <cpython312路径> --ort-gpu-only

# Linux 云端创建独立 CPython 3.12 主环境（有卡验收时追加 --check-cuda）
python3.12 -B -m scripts.setup_env --python python3.12
```

### 2.2 准备无标签轨 `llama.cpp` 原生运行库

无标签纯音频自动标注中的 `Qwen3-ASR-1.7B-dml` GGUF 解码依赖 `checkpoints/vocal2midi2/llama_runtime` 原生共享库。首次使用自动标注前显式执行一次构建/拉取（Linux 低内存或无卡环境保持 `--build-jobs 1` 防止编译被杀）：

```powershell
./env/Scripts/python.exe -B -m preprocessing.vocal2midi_setup --runtime-dir checkpoints/vocal2midi2/llama_runtime --build-jobs 1
```

### 2.3 环境只读体检与本地七项总门禁封口

`training/runner.py` 在正式训练和云端同步前强制校验 `work/v3_gates/local_acceptance.json` 的七项门禁（`unit`、`waveform_gradient`、`onnx_cpu`、`onnx_cuda`、`external_data`、`rmvpe`、`auto_label`）及全树 `source_identity`（覆盖 `requirements.txt`、核心目录 `.py/.yaml/.ps1` 与 `dictionaries/*.txt`）。任何受控源码或词典修改后，必须重新跑通总门禁封口：

```powershell
# 1. 环境、32维契约、冻结声码器规格与 CUDA BF16 算力体检
./env/Scripts/python.exe -B -m scripts.doctor --check-cuda

# 2. 运行全套 v3 单元测试
./env/Scripts/python.exe -B -m unittest discover -s test -p 'test_v3_*.py' -v

# 3. 运行完整测试、CPU 前向重放正式三图并签发 local_acceptance.json（不启动训练）
$env:CHAOSINGER_V3_CUDA_ORT = '1'
./env/Scripts/python.exe -B -m scripts.preflight --run-tests --replay-deployment --finalize
```

## 3. 双轨数据注册、跨语种共享词表与二值化预处理

### 3.1 双轨目录与跨语种词表契约（[configs/dataset.yaml](configs/dataset.yaml)）

- **双轨物理路径**：
  - 完整标注轨：`data/full_label/<dataset_name>`（配置项 `label_mode: full_label`）。
  - 纯音频无标签轨：`data/no_label/<dataset_name>`（配置项 `label_mode: no_label`，仅参与 `pretrain`；若目录下已自带完整 `raw/transcriptions.csv` + `raw/wavs/`，可直接复用而不触发自动标注；若为纯音频，则切片前先对整首原曲按 ITU-R BS.1770 有声段 Gated LUFS 执行纯线性标量增益对齐，默认 `loudness_norm_enabled: true`、`target_lufs: -19.0`、`peak_ceiling_dbfs: -1.0` 真峰值静态上限、`max_gain_db: 18.0`，严禁单切片级标准化或压缩限幅，100% 保持微观/宏观波形与句间动态；随后调用本地 `Slicer -> Qwen3-ASR/pinyinASR/romajiASR/kashi-g2p -> TiFA -> GAME`，按呼吸前导与长段静音灵活生成 **`12-36 s` 乐句切片**，目标合并下限 `target_min_seconds: 12.0`、灵活上限 `maximum_seconds: 36.0`、长静音隔断 `long_silence_seconds: 1.2`、呼吸前导保护 `breath_lead_seconds: 0.12`、自然短句下限 `0.25 s`，支持全局与单数据集条目级 `auto_labeling` 细粒度参数覆盖，输出二值化特征至 `binary_data_dir`（默认 `data/binary/`），`artifacts/` 仅放置训练完成的声库与权重）。
- **音高、VR 高频谐噪分离与生理构音观测策略**：两轨的连续线性 `F0` 与基础 `voiced` 一律由 `RMVPE` 提取；32 维状态中的 8 维高频标签 `hf_harmonic_db_0..3` 与 `hf_aperiodic_db_0..3`（`6-20 kHz` 四子带，以及 150 ms 起音中的高频谐噪差）统一由 `checkpoints/vr`（`CascadedNet`）分离出的 `harmonic` 与 `aperiodic` 两轨直接按同频段 STFT 计算（接口、32 维契约哈希与导出格式保持不变）；保留 `analyzer.onnx` 负责其独有的 `egg_contact_quotient` 与 4 轴口腔相对动作投影（含双唇净开度加权及圆唇闭合扣减）及 `{-1, 0, +1}` 极性标签，`pitch.onnx` 负责周期清晰度辅助门控。原始 WAV 默认要求单声道；多声道录音仅在来源显式配置 `channel_policy: mean` 时于读入阶段等权转单声道再重采样，不改写原文件。
- **全局音素与跨语种合并音素组**：
  - `dictionaries` 为 `zh`、`ja`、`en`、`ko`、`nan`、`yue` 分别绑定词典。英语、韩语和粤语分别使用 `dictionaries/dictionary-en.txt`、`dictionaries/dictionary-ko.txt` 和 `dictionaries/dictionary-yue.txt`。`ph_seq` 支持句内混写 `lang/phone`，全局符号 `[AP, SP, EP, GS, VF]` 不加前缀。
  - `merged_phoneme_groups` 默认有 8 组。粤语共享 `i/s/m/f/n/l/w`，韩语共享 `i/m/n/w`。韩语收音 `M`、`N`、`L` 等保留大写和独立 ID。变更分组后应重新二值化，不能直接沿用旧词表的检查点。
  - `global_phonemes`（`[AP, SP, EP, GS, VF]`）在词表中不带语种前缀，全语种共享同一全局 Token ID。
  - `merged_phoneme_groups`（兼容 `lang/phone` 与 `lang:phone`）通过并查集传递闭包将跨语种等价音素映射到**同一个共享正整数 ID**，同时保留句级 `language_id` 区分语种韵律。`<pad>` 独占 `0`，模型 Embedding 行数严格按去重后的 `vocab_size = len(set(vocabulary.values()))` 构造。

### 3.2 扫描与批量登记数据来源

扫描器只发现双轨根目录下的 `<dataset_name>`，绝不按文件夹名猜测语种或真实歌手身份。省略 `--apply` 先预览候选配置并执行完整性校验，确认无误后加 `--apply` 原子写入 `configs/dataset.yaml`：

```powershell
# 只读扫描 data/full_label 与 data/no_label 的已登记/待登记状态
./env/Scripts/python.exe -B -m scripts.binarize --scan-only

# 批量登记无标签轨待注册目录（不带 --apply 为只读预览；加 --apply 正式落盘）
./env/Scripts/python.exe -B -m scripts.register_datasets --label-mode no_label --language zh --speaker-template 'source:{dataset_name}' --stage pretrain --apply

# 登记指定完整标注目录（默认参与预训练与精调）
./env/Scripts/python.exe -B -m scripts.register_datasets --label-mode full_label --dataset-name opencpop --speaker opencpop --language zh --stage pretrain --stage finetune --apply
```

| `scripts.register_datasets` 参数 | 说明 |
| --- | --- |
| `--config` | 数据注册配置文件相对路径，默认 `configs/dataset.yaml`。 |
| `--label-mode` | 必填，`full_label` 或 `no_label`。 |
| `--dataset-name` | 可重复，仅登记指定子目录；省略时批量处理该轨全部待登记目录。 |
| `--speaker` / `--speaker-template` | 二选一：固定训练身份名，或含 `{dataset_name}` 的显式身份模板。 |
| `--language` | 显式语种（须有词典；已标注可用 `ko`、`nan` 等，纯音频另受自动标注语种限制），也可由 `--metadata-template` 提供。 |
| `--metadata-template` | 复用 `configs/dataset.yaml` 中 `registration_templates` 下的身份、语种与歌曲分组规则。 |
| `--stage` | 可重复，`pretrain` 或 `finetune`（完整标注默认两阶段，自动标注默认仅 `pretrain`）。 |
| `--quality-tier` | `standard`（默认）或 `high`；精调仅要求 `full_label`（支持 `standard` 与 `high`）。 |
| `--apply` | 校验通过后原子替换 YAML；省略时仅输出 JSON 预览结果。 |

### 3.3 生成预训练与精调二值特征缓存

`scripts.binarize`（与 `scripts.prepare_analysis` 同入口）生成带 SQLite 事务、同源相邻前句 `prev_uid` 拓扑与分层 SHA256 绑定（核心特征契约 `core_producer_sha256` + 单样本 `item_input_sha256`）的 `features.data`、`analysis.data`、`tables.json` 与 `manifest.json`。除了中断续跑外，还支持对已生成的二值化文件直接做**增量新增、局部修改重算、按数据集/样本删除与离线碎片紧缩**，调整单个数据集的自动标注或分析参数时无需全量重跑预处理。

```powershell
# 小样本快速连通性核验（显式限制条数）
./env/Scripts/python.exe -B -m scripts.binarize --stage pretrain --limit 2 --output work/read_only_original_audio_gate

# 正式预训练全量二值化缓存
./env/Scripts/python.exe -B -m scripts.binarize --stage pretrain --output data/binary/pretrain --cpu-threads 4

# 增量增删改与局部重算（无需全量重跑未改动的数据集）
./env/Scripts/python.exe -B -m scripts.binarize --stage pretrain --output data/binary/pretrain --incremental --cpu-threads 4
./env/Scripts/python.exe -B -m scripts.binarize --stage pretrain --output data/binary/pretrain --update-dataset <dataset_name> --cpu-threads 4
./env/Scripts/python.exe -B -m scripts.binarize --stage pretrain --output data/binary/pretrain --recompute-analysis-only --cpu-threads 4
./env/Scripts/python.exe -B -m scripts.binarize --stage pretrain --output data/binary/pretrain --remove-dataset <dataset_name> --compact

# 正式精调二值化缓存（必须通过 --tables-dir 继承预训练完整词表与同歌曲 train/valid 划分）
./env/Scripts/python.exe -B -m scripts.binarize --stage finetune --tables-dir data/binary/pretrain --output data/binary/finetune --cpu-threads 4
```

精调缓存强制继承预训练的 `vocabulary`、`languages`、`global_phonemes`、`merged_phoneme_groups` 与同曲目 `split_policy`，任何音素或语种 OOV 均直接拒绝；仅允许在 `speakers` 表末尾按名称追加新歌手，既有歌手行号保持不变。

### 3.1 GPU 并行二值化与断点续跑

在已配置 CUDA 的项目环境中，给 `scripts.binarize` 增加 `--cuda-workers 9 --cpu-threads 1`，让双图分析、RMVPE PT 和 VR 各用一份 GPU 模型。数字 9 是 CPU 后处理进程数，按机器资源调整；默认值 0 仍走原串行入口。每批数据块经落盘读回验签后统一提交，进度以 SQLite 已提交记录为准。中途的 JSON 只是快照，需等待最终 `complete: true` 及 `prepare_report.json`。同一缓存每次只启动一个写入任务。

已有完整自动标注报告时，可在项目根用以下命令逐阶段复核并续作；复用要求当时的运行库设置、词典、真实原音、标注配置和模型仍一致。纯追加时只在预训练命令加 `--append`，保留原有 UID 和分组。源音或本条标注改变时会中止，不能按名称强行复用。精调逐条检查阶段许可、输入和生产绑定后，在独立缓存中写入匹配的双块并重新校验。

```bash
env/bin/python -B -u -m scripts.prepare_published --stage pretrain --cuda-workers 9
env/bin/python -B -u -m scripts.prepare_published --stage finetune --cuda-workers 9
```

## 4. 两阶段训练、在线教师条件与恢复

### 4.1 训练范式与默认调度契约

1. **先完成 VAR，再训练 ACO**：同一任务的预训练与精调共用优化器、EMA、随机流、学习率和监督时钟，50k 只换数据索引并重建采样器。两段 ACO 共用已验收的最终 VAR 80k EMA，在线计算条件，不回写缓存。
2. **波形耦合与开口解耦**：`Acoustic` 固定采用 `waveform_gradient_mode: coupled`，粗 `Mel`、真实 `8` 步 Heun `Reflow` 终点与 12 维 `source_filter_revision: 3` 微观激励头（谐波残差上限 `0.25` 加有声周期锁相气声调制门，清音帧 `alpha = 0`）共同接收冻结 `PC-NSF` 声码器的反传梯度；每步抽样 `0.5-1.0 s` 中心窗施加五尺度 STFT（`256..4096`）、`2-10 kHz` F0 梳状谐波谷底抑制、高频周期包络与 `4x` 亚帧双极性宏观包络损失，并以 `25%` 概率执行上限 `3 dB` 的固定构音增益成对干预防止把音量误学成张嘴。
3. **跨句只读短前文滑窗、`0-4 s + SP` 数据增强与 ACO 状态微高斯抖动**：
   - **相邻句 `2-4 s` 只读短前文与训练 `0-4 s + SP` 增强**：相邻乐句前拼入上一句末尾 `2-4 s` 作为只读上下文（参与自注意力编码，通过 `loss_frame_mask` / `loss_token_mask` 严格排除在一切 loss 与声码器短窗之外），低成本获取跨句呼吸与强弱情绪承接。训练期默认以 `25%` 概率取 `0 s` 前文（保底无前文推理），其余优先取相邻前句 `2-4 s` 或**同一歌手同一音色**（同 `speaker_id` 且同 `dataset_name`）样本末尾 `0.5-4 s`，并在前窗与本句间自动插入 `0.15-0.30 s` 的静音 `"SP"`（前窗与 `"SP"` 均只读不计损）。
   - **ACO 物理状态输入微抖动**：在 `ACO` 训练前向时，保持目标音频、目标 `Mel`、宏观包络目标与主 `f0` / `voiced`（含 `state[0..4]`）100% 纯净不动，仅对喂给 `ACO` 的其余物理状态轴（如 `hf_*`、`egg`、`dynamics`、`oral_projection` 等）在编码空间 `[-1, 1]` 内施加 `std = 0.01-0.02` 的极轻微高斯抖动并夹回 `[-1, 1]`（验证与导出推理关闭）。
4. **优化器、学习率与断点轮换**：
   - 优化器固定 `Muon_AdamW`（内部二维矩阵走 `Muon`，所有一维参数、嵌入层、归一化与全部输出头严格走 `AdamW`）。
   - 两阶段连续使用同一日程，起始配置为 `learning_rate: 1.5e-4`、`warmup_steps: 2500`。仅从零启动时预热一次。
   - 调度器为 `warmup_step`：前 `20,000` 步沿固定 `100,000` 步参考余弦缓降，之后每 `5,000` 次优化器更新乘 `0.8`，渐近趋于 `0`。
   - 每 1,000 步保存完整断点，VAR 每 2,000 步、ACO 每 10,000 步全量 EMA 验证。50k 和 80k 均须验收。

### 4.2 完成 VAR 的两个阶段

在项目根执行，Linux 将 `./env/Scripts/python.exe` 改为 `./env/bin/python`。预检只核对数据与模型结构。下面演示普通训练入口；单卡 BF16 紧凑入口见 [README](README.md)。

```powershell
./env/Scripts/python.exe -B -m scripts.train --config configs/variance.yaml --stage pretrain --dry-run
./env/Scripts/python.exe -B -m scripts.train --config configs/variance.yaml --stage pretrain
# 50k 完整验收后，首次切换索引。精调仍用原始模型和原优化器，EMA 独立延续。
./env/Scripts/python.exe -B -m scripts.train --config configs/variance.yaml --stage finetune --init-checkpoint work/checkpoints/variance/pretrain/latest.json
```

### 4.3 固定最终 VAR，依次训练 ACO 的两个阶段

同一模型从 50k 到 80k 追加 30k 次更新。精调可通过重复的 `--target-speaker` 过滤样本，保留完整歌手表。使用 `scripts.train_pipeline` 时把 `--config configs/acoustic.yaml` 换为 `--task acoustic`，其他参数相同。

```powershell
$finalVar = 'work/checkpoints/variance/finetune/latest.json'
./env/Scripts/python.exe -B -m scripts.train --config configs/acoustic.yaml --stage pretrain --variance-checkpoint $finalVar
./env/Scripts/python.exe -B -m scripts.train --config configs/acoustic.yaml --stage finetune --init-checkpoint work/checkpoints/acoustic/pretrain/latest.json --variance-checkpoint $finalVar
```

### 4.4 同阶段严格续训（Resume）

同阶段中断后恢复训练时：**严禁**再传 `--init-checkpoint`（首次交接与同阶段续训互斥）。当目标 `output_dir` 下已存在 `latest.json` 时，直接重跑不含 `--init-checkpoint` 和 `--dry-run` 的原阶段命令即可自动按内嵌配置恢复，或用 `--resume` 显式指定保留的检查点路径：

```powershell
# 预训练同阶段严格续训
./env/Scripts/python.exe -B -m scripts.train --config configs/variance.yaml --stage pretrain --manifest data/binary/index_pretrain.json --resume work/checkpoints/variance/pretrain/latest.json

# 精调同阶段严格续训（自动从已保存断点恢复初始父来源与 target_speakers，勿再传 --init-checkpoint）
./env/Scripts/python.exe -B -m scripts.train --config configs/acoustic.yaml --stage finetune --manifest data/binary/index_finetune.json --variance-checkpoint work/checkpoints/variance/finetune/latest.json --resume work/checkpoints/acoustic/finetune/latest.json
```

| `scripts.train` 参数 | 说明 |
| --- | --- |
| `--config` | 必填，`configs/variance.yaml` 或 `configs/acoustic.yaml`。 |
| `--overlay` | 可重复，按需叠加自定义硬件执行配置 YAML。 |
| `--stage` | `pretrain` 或 `finetune`，选择阶段索引、累计步数区间和输出目录。 |
| `--manifest` | 已封口的阶段索引相对路径；默认读取共享目录中的对应索引。 |
| `--resume` | 同阶段严格恢复的 `.pt` 或 `latest.json` 相对路径；与 `--init-checkpoint`、`--dry-run` 互斥。 |
| `--init-checkpoint` | 仅 `finetune` 首次启动使用，指向同任务 `pretrain` 父检查点或 `latest.json`。 |
| `--init-weights` | 正式训练省略此项，使用原始模型并延续 EMA；不能用 EMA 覆盖原始模型重新启动。 |
| `--target-speaker` | 可重复，仅 `finetune` 可用，筛选参与曝光的目标歌手完整名称。 |
| `--variance-checkpoint` | 仅 `acoustic` 任务可用且必需，两段绑定同一最终 `Variance` 教师检查点。 |
| `--dry-run` | 只读核验阶段、数据集、目标歌手筛选与模型参数量，不加载权重、不更新参数。 |

## 5. TensorBoard 监控与预览视图

训练事件写在 `work/checkpoints/<task>/<stage>/tensorboard`。从项目根按下方命令启动 `scripts.tensorboard`，每个有日志的任务显示为一个 run。预训练保留原标签，精调加 `finetune/` 前缀。各阶段分别读取原始步数和断点恢复记录。分组使用默认的 Python 读取器，直接启动官方 TensorBoard 或显式切换快速读取器时使用原目录布局。

- `VAR` 只显示标量和图片。默认每 4,000 步在验证时为前 5 条固定样本各画 12 张对照图，包括时长、音高、清浊和 9 组发声状态。缺测参考断线，清浊阈值取模型实际配置。旧日志中的 VAR 音频也会隐藏。
- `ACO` 显示标量、同窗 Mel 对照图和 `gt` 原音、`diff` 精细合成、`aux` 粗谱合成。声学试听依赖 `val_with_vocoder`。只有产生可用音频事件后才显示 Audio。

验证预览受 `tensorboard_media_interval` 与 `num_valid_plots` 控制。按 `preview/sample_00` 等样本编号折叠查看，历史标量日志不会自动补图。旧版 ACO 单独镜像升级后需使用新的输出目录，以便重新纳入曾被过滤的 Mel 图。

```powershell
# 启动增强版 TensorBoard 查看全部阶段与任务曲线及试听
./env/Scripts/python.exe -B -m scripts.tensorboard --logdir work/checkpoints --port 6006

# 可选：将 ACO 原始事件目录增量镜像为仅保留核心 Scalar 与最新预览的轻量展示目录
./env/Scripts/python.exe -B -m scripts.tensorboard_view --source work/checkpoints/acoustic/pretrain/tensorboard --out work/tensorboard_view/acoustic_pretrain --poll-seconds 5
```

## 6. 三图 ONNX 导出与跨解释器 ORT 验真

`scripts.export` 负责将训练完成的 `Variance`、`Acoustic` 及配套冻结 `Vocoder` 导出为与 `v2` 一致的声库格式（`var/`、`aco/`、`vocoder/`，接口为 `chaosinger.v3.onnx.v1`）。输出目录必须位于 `artifacts/export/` 下且尚不存在（暂存校验全部通过后才原子重命名提交，绝不留下半成品目录）。正式 `384d` 三图默认采用小于 `2 GiB` 的单文件内联 `model.onnx`（`external_data: []`，可选 `--external-data`），并在导出阶段完成 PyTorch 与 CPU ORT 的多组动态形状逐值对照：`var/` 与 `aco/` 内生成 `model.onnx`、`config.yaml`、`manifest.json`、`phonemes.json`、`phonemes.meta.json`、`languages.json`、`tables.json`、`base.emb` 及各公开声线 `<speaker>.emb`；`vocoder/` 内生成 `model.onnx`、`config.yaml`、`manifest.json` 与 PC-NSF 原始署名 `LICENSE`。支持与 `v2` 相同的 `--export_spk`、`--freeze_spk`、`--emb_name`、`--steps`、`--include-vocoder`、`--vocoder_out` 选项。

```powershell
# 推荐：一次性导出并互验配对一致的完整声库（生成 var/、aco/、vocoder/ 与 suite.json）
./env/Scripts/python.exe -B -m scripts.export --variance-checkpoint work/checkpoints/variance/pretrain/latest.json --acoustic-checkpoint work/checkpoints/acoustic/pretrain/latest.json --out artifacts/export/suite_pretrain

# 也可分别导出单组件（声码器从 ACO 检查点导出需加 --vocoder-only；支持 --export_spk / --freeze_spk / --emb_name / --include-vocoder）
./env/Scripts/python.exe -B -m scripts.export --checkpoint work/checkpoints/variance/pretrain/latest.json --out artifacts/export/single_var
./env/Scripts/python.exe -B -m scripts.export --checkpoint work/checkpoints/acoustic/pretrain/latest.json --include-vocoder --out artifacts/export/single_aco
./env/Scripts/python.exe -B -m scripts.export --checkpoint work/checkpoints/acoustic/pretrain/latest.json --vocoder-only --out artifacts/export/single_vocoder

# 使用独立 env-ort 执行严格零 CPU 回退的 CUDAExecutionProvider 跨解释器数值与算子审计
./env-ort/Scripts/python.exe -B -m deployment.ort_validate --package artifacts/export/suite_pretrain/var --output work/reports/suite_pretrain_variance_cuda.json --provider cuda
./env-ort/Scripts/python.exe -B -m deployment.ort_validate --package artifacts/export/suite_pretrain/aco --output work/reports/suite_pretrain_acoustic_cuda.json --provider cuda
./env-ort/Scripts/python.exe -B -m deployment.ort_validate --package artifacts/export/suite_pretrain/vocoder --output work/reports/suite_pretrain_vocoder_cuda.json --provider cuda
```

注：`--validation-only` 仅允许用于随机初始化（`step = 0`）的 `384d` 工程连通性验收，导出的包会被标记为 `random_structure_engineering_only`，正式乐谱推理入口会拒绝将其当作已训练声库加载。

## 7. 乐谱编写、物理状态编辑与歌声合成推理

### 7.1 `schema_version: 3` 乐谱与物理轨迹覆盖规则

参照 [samples/example_score.json](samples/example_score.json) 编写 JSON 乐谱，生成单声道 `44.1 kHz` WAV 至 `work/infer/`：

1. **顶层字段**：`schema_version`（固定整数 `3`）、`speaker`（`speakers.json` 内歌手名）、`language`（`languages.json` 内语种名，如 `zh`/`ja`/`en`/`nan`）、`speaker_strength`（`[0.0, 1.0]`，`0.0` 使用全体训练歌手等权平均身份，`1.0` 使用指定歌手身份，默认 `1.0`）、可选 `dictionary`（项目内 UTF-8 词典相对路径，供音符 `lyric` 查表转音素）、可选 `title` 与 `pre_roll`、`notes` 音符数组及可选 `state` 物理覆盖字典。
2. **音符（`notes`）规则**：
   - 休止符：`midi` 设为 `null`，默认使用全局静音音素 `["SP"]`；要保留换气，请显式设置 `"phonemes": ["AP"]`。
   - 普通话单声母加韵母时，自动前置按 DUR 的预测帧数换算秒数，延音不拉长声母。前一字末音素会保留发音空间；显式时长或前置时间优先。
   - 有声音符：`midi` 为 `[0, 127]` 数值，`duration` 为正秒数；发音通过 `lyric`（需顶层提供 `dictionary`）或显式 `phonemes` 列表二选一给出。
   - 延音音符：设置 `"tie": true`，仅保留 `midi`、`duration`、`tie` 三个字段，延续前一个有声音节而不重新触发字头辅音。
   - 拍点与时长微调：支持显式指定 `vowel_index`（0 基元音拍点索引）、`consonant_lead`（辅音前借秒数）或 `phone_durations`（逐音素时长权重/秒数）。单乐句总长不得超过声库 `max_phrase_seconds`。
3. **32 维物理状态与 `mouth_opening` 编辑（`state`）**：
   - 未在 `state` 中声明的物理轴保持 `state_mask = 0`，由 `Variance` 模型自主预测。
   - 任一可编辑轴支持**常数标量**、**逐帧等长数值列表**，或时间严格递增的秒级折线 `{"times": [0.0, 0.8, 1.6], "values": [...]}`。
   - `f0` 与 `vibrato_cents` 属于合成推导量，不可直接覆写；音高与颤音请编辑 `base_cents`（`[-1200, 1200]`）、`transition_cents`（`[-2400, 2400]`）、`vibrato_rate_hz`（`[0, 12]`）与 `vibrato_extent_cents`（`[0, 200]`）。
   - 三态起音权重 `onset_balanced`、`onset_breathy`、`onset_glottal` 若需手动覆盖，必须三项同时提供且逐帧之和等于 `1.0`。
   - 其余常用可编辑物理轴包括：动态三轴 `dyn_log_rms`（`[-14, 2]`）、`dyn_velocity`（`[-100, 100]`）、`dyn_sf_ring`（`[-80, 40]` dB）；声门与高频带 `egg_contact_quotient`（`[0, 1]`）、`hf_harmonic_db_0..3` / `hf_aperiodic_db_0..3`（`[-120, 20]` dB）；起音连续特征 `onset_glide_cents`、`onset_attack_slope`、`onset_glottal_stiffness`、`onset_breathy_ratio`；以及四条口腔动作投影轴 `jaw_lip_aperture`、`tongue_constriction_glide`、`pharyngeal_resonance_expansion`、`glottal_air_polarity`（范围均为 `[-1, 1]`）。
   - **直观开口度别名 `mouth_opening`**：可作为 `jaw_lip_aperture` 的互斥别名写入 `state`（两者不能同时出现）。默认按 `signed` 区间 `[-1, 1]` 解析；若使用 `[0, 1]` 归一化区间，必须显式声明 `"range": "unit"`，例如标量写 `{"range": "unit", "value": 0.4}`，曲线写 `{"range": "unit", "times": [0.0, 1.0], "values": [0.3, 0.8]}`。

### 7.2 执行合成推理（`scripts.infer`）

正式演唱层由 `configs/performance.json` 的 `var`、`aco`、`file`、`sha256` 绑定两份实际 PT 和配套演唱层。使用配套权重时，原生推理与 `scripts.export` 自动使用同一套转音预测、八步频谱残差解码和适用歌手的频带校正。导出声线改名、重排或冻结时，校正跟随原训练身份。演唱层内置到 VAR/ACO 图，加载导出包不需要 PT，也不叠加 `--detail`。未绑定的权重走原有模型。两图的 `performance_sha256` 必须一致；旧 ONNX 需重新导出才会包含演唱层。公开源码不随附训练权重。

```powershell
# 1. 使用导出的三图 suite 包执行 ONNX 推理（推荐）
./env/Scripts/python.exe -B -m scripts.infer --suite artifacts/export/suite_pretrain --score samples/example_score.json --output work/infer/example.wav --device cpu --overwrite

# 2. 显式指定三个独立 ONNX 组件目录推理（--device 可选 cpu 或 cuda）
./env/Scripts/python.exe -B -m scripts.infer --variance artifacts/export/single_var --acoustic artifacts/export/single_aco --vocoder artifacts/export/single_vocoder --score samples/example_score.json --output work/infer/example_split.wav --device cpu --overwrite

# 3. 直接读取已训练的 PyTorch 原生检查点推理（用于训练中途验证听感，无需先导出 ONNX）
./env/Scripts/python.exe -B -m scripts.infer --variance-checkpoint work/checkpoints/variance/pretrain/latest.json --acoustic-checkpoint work/checkpoints/acoustic/pretrain/latest.json --score samples/example_score.json --output work/infer/example_native.wav --device cuda --overwrite
```

## 8. 云端独立目录同步（`scripts.sync_cloud`）

`scripts.sync_cloud` 在发起任何打包或 SSH 连接前都会强制校验本地 `local_acceptance.json` 七项总门禁与当前 `source_identity` 完全一致。远端路径固定为独立的 `/root/autodl-tmp/Chaosinger-v3-flash`，解包器 `scripts.cloud_unpack` 会阻止任何跨目录或符号链接逃逸，绝不触碰 `/root/autodl-tmp/Chaosinger-v2`，也不会在同步脚本内自动启动训练。

本机正式开发目录为 `v3-flash`，云端按用户最新确认原位使用现有 `Chaosinger-v3-flash`，不新建或恢复旧目录。归档使用本次唯一随机文件名并独占创建，拒绝覆盖已有软/硬链接。清理只针对白名单中可证明过期的旧回执及旧 `cloud.yaml`，保留新384d证据。`--include-models` 与 `--include-auto-label-models` 只允许用于本地 `--package-only`；原位同步不会覆盖云端冻结输入模型。

```powershell
# 1. 仅在本地生成同步归档与 SHA 清单（仅package-only模式可按需附带模型）
./env/Scripts/python.exe -B -m scripts.sync_cloud --package-only
./env/Scripts/python.exe -B -m scripts.sync_cloud --package-only --include-models --include-auto-label-models

# 2. 通过 SSH 同步到云端并逐文件复验 SHA256（密码仅从当前进程环境变量读取，不落盘）
$env:CHAOSINGER_V3_SSH_PASSWORD = Read-Host '输入当前云端实例 root 密码'
./env/Scripts/python.exe -B -m scripts.sync_cloud --host connect.bjb2.seetacloud.com --port <当前SSH端口> --user root
Remove-Item Env:CHAOSINGER_V3_SSH_PASSWORD
```


原位同步在源码完整验签后仅删除指定旧 `configs/cloud.yaml` 与失效门禁回执，保留 `data/full_label`、`checkpoints`、`env` 与 `checkpoints/vocal2midi2/llama_runtime`（若云端尚缺 `checkpoints/vr/{config.yaml,model.pt}`，在保持已有 `checkpoints` 不被覆写的前提下单独安全补齐并校验 SHA256），比对同步前后的资产集合和元数据。同步不运行训练；云端须另做 doctor、两阶段扫描与非重型回归。
