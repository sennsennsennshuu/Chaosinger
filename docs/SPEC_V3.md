# Chaosinger v3 架构升级与双端同步正式 Spec（用户拍板交接）

## 0. 工作目录切换与双端同步边界
1. **本地新项目根目录正式变更为 `H:\Chaosinger\v3`**：
   - 严禁修改、回退或破坏 `H:\Chaosinger\v2`（保持只读归档参考）。
   - 建库开始时仅有约100个基础文件，尚缺完整训练/预处理代码；现按本规范迁入并重构`modules/preprocessing/training/inference/scripts/utils/test/samples`。规范保存于`docs/SPEC_V3.md`，进度由`TODO.md`跟踪。项目内路径全部相对，测试以`test_`开头置于`test/`，统一UTF-8和中文工程注释。
2. **云端同步建立独立 `/root/autodl-tmp/Chaosinger-v3`**：
   - 与云端旧 `Chaosinger-v2` 严格隔离；基础只读原始音频/基础对齐可安全复用，但 `v3` 的分析/特征扩展缓存、`configs`、`checkpoints`、源码与测试必须独立存放。
   - 先在本地 `H:\Chaosinger\v3` 完成代码、真实标注、单元测试与CPU/CUDA ORT部署门禁；不要求5060执行正式大模型训练步。之后才探测云端；实例变更或不可达时请求最新SSH，完成独立云端资源/数据预检后再进入正式长训（**门禁未完成前严禁正式长训**）。
3. **版本与序列化硬隔离**：
   - `schema_version: 3`，模型内注册持久化 buffer `_chaosinger_contract_revision = 3`，ONNX 接口标识升级为 `chaosinger.v3.onnx.v1`，严格拒绝任何 `v2` 旧权重或旧 19 维状态缓存静默混载。

---

## 1. 前置四路实测归因结论（你必须针对性解决的真实声学病灶）
协调会话已对 `Studio GT`、`GT Mel -> PC-NSF 复合成`、`最新 ACO 60512 (candidate.wav)` 与 `专业民族唱法真声参考（向安怡）` 完成了同尺度 **30 ms 微观波形 + 2–8.5 kHz 窄带频谱 + 声门锁相调制** 对照实测，结论明确：
1. **声码器上限 vs ACO 退化（75% 气躁在 ACO 频谱/条件，25% 在微观波形激励与梯度阻断）**：
   - `GT Mel -> PC-NSF` 在 `1–8.5 kHz` 能保住清晰谐波线（`Myun_soft` 2–8 kHz 谱平坦度 `0.0711` vs GT `0.0728`）。
   - 但 `ACO 60512` 在 `4–8.5 kHz` 谐波间隙填入了斑驳噪声雾：`Myun_soft` 谱平坦度恶化 +69% 至 `0.1206`，`2–5 kHz` 谐波峰谷比跌落 `-2.94 dB`（`15.67 -> 12.73 dB`），字头清辅音噪声横向渗入后续元音。根因是旧 `singing_texture` 只鼓励 `>5 kHz` Mel 局部方差而不区分 F0 谐波峰与谐波谷。
2. **高频气声脱离声门周期锁相（“气躁” vs “立体圆润细腻气声”的物理本质）**：
   - 测量 `5–11 kHz` 高频包络在基频周期 `1/F0` 处的自相关调制率（`HF_GlottalMod`）：真人棚录 GT 为 `0.807–0.821`、向安怡真声为 `0.820`（高频气声随每次声门开合同步脉动，听感是立体、圆润、丝绒质感的声带气声）；而 `ACO 60512` 跌至 `0.565–0.663`（退化为脱离声带的稳态白噪嘶声）。
3. **`source_filter_revision=2` + `waveform_gradient_mode: source_only` 实测近似无效**：
   - 开关 `source_filter` 的各项指标差异 `< 0.03 dB`（5% 幅度上限过小，且 `source_only` 完全阻断了多分辨率 STFT 波形损失向 ACO Mel/Flow 主干回传梯度）。
4. **宏观动态压扁与多重物理耦合缺失**：
   - `opencpop` 有声段宏观动态范围从 GT `7.16 dB` 被压扁到 `3.60 dB`，`Myun_normal` 尾音微观波形提前塌陷；
   - 缺少真人长音的“起音滑腔 -> 气息推进（水滴形包络） -> 颤音渐起绽放 -> FM/AM/2.4–4.5 kHz 歌手共振峰串珠扫频”三重物理联动。

---

## 2. 状态与监督空间重构：一删一增（严格执行，不得私留旧冗余项）

### 2.1 【硬性删减】去除全部多余、无真值支撑的学习内容
1. **彻底移除四声区 `registration`（`chest`, `head`, `mix`, `falsetto` 假声）**：删除 `CATEGORIES['registration']`、`registration_logits`、`registration_contract.py`、`registration_objective.py` 及相关配置。
2. **彻底移除旧 12 维主观具名控制表中的 10 条无标签轴**：删除 `breath_support`, `vocal_effort`, `adduction`, `breathiness`, `vocal_weight`, `vowel_openness`, `resonance_brightness`, `twang`, `nasality`, `legato`，删除旧 `proxy_direction`、`legacy_prior`、`variance_carrier_branch_revision` 1/2 历史兼容包袱。
3. **严禁读取 `analyzer.onnx` 中未训练的空输出头**：`analyzer.onnx` 的 `controls[12]`、`registration_probs[4]`、`onset_probs[3]` 无训练真值（恒为 `NaN/False`），严禁读取或用中性值填充；**只允许消费 `analyzer.onnx` 有监督的 117 维 `observations`（配合 `quality_scores` 与 `valid_frames` 门控）和 `pitch.onnx` 的实测输出**。

### 2.2 【精准保留】只保留以下 6 类有明确物理定义与模型标注支撑的核心内容
1. **音素与时轴信息**：`tokens`, `language_id`, `speaker_id`, `token_durations`, `mel2ph`, `phone_phase`, `note_midi`, `note_rest`, `note_duration`, `note_phase`（保留已验证的元音起拍时轴契约与 ACO 逐层歌手身份 FiLM 注入）。
2. **音高与周期锁相清晰度**：实唱连续 `f0`（`base_cents + transition_cents + vibrato_cents`）和基础 `voiced` 两轨均由RMVPE提取；`pitch.onnx`只提供 `voicing_probability` 与 `local_probability_mass`（±2 bin 概率集中度）及独立极性门控，不能覆盖训练F0/voiced。
3. **颤音（含渐起绽放包络）**：`vibrato_rate_hz`、`vibrato_extent_cents` 与音符局部相位时钟；必须支持音符内颤音包络自然演化（直音/滑音切入 -> 渐起绽放 -> 收尾），并取消旧版把颤音从规划器慢轮廓强行隔离为 `-1` 常数的解耦阉割，让颤音真实驱动下面的动态 AM 与高频共振峰调制。
4. **声门（`analyzer.onnx` 可标注参数）**：`egg_contact_quotient`（`obs[2]`）以及高频周期/非周期分离能量 `hf_harmonic_db_0..3`（`obs[5..8]`，6–20 kHz 谐波）与 `hf_aperiodic_db_0..3`（`obs[9..12]`，6–20 kHz 栅格间非周期），全程按 `quality_scores * valid_frames` 加权监督。
5. **`analyzer.onnx` + `pitch.onnx` 可标注的构音/声学观测**：`tmri_image_profile_0..23`（`obs[13..36]`）、`uti_tongue_contour_0..63`（`obs[37..100]`）、`ema_articulator_xyz_0..17`（`obs[101..118]`）与 `pitch.onnx` 的辅助清浊/局部概率质量，统一用于“口腔动作直接投影与极性标注”；主F0/voiced仍来自RMVPE，不盲目拟合跨歌手未校准的毫米/像素绝对值。
6. **起音（Onset）**：聚焦音符/元音起始`0–150ms`。`onset_glide_cents`使用RMVPE实唱F0音分轨迹；`onset_attack_slope`来自原录音能量。声门起音刚度/气起音比例来自有效接触商爬升与谐波/非周期差，辅以pitch.onnx周期/极性质量门控；三态起音权重`balanced/breathy/glottal`必须由这些实测代理监督，不读取analyzer空起音头。

### 2.3 【核心新增】增加四大物理耦合与波形学习内容（拒绝纸上谈兵，确保可学收敛）
1. **动态信息（Dynamic Contour — 3 维逐帧轨迹，VAR 预测 -> ACO 逐层 FiLM 调制）**：
   - `dyn_log_rms`：帧级对数能量包络（支撑句内 `+15~28 dB` 呼吸推进与颤音同步 AM 锯齿调幅）；
   - `dyn_velocity`：`30–80 ms` 能量一阶导数（刻画蓄力推气、爆发字头与尾音收束，防止长音平顶砖块化与尾音提前塌陷）；
   - `dyn_sf_ring`：`2.4–4.5 kHz`（歌手共振峰/面罩共鸣带）相对 `0.1–1.0 kHz` 的分贝差，显式建立“音高/颤音/气息用力 -> 2.4–4.5 kHz 谐波串珠明暗扫频”的物理耦合。
2. **口腔动作的直接投影（由 `analyzer.onnx` 与 `pitch.onnx` 联合给出“极性标注” + 有向连续投影）**：
   - 新增 `preprocessing/oral_projection.py`，从 `analyzer.onnx` + `pitch.onnx` 提取 **4 条跨歌手零点不变的口腔动作投影连续轴 `z ∈ [-1, 1]` 及置信门控三值极性标签 `p ∈ {-1, 0, +1}`**（变化量在死区 `|Δ| < τ` 内标 `0`，正向越过 `+τ` 标 `+1`，反向越过 `-τ` 标 `-1`；低置信或无效帧 mask 退出）：
     - ① `jaw_lip_aperture`（唇颌开合投影）：由 EMA 唇颌垂直开度（`UL_y - LL_y`, `-LI_y`）+ tMRI 前口腔槽位提取，配合 `pitch.onnx` 有声门控（张口渐开 `+1` / 稳态 `0` / 闭拢归韵 `-1`）；
     - ② `tongue_constriction_glide`（舌体前后高低构音滑动）：由 UTI 32 点舌轮廓前后/舌尖高度差分 + EMA `TT/TB/TD` 运动提取（前移抬升 `+1` / 稳态 `0` / 后缩下降 `-1`），直接投射咬字与复合元音归韵画面感；
     - ③ `pharyngeal_resonance_expansion`（咽腔扩张与高位置共鸣投影）：由 tMRI 咽腔槽位 + `hf_harmonic_db_0` + `pitch.onnx` `local_probability_mass` 周期锐度联合标定（腔体撑开共鸣立起 `+1` / 稳态 `0` / 收缩减弱 `-1`）；
     - ④ `glottal_air_polarity`（声门锁相实声 vs 气口/清擦极性）：由 `analyzer.onnx` `(hf_harmonic_db - hf_aperiodic_db)`、`egg_contact_quotient` 斜率与 `pitch.onnx` `voicing_logit` / `d(log2_f0)/dt` 联合标定（锁相谐波实声主导 `+1` / 柔和锁相气声过渡 `0` / 清辅音或换气口纯非周期主导 `-1`），严厉卡死清辅音与换气口的时间边界，禁止非周期噪声横向漏入元音内部。
   - **可学习损失设计**：在有效门控帧上采用 **三值极性交叉熵/Margin 损失（彻底消除跨歌手静态解剖尺度偏差） + 同句局部去均值轨迹余弦/Smooth-L1 损失**；该 4 维投影直接进入 ACO 每层条件调制。
3. **宏观波形学习（实测必要：双极性亚帧包络，兼顾呼吸弧线与正负不对称度）**：
   - 在 `hop_size=512` 帧网格上预测并监督 `4×` 亚帧（每 `128 samples ≈ 2.9 ms`）的**正半波峰值包络、负半波峰值包络与有效值包络** `(macro_pos_env, macro_neg_env, macro_rms_env)`，并在 ACO 波形训练窗上施加样本域包络 L1 + 时间差分损失。既保住水滴形呼吸包络与字头脆度，又显式约束真人声门波形的正负半波不对称性（实测真人 `pos/neg ≈ 1.25–1.64`），且无初相歧义。
4. **微观波形学习（实测核心必要：打通波形梯度 + 窄带谐波黑谷 + 声门锁相丝绒气声）**：
   - **废除 `source_only` 梯度封锁**：新增 `waveform_gradient_mode: coupled`，每步对批内随机裁取的 `0.5–1.0 s` 有效片段通过冻结 PC-NSF 反传 VJP，梯度**同时更新 ACO 的 `mel` / `flow` 真实 8 步终点与微观激励头**。
   - **升级窄带谐波峰谷谱损失**：在样本域多分辨率 STFT `(256, 512, 1024)` 基础上加入 **`(2048, 4096)` 窄带窗**，并在有声帧 `2–10 kHz` 施加 **F0 梳状谐波间谷底抑制损失（Inter-Harmonic Valley Suppression：约束 `(k+0.5)*F0` 谷底能量不高于 GT 谷底，保住 28–30 dB 谐波峰谷比）**，修正旧 `singing_texture` 不分峰谷乱加高频噪声雾的缺陷。
   - **升级 `source_filter_revision: 3`（声门脉冲残差扩容 + 声门锁相高频气声门控）**：
     - 将声码器内部相位对齐的声门脉冲谐波残差预算从 `0.05` 提升至合理可学上限（如 `0.25`，零初始化起步），由 `egg_contact_quotient` 与微观波形波峰因数/不对称度监督；
     - 对送入 PC-NSF 的 `vocoder_noise` 增加**声门周期锁相调制门** `g(φ) = (1 - α) + α * sin^2(π * (φ - φ_0) / q)`（有声帧 `α, q, φ_0` 由 ACO 微观头结合接触商与高频非周期比预测，清音帧强制 `α = 0`）。让有声段高频气声锁死在声门开合相位上脉动，从物理机制上把稳态白噪“气躁”变成圆润、立体、细腻的真人气声（验收指标：`HF_GlottalMod` 向 GT `0.78–0.82` 对齐）。

---

## 3. 唯一768d独立层规格与大模型稳定收敛规范（用户2026-12-08最新修正）
`v2` 仅 `hidden_size=256`（`VAR 26.6M / ACO 24.5M`，合计 `51.2M`），表达多歌手精细谐波与物理耦合严重受限。`v3` 必须大幅扩参，同时防止在 57.7 小时语料上梯度发散或死记过拟合：
1. **只保留唯一正式模型规格（取消512d及XL分档）**：
   - 用户在核对实际参数计数后明确选择：**“全部层独立，接受约1.14B”**。该选择取代先前双模型1.05B／单模型515–535M的估算约束；最终精确参数量以完整生产模型和真实词表计数为准，不通过共享、低秩、缩小FFN或死参数调整数字。全部直接写入`configs/base.yaml`、`basics/config.py`默认值和正式`configs/variance.yaml`／`configs/acoustic.yaml`；不保留`variance_xl.yaml`／`acoustic_xl.yaml`或v2历史实验yaml。
   - **最终结构计数补正**：同时移除VAR末级细化层和ACO Flow中的FFN=2隐式覆盖后，参考词表500／歌手20／语言3的完整独立FFN=4模型为VAR`588,776,525`、ACO`605,877,784`，合计`1,194,654,309`（约1.195B）。此前约1.14B的估算没有计入VAR细化层补齐FFN=4的差额；实现遵循全部独立层与指定尺寸，不再为近似总数压缩结构。
   - `hidden_size: 768`, `num_heads: 12`（`head_dim=64`）, `ffn_multiplier: 4`, `encoder_layers: 8`, `state_layers: 4`, `phonator_layers: 12`, `flow_layers: 8`, `kernel_size: 15`, `dropout: 0.10`, `drop_path_rate: 0.10`。
   - 默认启用BF16 SDPA与选择性`gradient_checkpointing`，训练仅面向云端RTX5090 32GB或多卡。删除`configs/local.yaml`和8GB微批训练妥协；本机只承担代码、真实标注、单元与部署验证。
2. **扩参必配的工程收敛保障**：
   - **深度残差缩放初始化**：所有 `SequenceBlock` 的残差输出投影（`ff1.project`, `attention.output`, `conv_out`, `ff2.project`）按 `1 / sqrt(2 * total_layers)` 缩放初始化；歌手身份与 FiLM 调制增量为严格零初始化。
   - **`Muon_AdamW` 严格分流与唯一768d学习率**：默认`lr: 8.0e-5`、`warmup_steps: 4000`；所有一维/嵌入/归一化及全部输出头（`duration`, `pitch`, `voicing`, `periodicity`, `onset`, `vibrato`, `dynamics`, `oral_projection`, `oral_polarity`, `macro_env`, `mel`, `flow.output`, `source_filter`）必须100%路由至`AdamW`，内部二维矩阵路由至`Muon`，必须编写专项单测核验无漏参、无重参。
   - **防过拟合正则**：在 `SequenceBlock` 引入随层深线性递增的 `drop_path_rate: 0.10`（`eval()` 与 ONNX 导出时恒为 0）。
   - **导出与部署兼容**：更新`deployment/`的ONNX导出与校验；正式独立层模型FP32权重接近／跨越Protobuf 2GB边界，必须原生支持且默认真实验证大图external data或规范拆分、完整路径与SHA校验，确保ORT CPU/CUDA加载及推理与PyTorch数值等价。不得用小模型成功替代大图验收。

---

## 4. 执行顺序与验收门禁（严禁跳步或偷懒）
1. **落盘 Spec 与待办**：先在 `H:\Chaosinger\v3\docs\SPEC_V3.md` 和 `H:\Chaosinger\v3\TODO.md` 写入本规范与拆解清单。
2. **构建完整 `H:\Chaosinger\v3` 代码库**：迁入并重构 `basics/`, `preprocessing/`, `modules/`, `training/`, `inference/`, `deployment/`, `scripts/`, `configs/`, `test/`（保持 `H:\Chaosinger\v2` 零改动）。
3. **本地全套测试门禁通过**：在`H:\Chaosinger\v3\test\`下跑通新状态/质量门控、真实双轨标注、阶段隔离/权重继承、口腔极性、动态/宏观/微观波形梯度（小fixture下真实冻结声码器与8步终点对`mel`/`flow`的有限非零梯度）、唯一768d严格参数分流，以及三图真实跨2GiB external data/CPU/CUDA ORT。取消5060的正式规模训练步要求，云端再做真实大模型训练资源门禁。
4. **同步云端与预处理增量扩展**：连接云端同步 `/root/autodl-tmp/Chaosinger-v3`，生成或增量构建包含新动态特征、起音特征与口腔动作极性标注的 `v3` 训练缓存（带 SHA 校验与断点续跑），跑通云端预检后再汇报并进入正式训练。
# 增量修订：双轨数据、两阶段训练与云端训练边界（2026-12-08）

本节是用户最新拍板，对本文早期规范中冲突的部分具有优先权。保持已确认的
768d、12头、FFN4、8/4/12/8层且全部独立的唯一结构；参考表规模下实算
VAR 588,776,525 + ACO 605,877,784 = 1,194,654,309参数，约1.195B。
不因本次文字中的“1.05B”恢复参数共享、缩小FFN或第二档位。

## A. 取消本机5060训练兼容

训练面向云端RTX5090 32GB或多卡；删除`configs/local.yaml`及为8GB小微批
训练所设默认折衷。保留768d、BF16 SDPA与有实际吞吐收益的选择性梯度检查点；
合理配置云端批大小、数据加载及CUDA验证。本机只负责代码、标注、单元测试、
导出及ORT校验，不再要求本机跑正式规模模型的训练步。历史已完成的本机GPU
工程证据保留，但不再作为云端长训显存或吞吐的证明。

## B. 双轨数据及自动标注

- 完整标注根目录严格写为`data/full_label`，条目`label_mode: full_label`。
- 纯音频根目录严格写为`data/no_label`，条目`label_mode: auto_vocal2midi2`。
- 支持一键扫描注册两根下的`<dataset_name>`，显式记录语言、歌手、阶段和质量。
  空目录预检须报告命中数量；训练阶段空集必须阻断，不能悄悄回用v2数据。
- 自动标注参考Xiantaidu/Vocal2Midi 2.0混合管线：Slicer按气口静音切为
  0.25–12秒乐句；Qwen3-ASR-1.7B-dml识别歌词，并兼容pinyinASR、romajiASR、
  kashi-g2p；TiFA的spectrogram/prepare/model/score/select及Viterbi生成词音素
  边界；GAME的encoder/segmenter/estimator/dur2bd/bd2dur在44.1kHz/10ms网格
  生成离散音符，按单调词音对齐和元音起拍合同关联。禁止把GAME音符当连续F0。
- 所有模型均使用本项目`checkpoints/vocal2midi2/`及`checkpoints/rmvpe/`中的
  相对路径，不上传或偷偷下载替代模型。
- **连续线性F0和基础voiced，两轨一律由RMVPE生成**：优先
  `checkpoints/rmvpe/model.pt`，或已验证等价的
  `checkpoints/vocal2midi2/RMVPE/rmvpe.onnx`。`analyzer/pitch.onnx`只用于周期
  清晰度、口腔/声门极性辅助门控，不得覆盖RMVPE F0/voiced。
- 自动标注以独立缓存保存切片、标准`transcriptions.csv`/JSONL及索引。模型、
  原音频、配置和结果须有SHA256绑定与原子回执，支持中断重跑和失效重算。
  检查`len(ph_seq)==len(ph_dur)`、`sum(ph_num)==len(ph_seq)`、单调闭合和
  词表命中；空识别、低置信与严重对齐异常须显式过滤并报告。
- 两轨最终共用v3二值化接口及`features.data`/`analysis.data`，不消费旧19维缓存。

## C. 两阶段范式

`configs/dataset.yaml`逐条声明`stages`与`quality_tier`，预处理与训练均支持
`--stage pretrain|finetune`或`training.dataset_stage`。预训练可包含两轨；
精调只命中显式允许的高质量数据。阶段选择不能改变底层录音、静默复制目录或
导致验证组泄漏。

1. Pretrain：VAR从零训练并验收，随后使用验收VAR训练ACO底模。
2. Finetune：从相同v3结构的底模EMA或模型权重热启动，只使用精调阶段数据。
   重置优化器、LR时钟和短warmup；默认LR3e-5。严格校验词表、语言表和歌手表；
   支持可审计歌手表扩展以及只曝光目标歌手子集，保留原身份行，不按新行号误配。
3. 区分同阶段精确续训与跨阶段热启动：前者恢复RNG/采样器/优化器/EMA，后者
   明确记录父检查点和行映射，不冒称逐值续训。
4. 必须测试阶段数据隔离、空集阻断、权重继承、身份扩展及非法词表拒绝。

本地修改、单元测试和部署门禁完成前不得探测云端或启动正式长训；云端v3
继续独立于旧v2。无实际语料或缺少推理依赖时须如实报告，不能以mock通过代替
真实自动标注链路验收。

---

## D. R3MOE 参考改进：口腔动作直接投影增量补丁（进入正式预训练前并入）

在完整保留 `v3` 现有 4 轴内部生理投影（`jaw_lip_aperture`、`tongue_constriction_glide`、`pharyngeal_resonance_expansion`、`glottal_air_polarity`）与 `{-1, 0, +1}` 有效死区 / `oral_mask=False` 门控契约的前提下（**严禁**采用把静音或清音帧乘 0 伪标成闭嘴的做法），并入以下 3 项物理与工程改进：

1. **双唇净开度加权与撮唇闭合扣减**：
   - 参考 R3MOE `jawOpen - mouthClose + offset` 的净辐射面积建模思想，在 `preprocessing/oral_projection.py` 的第 1 轴 `jaw_lip_aperture` 中：提高双唇垂直净距 `UL_y - LL_y`（`obs[111] - obs[114]`）相对下切牙 `-LI_y`（`-obs[117]`）的权重，并引入双唇前突/拢合闭合扣减项（结合 EMA 双唇前突 `UL_x, LL_x` 即 `obs[110], obs[113]` 及 tMRI 前唇槽位收窄分量），修正圆唇音 `/u/`、双唇鼻音 `/m/` 及复合元音归韵时“下颌未完全闭合但双唇已拢合收窄”导致的有效辐射开度高估。
2. **防“响度 = 张嘴”伪相关的音量-开口解耦**：
   - 参考 R3MOE 的音量扰动解耦机制，防止模型在训练中将 `jaw_lip_aperture` 与 `dyn_log_rms` 退化为同义响度轴（例如高位置强声闭口元音 `/i/`、`/u/` 声压高但唇口净开度小；弱气声 `/a/` 声压低但唇口开度大）。
   - 在特征检验与训练正则/条件调制上确保 `dyn_log_rms` 承载呼吸声压包络、`jaw_lip_aperture` 承载声道前腔辐射与 F1/F2 开合调制（可在 ACO 条件训练中施加轻量正交解耦约束或对 `dyn_log_rms` 与 `jaw_lip_aperture` 做独立微小抖动增强，并在单测中验证高能量闭口音与低能量开口音的分离响应）。
3. **前端直观单轴开口度手柄映射（`mouth_opening` 别名支持）**：
   - 在 `inference/native_score.py` 乐谱状态与前端导出配置契约中，支持将用户直观编辑的 `mouth_opening`（范围 `[-1, 1]` 或 `[0, 1]` 线性映射至 `[-1, 1]`）作为 `jaw_lip_aperture` 的显式手绘覆盖别名，底层仍保持 4 轴协同推理与导出图接口稳定。

---

## E. 跨语种词表优化：全局音素（`global_phonemes`）与合并音素组（`merged_phoneme_groups`）

为提升多语种预训练与精调时的发音共享效率、消除跨语种等价音素嵌入割裂，`v3` 全链路（`configs/dataset.yaml`、`preprocessing/`、`modules/`、`training/`、`inference/`、`deployment/`）必须原生支持全局音素与跨语种合并音素组：

1. **`configs/dataset.yaml` 顶层词典与跨语种音素配置**：
   - 新增 `dictionaries` 显式映射各语种词典相对路径（如 `zh: dictionaries/opencpop-extension.txt`、`ja: dictionaries/dictionary-ja.txt`、`en: dictionaries/dictionary-en.txt`、`nan: dictionaries/dictionary-zh-nan-tw.txt`，并在自动标注或外部扩展词典启用时统一纳入合法音素全集校验）。
   - 新增 `global_phonemes`：默认至少包含 `['AP', 'SP']`（呼吸音与休止符）。属于 `global_phonemes` 的音素在词表 `vocabulary` 中**不加语种前缀**（直接存为 `'AP'`、`'SP'`），所有语种遇到该音素一律映射到同一个全局 Token ID。
   - 新增 `merged_phoneme_groups`：跨语种音质等价/高度重合音素组列表（配置语法兼容 DiffSinger 的 `lang/phone` 与 `v3` 的 `lang:phone`，加载时统一规范化为 `lang:phone`；禁止把 `global_phonemes` 混入带语种前缀的合并组）。基于 `dictionaries/` 真实存在的音素预置经过严格校验的跨语种核心共享组（涵盖核心共享元音、双唇/齿龈/软腭鼻音、不送气清塞音/清擦音等，不得臆造词典中不存在的音素符号；配置加载与建表时必须校验每个 `lang:phone` 在对应语种合法音素集合中真实存在，否则立即报错阻断）。
   - 采用**并查集 / 传递闭包**归并所有重叠的 `merged_phoneme_groups`：同一等价类内的所有 `lang:phone` 键在 `vocabulary: dict[str, int]` 中**保留各自键名，但映射到同一个共享正整数 Token ID**；句级 `language_id` 继续保留，用于区分语种细微韵律与协同发音差异。

2. **消除全链路硬编码 `f'{language}:{phone}'` 与 `<pad>`/`<PAD>` 大小写分裂**：
   - 统一封装音素键解析辅助函数（例如 `resolve_phoneme_key(language, phone, global_phonemes)`）：当 `phone in global_phonemes` 时返回 `phone`，否则返回 `f'{language}:{phone}'`。
   - 替换 `preprocessing/pipeline.py`（建表与 `_retain_tables`）、`preprocessing/v3_features.py`（`alignment_from_events`）、`preprocessing/auto_label.py`（TiFA 自动标注词表核验）、`inference/native_score.py`（乐谱规划音素查表）中的所有硬编码 `f'{language}:{phone}'`。
   - **统一 Padding 唯一键名为 `'<pad>': 0`**：修复当前 `preprocessing/v3_cache.py` / `preprocessing/pipeline.py` 使用 `'<pad>': 0` 而 `deployment/speakers.py` 要求 `'<PAD>': 0` 且强制所有非 pad 键必须含 `':'` 的冲突。在 `deployment/speakers.py` 与 `preprocessing/v3_cache.py` 中统一规定：Padding 键固定为 `'<pad>': 0`；非 Padding 键允许为合法的 `global_phonemes`（不含 `':'`）或 `lang:phone`（恰好含一个非空 `lang:phone` 命名空间）。

3. **修复 `validate_tables` / `validate_table` 双射限制与模型 `vocab_size` 行数计算（关键防坑）**：
   - 合并音素组启用后，多个跨语种键共享同一整数 ID（例如 `"zh:a": 5, "ja:a": 5, "nan:a": 5`），此时 `len(vocabulary) > 唯一 Token ID 数量`。原先 `sorted(mapping.values()) != list(range(len(mapping)))` 与 `cls(config, len(tables['vocabulary']), ...)` 会导致校验报错或 Embedding 产生未训练死行。
   - **表校验规则升级**：
     - `speakers` 与 `languages` 仍保持严格一对一双射 `sorted(mapping.values()) == list(range(len(mapping)))`；
     - `vocabulary` 必须满足：`'<pad>'` 独占整数 `0`（任何其他键不得映射到 `0`），所有值的去重集合构成从 `0` 开始的稠密连续整数区间 `0..V-1`，即 `sorted(set(vocabulary.values())) == list(range(len(set(vocabulary.values()))))` 且 `V >= 2`。
   - **Embedding 词表维数计算升级**：
     - 新增统一辅助函数 `vocabulary_size(vocabulary) -> int`，定义为 `len(set(vocabulary.values()))`（等价于稠密校验通过后的 `max(vocabulary.values()) + 1`）。
     - 严禁在模型构造与导出校验中再写 `len(vocabulary)`，必须统一改为 `vocabulary_size(vocabulary)`：包括但不限于 `training/runner.py:_build`、`training/transfer.py`、`inference/native.py:load_model_checkpoint`、`deployment/onnx.py:export_model`（核对 `vocabulary_size(vocabulary) == model.phone.num_embeddings`）。
   - **元数据可审计落盘**：在 `tables.json`、`manifest.json`（特征缓存与 ONNX 导出包）及 `phonemes.json` 配套元数据中显式记录 `vocab_size`、`global_phonemes` 与规范化后的 `merged_phoneme_groups`，保证预训练 -> 精调 `--tables-dir` 继承、断点恢复、原生推理与 ONNX 声库包完全自洽可逆。

4. **新增专项单元测试门禁（`test/` 下 `test_*.py`）**：
   - 验证 `D` 节：圆唇/双唇闭合扣减使 `/u/`、`/m/` 相比同下颌位开口元音 `/a/` 具有显著更低的 `jaw_lip_aperture`；验证音量变化不引发开口度伪漂移；验证 `mouth_opening` 乐谱别名映射。
   - 验证 `E` 节：`AP`/`SP` 跨 `zh/ja/en/nan` 共享同一全局 ID；`merged_phoneme_groups` 传递闭包多对一共享同一 ID 且稠密无空洞；词典不存在的非法合并音素立即报错；`vocabulary_size(vocab) < len(vocab)` 时 `VarianceSinger` / `AcousticSinger` 构造、预训练->精调 `--tables-dir` 继承、`transfer.py` 热启动、原生乐谱推理与 `VAR/ACO` ONNX 导出/ORT 校验全链路通过。


## F. 用户后续确认：原始数据迁移与误删恢复边界（2026-12-08）

本节仅调整数据存放，不恢复v2模型/状态兼容。按用户“之前v2的数据集移进v3的full lebel”及“云端也是”的明确指令：本地15个原始来源目录整体移动到`data/full_lebel/<原目录名>`，原内部层级、WAV和完整CSV保持；这是先前v2只读要求中仅限这些原始数据目录的显式例外，v2源码、配置、旧训练缓存和权重不改。18条既有语言/身份/歌曲分组来源规则在v3重新登记。当前仅登记`pretrain/standard`；未单独选定高质量精调子集前，不能把全量数据静默标为finetune。

云端误删后，隐藏回收站中的旧v2已同文件系统原位恢复；其旧二值缓存仍属于v2。原始语料从本地新位置逐文件SHA同步到独立云端v3，不使用旧19维缓存代替新特征。v3只准备独立环境及输入模型；有卡资源、完整数据预检及本次D/E新门禁通过前不启动正式训练。


### 本次实现门禁记录（2026-12-08）

D/E实现及后续Myun显式双声道mean接线已完成：本地全套376项，373成功、3明确跳过、0失败/错误；正式导出三图、当前源码重放及真实标注回执绑定通过。词表按唯一ID计数，多对一键、全局AP/SP、完整元数据与strict transfer贯通。原始数据迁移例外不扩展为对v2源码/权重的修改，冻结190份源码复核改变0。云端15份原始目录已补齐，34195文件/26626 WAV/32364141797字节在传完后独立全量SHA通过；两端注册摘要相同，pretrain18条/finetune0条且空精调阻断。旧v2的数据与权重计数、字节数同恢复记录。环境准备不等于有卡训练资源已验收，正式训练保持未启动。

当前云端资源只读实测为无卡0.5核/2GiB；基础环境、两张分析图和b9453原生库通过，RMVPE的PT/显式ONNX加载均SIGKILL，已保留失败且停止无卡重试。正式默认与模型数学实现未因该占位资源降配；有卡后再验RMVPE/大ASR/全量特征/训练/GPU-ORT。数据盘本次完成后约14.93GB剩余，完整特征与检查点仍需容量预检。

---

## G. 2026-12-09 六项预处理、跨句滑窗、增量缓存、训练增强与 VR 高频分离升级规范

本节为 `v3`（768d）与 `v3-flash`（384d）共享的正式升级契约。**防覆盖硬约束**：此前已落地的 `phone_phase` / `note_phase` 浮点边界 `[0.0, 1.0]` 夹紧修复，以及对齐 `v2` 的导出与声库目录格式（`var/`、`aco/`、`vocoder/`、`config.yaml`、`<speaker>.emb` 与全训练群体均值 `base.emb`、`--export_spk` / `--freeze_spk` / `--emb_name` / `--steps` / `--include-vocoder` / `--vocoder_out`、`SplitOnnxSinger` 自动发现）必须 100% 完整保留，严禁回退；模型主干结构、32 维 `STATE_FIELDS` 顺序/范围/哈希（`basics/contract.py`）与三图 ONNX 公开部署接口保持完全不变。

### G.1 `no_label` 自动标注管线灵活切片（`12s~36s` 呼吸/长静音切分）
1. **废除死板的 `12.0 s` 硬上限**：
   - 将 `preprocessing/auto_label.py`、`preprocessing/vocal2midi_runtime.py`（`slice_recording`）与 `configs/dataset.yaml` 中的切片时长契约升级为**呼吸前/长段静音驱动的 `12.0~36.0 s` 灵活乐句切片**。
   - 参数定义与默认值：
     - `minimum_seconds: 0.25`（合法最短片长下限，保留曲末或长间奏隔断后的自然短句，不填假静音）；
     - `target_min_seconds: 12.0`（目标合并下限：当当前累积片段 `< 12.0 s` 且与下一有声段之间的静音短于 `long_silence_seconds` 时，继续向后合并相邻乐句并完整保留句间自然呼吸气口）；
     - `maximum_seconds: 36.0`（灵活切分上限，校验规则更新为 `0.25 <= minimum_seconds <= target_min_seconds <= maximum_seconds <= 36.0`）；
     - `long_silence_seconds: 1.2`（长段静音隔断阈值：遇到 `>= 1.2 s` 的长段静音/间奏时立即在静音边界自然收束，禁止跨大段间奏强行拼句）；
     - `breath_lead_seconds: 0.12`（呼吸前导保护余量：在 `[target_min_seconds, maximum_seconds]` 区间内优先选择最深长静音或下一句吸气前的低能量静默谷底落刀，使吸气前导完整留在下一句句首，严禁腰斩吸气声或元音尾音；仅当连续有声段超过 `36.0 s` 且无任何合法静音谷底时才标记 `oversized_unsegmentable` 过滤并记入报告）。
2. **长句 ASR 与全局最大句长同步放宽**：
   - `Qwen3ASRDmlModel` 推理保持分块编码（`asr_chunk_seconds: 12.0`、`asr_memory_chunks: 2` 可配），默认 `max_decode_tokens` 从 `256` 提升至 `512`，确保 `36 s` 多句歌词不因解码 token 上限截断；`TiFA`、`GAME` 与 `RMVPE` 均在完整 `12~36 s` 切片上对齐提取。
   - `basics/config.py` 中 `Config.data['max_phrase_seconds']` 默认值放宽至 `42.0`（容纳最长 `36.0 s` 目标句 + 最长 `4.0 s` 只读前窗 + `0.30 s` `SP` 间隔余量）。

### G.2 跨句情绪衔接短前文滑窗（相邻乐句 `2~4s` 只读上下文）
1. **同源相邻乐句拓扑记录**：
   - 预处理在 `full_label`（同曲连续编号/时间相邻记录）与 `no_label`（同原录音连续切片）的 `source_record` 及 `manifest.json` 条目索引中显式写入：`prev_uid`（同源同歌手紧邻上一句 `uid`；若无前句或两句在原录音中间隔超过 `neighbor_max_gap_seconds: 3.0` 则为 `null`）、`speaker_id`、`dataset_name`、`source_audio`、`source_start_s`、`source_end_s`。
2. **只读上下文跨句承接机制**：
   - 在相邻乐句前拼入上一句末尾 `2.0~4.0 s` 作为**只读前文上下文**：前文帧与前文音素完整参与 `ScoreEncoder`、`VarianceSinger`、`AcousticSinger` 全层自注意力编码与 `ShallowReflow` 全句 ODE 积分（赋予当前句跨句呼吸承接、强弱动态惯性与共振峰情绪过渡），但通过独立 `loss_frame_mask` / `loss_token_mask` **完全排除在一切损失计算之外**，避免整曲全帧率自注意力 $O(T^2)$ 的算力爆炸。
   - 原生乐谱/分句推理可选支持传入上一句末尾 `2.0~4.0 s` 只读前缀并在输出时自动裁除前缀音频，三图 ONNX 的公开输入输出张量签名保持不变。

### G.3 预处理参数多样性与二值化缓存增量增删改
1. **丰富预处理与 `no_label` 参数多样性**：
   - `configs/dataset.yaml` 顶层 `auto_labeling` 及 `datasets` 单条目局部覆盖（单条目允许按需覆写任意 `auto_labeling` 子键）支持完整参数集：`minimum_seconds`、`target_min_seconds`、`maximum_seconds`、`long_silence_seconds`、`breath_lead_seconds`、`silence_threshold_db`、`min_silence_hop_ms`、`max_sil_kept_ms`、`asr_chunk_seconds`、`asr_memory_chunks`、`max_decode_tokens`、`min_asr_probability`、`min_tifa_similarity`、`onset_tolerance`、`game_boundary_threshold`、`game_boundary_radius`、`game_estimator_threshold`、`game_steps`。
   - `analysis` / `preprocessing` 支持配置 `vr_checkpoint`（默认 `checkpoints/vr/model.pt`）、`vr_device`（`cpu` / `cuda` / `auto`）、`minimum_rms_dbfs`、`min_observation_quality`、`neighbor_max_gap_seconds`，并在 `scripts/binarize.py` 提供对应的 CLI 覆盖选项。
2. **二值化文件增量增、删、改与紧缩（无需每次全量重跑预处理）**：
   - 将缓存绑定解耦为两层：
     - **核心特征契约绑定 `core_producer_sha256`**：仅绑定采样率、`hop_size`、32 维 `state_contract`、`RMVPE` / `VR` / `analyzer.onnx` / `pitch.onnx` 权重与特征提取核心代码、以及 `phoneme_policy` 词表基础；
     - **样本级输入绑定 `item_input_sha256`**：绑定单条 `uid` 的源音频 SHA、对齐/自动标注切片 SHA、声道策略及该数据集条目的局部提取参数。
   - `V3FeatureCache` 与 `scripts/binarize.py` 支持在同一 `core_producer_sha256` 下对已有二值化目录做事务安全的增量增删改：
     - **增量新增（`--incremental`）**：新增注册数据集或向已有数据集添加音频时，SQLite `items` 中 `uid` 与 `item_input_sha256` 未变的已提交记录直接 O(1) 复用现有 `features.data` / `analysis.data` 偏移，仅提取新增样本并追加写盘；新歌手按 `_retain_tables` 仅追加到 `speakers` 末尾，绝不重排既有 ID。
     - **增量删除（`--remove-dataset <name>` / `--remove-uid <uid>` / `--prune-removed`）**：从 SQLite 索引与新封口 `manifest.json` 中原子摘除指定来源或已从 `dataset.yaml` 移除的条目，将对应旧字节区间记入 `cleanup` 退休账本，其余数据集零重算。
     - **局部修改重算（`--update-dataset <name>` / `--recompute-analysis-only`）**：仅对局部参数变更的单个数据集重跑自动标注/特征并替换其索引偏移；`--recompute-analysis-only` 直接复用 `features.data`（波形、Mel、对齐、RMVPE F0）仅重算 `analysis.data`（如更新 `VR` 高频带或口腔投影参数），重新统计 `supervision_coverage` 并原子重封口 `manifest.json`。
     - **离线紧缩（`--compact`）**：按当前活跃 `items` 流式拷贝有效块生成无碎片的 `features.data` / `analysis.data`，校验全部条目 SHA256 后原子替换并清空 `cleanup` 退休碎片，零模型推理开销释放磁盘空间。

### G.4 训练期 `0~4s` 同歌手同音色只读前窗数据增强 + `0.15~0.3s` `SP` 静音间隔
1. **采样策略（仅 `split == 'train'` 启用，验证/测试集固定关闭随机异句拼窗）**：
   - `training.context_prob_zero: 0.25`：以 `25%` 概率取 `0 s` 前文（保证单句或首句无前文推理时的稳定性）；
   - 其余 `75%` 概率启用只读前窗（长度在 `[training.context_min_seconds, training.context_max_seconds]` 默认 `[0.5, 4.0] s`，相邻句优先区间 `[2.0, 4.0] s` 采样）：
     - 若当前样本存在紧邻前句 `prev_uid`，以 `training.context_neighbor_prob: 0.70` 优先截取真实上一句末尾 `2.0~4.0 s`；
     - 否则从**同一歌手且同一音色来源**（相同 `speaker_id` 且相同 `dataset_name` / 显式同音色组，严禁跨歌手或跨不同音色库混拼）的训练样本池中确定性随机抽取一条样本截取末尾 `0.5~4.0 s`。
2. **前窗与本句之间插入 `0.15~0.30 s` 静音 `"SP"`**：
   - 当采样出非零前窗（`T_ctx > 0` 帧）时，在前窗与当前目标音频之间插入时长均匀采样自 `[training.context_sp_min_seconds, training.context_sp_max_seconds]`（默认 `[0.15, 0.30] s`，`T_sp = round(t_sp * sr / hop_size)`）的全局静音音素 `"SP"`：
     - 谱面与相位：拼接 `[前窗尾部 tokens, 全局 'SP'(duration=T_sp, note_rest=True, note_midi=0), 当前目标句 tokens]`；当前目标句自身的 `note_phase`、`phone_phase`、`note_duration` 与音符局部边界保持原值不变，`mel2ph` 非零索引按前缀总音素数平移。
     - 声学与状态：`SP` 区间内 `waveform = 0.0`、`mel = MEL_LOG_FLOOR`、`f0 = 0.0`、`voiced = False`、`state` 取合法静音编码（`voiced = -1`，能量/高频 dB 轴取下界 `-1`，其余无声轴取 `0`），`frame_mask = True`。
3. **只读掩码零梯度泄漏契约（`loss_frame_mask` & `loss_token_mask`）**：
   - 批字典新增 `loss_frame_mask`（`bool [B, T]`，前窗 `T_ctx` 帧、插入 `T_sp` 帧与尾部 padding 均为 `False`，仅目标句有效帧为 `True`）与 `loss_token_mask`（`bool [B, N]`，仅目标句有效音素为 `True`；`0 s` 前文时退化为原有效掩码）。
   - `VAR` 与 `ACO` 所有监督项（时长、F0/清浊、32 维物理状态、口腔轨迹与三值极性、粗 Mel、ShallowReflow 流匹配 `flow_loss` 与 8 步 `flow_endpoint`、双极性宏观包络与差分、`oral_gain_decoupling` 成对增益响应、以及 `waveform_training.py:choose_window` 抽取的 `0.5~1.0 s` 声码器波形反传短窗）**一律严格限定在 `loss_frame_mask` / `loss_token_mask` 内采样和计权**。
   - `FrameBatchSampler` 帧预算计入最大前窗与 `SP` 帧上界（`T_ctx_max + T_sp_max`），且前窗随机抽样由 `(seed, epoch, index)` 纯函数寻址，确保多 worker 预取与断点恢复严格可复现。

### G.5 ACO 训练前向 32 维物理状态输入微高斯抖动
1. **纯净目标与不动主音高硬边界**：
   - 目标音频 `batch['waveform']`、目标 `batch['mel']`、目标宏观包络 `batch['macro_env']`、物理状态监督真值 `batch['state_target']`（含 `micro_contact` 读取的接触商真值）**保持 100% 纯净，严禁加噪**。
   - 喂给 `AcousticSinger` 的主 `f0`、主 `voiced` 条件张量，以及 32 维条件 `state` 中的音高与清浊主轴（索引 `0..5`：`f0`, `base_cents`, `transition_cents`, `vibrato_cents`, `voiced`）**完全不动（零抖动）**，杜绝 `f0` 主条件与 `state` 内部分解音高产生非物理矛盾。
2. **编码空间 `[-1, 1]` 极轻微高斯抖动**：
   - 仅当 `AcousticSinger` 处于训练有梯度前向（`model.training and torch.is_grad_enabled()` 且非导出）时，对喂给 `ACO` 的剩余物理状态轴（索引 `5..32`：`voicing_probability`、`local_probability_mass`、`vibrato_rate_hz`、`vibrato_extent_cents`、`egg_contact_quotient`、`hf_harmonic_db_0..3`、`hf_aperiodic_db_0..3`、`onset_*`、`dyn_*`、`oral_projection`，可通过 `training.aco_state_jitter_groups` 配置）在编码空间 `[-1, 1]` 内叠加极轻微高斯噪声：
     - 每条样本采样标准差 $\sigma_b \sim \mathcal{U}(\text{std\_min}, \text{std\_max})$，默认 `training.aco_state_jitter_std_min: 0.01`、`training.aco_state_jitter_std_max: 0.02`（设为 `0.0` 时关闭）；
     - 抖动后立即执行 `.clamp(-1.0, 1.0)` 并按 `frame_mask` 清零 padding 位置；
     - 当同批触发 `D` 节 `gain_decoupled_forward` 成对增益分支时，基准路与增益路共享同一份抖动增量，避免随机抖动污染固定构音增益差分损失；
     - 验证（`eval()`）、原生推理与 ONNX 导出严格零抖动。

### G.6 `checkpoints/vr` 谐波/非周期分离接管高频 8 维标签
1. **职责分工与契约零破坏**：
   - 保留 `checkpoints/analyzer/analyzer.onnx` 负责其独有的 `egg_contact_quotient`（`obs[2]`）与口腔动作投影源观测（`obs[13:119]` tMRI/UTI/EMA），保留 `pitch.onnx` 负责周期清晰度辅助门控。
   - 32 维物理状态中的 8 维高频能量（索引 `10..14` 的 `hf_harmonic_db_0..3` 与索引 `14..18` 的 `hf_aperiodic_db_0..3`，频带固定为 `HF_BANDS_HZ = ((6000, 8000), (8000, 12000), (12000, 16000), (16000, 20000))` Hz，范围固定 `[-120.0, 20.0] dB`）**改由 `checkpoints/vr`（`config.yaml` + `model.pt`，OpenVPI `CascadedNet`）分离出的 `harmonic` 与 `aperiodic` 两轨直接按同频段 STFT 计算**。
   - `basics/contract.py` 的 32 维字段名、数值区间、`contract_hash()`、模型结构与导出格式保持 100% 不变。
2. **精确分离与同频段 STFT 计算规范**：
   - 将 `CascadedNet` 推理实现内聚迁入项目自有模块（如 `modules/hnsep/vr/` 与 `preprocessing/vr_separator.py`），读取项目相对路径 `checkpoints/vr/config.yaml`（`sr: 44100, n_fft: 2048, hop_length: 512, n_out: 32, n_out_lstm: 128, is_mono: true`）与 `checkpoints/vr/model.pt`。
   - 对 `44.1 kHz` 单声道波形 `wave`（$[N]$）：`wave_harmonic = sep_model.predict_from_audio(wave[None, None, :])[0, 0]`（精确裁回原长 $N$），`wave_aperiodic = wave - wave_harmonic`。
   - 在与 `waveform_features` 完全对齐的帧网格 `centers = np.arange(frames) * hop_size`（`frames = len(wave) // hop_size`）上，使用 `n_fft = 2048`、Hann 窗分别计算 `wave_harmonic` 与 `wave_aperiodic` 的短时功率谱，在四个 `HF_BANDS_HZ` 频带内求归一化均方功率并转为 dBFS（$10 \log_{10}(\max(P_{\text{band}}, 10^{-12}))$，严格验证静音与满幅正弦响应落在 `[-120.0, 20.0] dB` 内）。
   - 继续严格执行原始采样率 Nyquist 带宽门控（`upper > min(source_sample_rate, sample_rate) / 2` 的子带 mask 置 `False`、权重置 `0.0`）与 `signal_mask` 静音门控；有效频带与有信号帧的监督权重置 `1.0`。
   - `_onset_features` 中的高频谐噪对比度 `contrast`（驱动 `onset_glottal_stiffness`、`onset_breathy_ratio` 与三态 `onset`）以及 `acoustic_observations` 同步切换为使用 `VR` 算出的 8 维高频谐噪 dB 值。
   - 将 `checkpoints/vr/model.pt` 与 `checkpoints/vr/config.yaml` 纳入 `scripts/doctor.py`、`v3_cache.py:producer_binding()` 与 `scripts/sync_cloud.py` 模型清单。

### G.7 `no_label` 切片前整曲级纯线性有声段 LUFS 响度对齐（零微观/宏观波形失真追加项）
1. **微观与宏观波形 100% 零失真硬约束**：
   - 对 `data/no_label` 的每首完整原始干声，在**读入单声道波形后、`slice_recording` 切片之前**，仅施加**整曲唯一的正标量纯线性增益** $x_{\text{norm}}[n] = g \cdot x[n]$（$g > 0$，原始 `data/no_label` 文件保持 100% 只读不改，线性平移后的采样仅用于切分并写入 `artifacts/.../auto_labels/<source>/wavs/`）。
   - **严禁做切片级（Per-slice）响度标准化或按单切片 Peak 顶满提升**（否则会抹平主歌弱气声与副歌强高潮的真实声压差、制造 `2~4 s` 跨句只读前窗电平断层，并把弱声句底噪拉过 `signal_mask` 污染 `hf_aperiodic_db`）。
   - **严禁挂载任何动态压缩器、限幅器（Limiter）、`tanh` 软削波或改变相位的非线性/高通滤波器**：纯标量乘法严格保证微观声门闭合尖峰的正负半波不对称比、偏度、波峰因数（Crest Factor）、相邻基频周期相干度、全频带谐波锁相、谐波峰谷比、宏观水滴形长音包络、同曲句间相对动态差以及 `dyn_velocity`（$\frac{d}{dt}\ln(g \cdot \text{RMS}) = \frac{d}{dt}\ln\text{RMS}$）100% 恒等不变，同时消除跨曲 `10~18 dB` 录音电平标尺错位。
2. **算法、参数与可审计回执契约（并入 `auto_labeling` 全局与单数据集局部覆盖）**：
   - `loudness_norm_enabled: true`：默认对 `no_label` 原曲开启整曲纯线性响度对齐，支持单数据集显式设为 `false`。
   - `target_lufs: -19.0`：按 ITU-R BS.1770 K 加权滤波（仅用于测算响度标量，**绝不**把 K 加权滤波后的音频当输出波形！）加绝对门限（`-70 LUFS`）与相对有声门限（`-10 LU`）计算整首原曲有声段积分响度 $L_{\text{gated}}$，目标线性增益 $g_{\text{db}} = \text{target\_lufs} - L_{\text{gated}}$（对齐 `full_label` 棚录干声 `-18 ~ -20 LUFS` 中心）。
   - `peak_ceiling_dbfs: -1.0`：计算 4x 多相过采样真峰值（True Peak，`dBTP`）；若应用增益后全曲最大真峰值超过 `-1.0 dBTP`，**仅静态下调该曲整曲标量增益** $g_{\text{applied\_db}} = \min(g_{\text{db}}, \text{peak\_ceiling\_dbfs} - \text{true\_peak\_dbfs})$，绝不局部削峰。
   - `max_gain_db: 18.0`：将静态增益限制在 `[-\text{max\_gain\_db}, +\text{max\_gain\_db}]` 内；若整曲有声门控有效块为空或 $L_{\text{gated}} < -55.0\text{ LUFS}$，拒绝放大纯底噪（保持 `0.0 dB` 或按静音废片过滤报告）。
   - 审计与增量缓存联动：在自动标注 `report.json` 的 `raw_recordings` 与切片 JSONL 中记录 `measured_lufs`、`applied_gain_db`、`true_peak_dbfs_before`、`true_peak_dbfs_after`，并将上述响度配置纳入自动标注契约与单样本 `item_input_sha256`。

---

## H. 2026-12-10 跨唱法声学与 GTSinger 全量实测驱动的物理耦合、去气躁与动态张力升级规范

本节基于三首专业现场去混响干声（民族：向安怡《美丽家园》；流行歌剧：李炜铃《当时 Live》；流行：王凯琪《一颗星的夜 Live》）的 0-10 kHz 窄带频谱、30 ms 微观波形与声门代理全曲实测，以及 `data/full_label/Gtsingers` 全部 **13,966 条**棚录干声（中/英/日 3 语种、7 位歌手、7 类技巧对照分组）的同尺度统计，对 v3 的损失函数、强弱耦合目标、采样策略与验证看板作增量升级。**全程保持现有 32 维物理状态契约（`basics/contract.py`）、已落盘二进制缓存格式与导出声库接口（`chaosinger.v3.onnx.v1`）100% 不变，无需重跑预处理缓存。**

### H.0 跨唱法与 13,966 条 GTSinger 实测基准及两条边界修订
1. **已证实的普适底座（必须强化）**：
   - **连续物理状态流形路线完全成立**：GTSinger 13,966 条实测显示，从 `Breathy -> Falsetto -> Mixed_Voice -> Control -> Pharyngeal`，五项连续物理指标呈严格单调阶梯：`H1-H2`（`+11.7 -> +9.2 -> +7.8 -> +5.0 -> +2.2 dB`）、`H1-A3`（`+35.4 -> +18.3 dB`）、`SF 2.4-4.5k`（`-29.2 -> -18.1 dB`）、`PVR 2-8k`（`14.7 -> 21.8 dB`）、`Crest`（`6.11 -> 7.63 dB`）。严禁重新引入任何离散唱法/假声分类头。
   - **真人任何唱法（含纯 `Breathy` 气声）的微观波形均极度锁相**：去混响后李炜铃 `cycle_coh = 0.991`、王凯琪 `0.996`，GTSinger 全部 7 位歌手与 7 类技巧均稳在 `0.993-0.998`（含 `Breathy = 0.996`）。“圆润细腻气声”的物理本质是 **2 kHz 以下低频基频骨架高度锁相平滑正弦化 + 高频受控轻晕染**，与 SVS 周期锁相崩坏导致的“气躁”截然不同。
   - **强声实声高频延伸至 8-10 kHz 保持高谐波峰谷比**：三位现场歌手强声 `PVR 2-8 kHz` 均达 `28.2-30.5 dB`；流行强声胸声紧闭合（王凯琪 `H1-H2 = -6.0 dB`）在 `4-8 kHz` 峰谷比高达 `25.2 dB`（高于歌剧 `20.0 dB`），直通 10 kHz。
2. **两条正式修订（防过度泛化）**：
   - **修订 1（流行弱声气声边界）**：不得硬性假设“元音主体不允许出现气声”。流行弱声元音可在 `2.5-8 kHz` 主动铺一层均匀轻气声（王凯琪弱声 `6-12 kHz` 占比反比高潮高 `3.1 dB`，`PVR` 降至 `16.0 dB`），但必须严格绑定弱闭合与 `< 2 kHz` 极高周期相干度，并在推大响度时自动退潮让位给锐利谐波。
   - **修订 2（颤音与滑腔的唱法分化）**：不得把“宽幅渐起颤音”强加给所有长音。民族/流行歌剧以渐起颤音（深度 `217c`, `bloom = 1.85x`）与 `2.4-4.5 kHz` 共振峰扫频为主；流行唱法高潮长音常为高稳直音（深度 `94c`, `bloom = 0.78x`），而画面感高度依赖大幅起音滑腔（中位 `263c`, `69% > 100c`）与句尾下坠（`24% < -100c`）。
3. **棚录数据天花板诊断**：
   - GTSinger 弱声（`<= p25`）与强声（`>= p75`）之间的耦合几乎水平（`SF` 差 `0.0 dB`、`H1-H2` 差 `0.5 dB`、动态范围中位 `10.5 dB`），而专业现场强弱声是剧烈非线性重构（王凯琪 `H1-H2` 跨度 `16.5 dB`、李炜铃 `SF` 跨度 `+14.3 dB`、动态 `16.1-19.3 dB`）。因此必须在损失与采样上显式保护强弱非线性耦合与长句动态。

### H.1 ACO 波形与频谱损失升级（`training/waveform_losses.py` 与 `configs/base.yaml`）
所有新增项均严格为**逐窗相对 GT 的可微监督（保留 VJP）**，仅在 `voiced & frame_mask` 有声段生效，严禁向任何唱法强加固定常数目标：
1. **低频基频骨架周期锁相损失（`lf_cycle_coherence`，默认权重 `0.05`）**：
   - 与现有 `hf_glottal_modulation`（`5-11 kHz` 高频包络周期相关）互补：对预测波形与 GT 波形先经可微 FFT 低通（`<= 2000 Hz`，保留基频与低次谐波骨架），再按亚样点滞后 `lag = sample_rate / f0` 计算有声段相邻基频周期归一化相关度 `coh_pred` / `coh_gt`。
   - 仅当 `coh_pred < coh_gt` 时施加单边惩罚 `F.smooth_l1_loss((coh_gt - coh_pred).clamp_min(0), 0)`（或对称 Smooth L1），直接确保弱气声与实声在 `< 2 kHz` 均维持 `>= 0.99` 级别的干净周期锁相，根治弱声发散与实声毛躁。
2. **声门闭合倾斜与歌手共振峰相对 GT 监督（`glottal_tilt`，默认权重 `0.03`）**：
   - 复用 `2048/4096` 点 STFT 幅度谱，在有声帧内提取 `H1`（`f0` 邻域对数幅值峰值）、`H2`（`2*f0` 邻域峰值）与 `A3`（`2.4-4.5 kHz` 峰值），计算同窗 `(H1 - H2)` 与 `(H1 - A3)` 相对 GT 的 Smooth L1 损失。
   - 迫使 ACO 在接收到不同 `dynamics` + `egg_contact_quotient` 时真实重构声门闭合脉冲与频谱倾斜（从圆润正弦波翻转到尖锐声门脉冲 + 阻尼振铃），而非线性缩放音量。
3. **谐波谷底损失升级为双频段 GT 干净度自适应门控（`interharmonic_valley_loss`）**：
   - 将现有 `2-10 kHz` 单一均匀平均拆分为 **`2.0-4.5 kHz`（歌手共振峰带）** 与 **`4.5-10.0 kHz`（流行胸声高频延伸带）** 两个子带（默认等权或 `0.55 / 0.45`），防止高频延伸段被中频淹没。
   - 引入基于同窗 GT 实测谐波峰谷干净度的软权重 `w_gt = clamp((gt_pvr_db - 12.0) / 14.0, min=0.25, max=1.0)`（仅作无梯度权重系数）：GT 越纯净的强实声帧权重拉满、严禁宽带噪声填谷；GT 为流行弱气声的帧仍只惩罚“超出 GT 谷底的多余气躁”，绝不误伤柔和气声纹理。

### H.2 VAR 强弱-闭合动态联动与起音/收尾滑腔保真（`training/physical_objective.py`）
1. **关键物理耦合轴一阶时间差分（变化率）监督（`state_coupling_diff`，默认权重 `0.05`）**：
   - 在现有帧级 Smooth L1 与 `macro_difference` 之外，对 `egg_contact_quotient`、`dyn_log_rms`、`dyn_sf_ring`、`hf_harmonic`（4 维）与 `hf_aperiodic`（4 维）沿时间轴计算相邻帧一阶差分（受双邻帧均有效掩码约束），直接监督“推响度 -> 闭合收紧 -> 2.4-4.5 kHz 共振抬升 -> 高频气声退潮”的同步斜率变化。
2. **音符起音/收尾 150 ms 滑腔局部加权（`glide_edge_weight: 1.5`）**：
   - 在 VAR 的音高轨迹监督（`base_cents + transition_cents`）中，对每个有声音符边界前后 `150 ms` 内的有效帧施加适度局部加权（默认 `1.5x`，不改中段稳态权重），保住流行唱法的大幅起音滑腔与句尾自然下坠，同时绝不对直音长音强造颤音。

### H.3 预训练/精调数据分工与强弱分层验证看板
1. **预训练高动态长句采样补偿（可选配置项，默认关闭或轻度开启）**：
   - 明确分工：`GTSinger` 提供覆盖 `Breathy -> Pharyngeal` 全闭合谱的正交物理基底；`12-36 s` 宽动态专业现场干声（`no_label` 与高动态 `full_label`）负责撑开动态与谐波天花板。
   - 在训练数据采样器中支持可选的 `dynamic_range_oversample`（按缓存内已记录的句内有效动态范围与句长计算轻度采样权重，上限 `<= 2.0x`），防止短句平稳棚录淹没长句高动态张力。
2. **验证与预览验收新增强弱分层物理指标**：
   - 在 ACO/VAR 验证汇总 JSON 与 TensorBoard 中，按每条样本有声帧 RMS 的 `Soft (<= p25)` 与 `Loud (>= p75)` 分层汇报：`lf_cycle_coh`（`<2 kHz` 周期相干度）、`pvr_2_4p5k_db`、`pvr_4p5_10k_db`、`h1_h2_soft_to_loud_delta_db` 与 `sf_soft_to_loud_delta_db`，并与同批 GT 对照，形成“去气躁 + 强弱非线性重构”的硬核可审计验收门槛。

### H.4 执行范围与验收门禁
- 同步落地至 `H:\Chaosinger\v3` 与 `H:\Chaosinger\v3-flash`（若云端可连接则一并同步，不可连接时记录明确状态），并补充单元测试覆盖：
  1. `lf_cycle_coherence`、`glottal_tilt` 与双频段自适应 `interharmonic_valley_loss` 的数值有限性、纯静音/padding 零梯度及 VJP 反传；
  2. `state_coupling_diff` 与起音/收尾 150 ms 加权在只读前文滑窗 `loss_frame_mask` 下严格零泄漏；
  3. 32 维契约哈希、现有二进制缓存与 ONNX 导出契约 100% 向后兼容；
  4. 跑通对应单测与现有完整回归测试，不启动正式长训。
