# Chaosinger v3-flash 技术规范

安装、数据登记、预处理及导出命令见[使用手册](../use.md)。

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

本版结构与参数量见 [384d 规格](SPEC_V3_FLASH.md)。

## B. 双轨数据及自动标注

- 完整标注根目录严格写为`data/full_label`，条目`label_mode: full_label`。
- 纯音频根目录严格写为`data/no_lebel`，条目`label_mode: no_label`。
- 支持一键扫描注册两根下的`<dataset_name>`，显式记录语言、歌手、阶段和质量。
  空目录预检须报告命中数量；训练阶段空集必须阻断，不能悄悄回用v2数据。
- 自动标注参考Xiantaidu/Vocal2Midi 2.0混合管线：Slicer按气口静音切为
  最长 36 秒的乐句（默认配置）；Qwen3-ASR-1.7B-dml识别歌词，并兼容pinyinASR、romajiASR、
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
精调仅使用允许该阶段的 full_label 数据（standard 或 high）。阶段选择不能改变底层录音、静默复制目录或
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


## G. 2026-12-09 六项预处理、跨句滑窗、增量缓存、训练增强与 VR 高频分离升级规范

本节为 `v3`（768d）与 `v3-flash`（384d）共享的通用物理与数据链路升级契约；`v3-flash` 的 `384d` 结构与云端原位同步细节请同时遵循 [docs/SPEC_V3_FLASH.md](SPEC_V3_FLASH.md)。

1. **`no_label` 灵活 `12~36 s` 呼吸/长静音切片**：废除 `12.0 s` 硬上限，新增 `target_min_seconds: 12.0`、`maximum_seconds: 36.0`、`long_silence_seconds: 1.2`、`breath_lead_seconds: 0.12`，在相邻句呼吸前或长静音间自然合并且不腰斩吸气与尾音；`Qwen3-ASR` 默认 `max_decode_tokens` 升至 `512`，`Config.data['max_phrase_seconds']` 升至 `42.0`。
2. **跨句情绪衔接短前文滑窗（`2~4 s` 只读上下文）**：预处理记录同源相邻前句 `prev_uid`，拼入上一句末尾 `2.0~4.0 s` 参与编码与自注意力，通过 `loss_frame_mask` / `loss_token_mask` 完全排除在 loss 之外。
3. **预处理参数多样性与二值化增量增删改**：支持全局及单数据集级 `auto_labeling` 细粒度参数覆盖；缓存拆分为 `core_producer_sha256` 与条目级 `item_input_sha256`，`scripts.binarize` 支持 `--incremental`、`--remove-dataset` / `--remove-uid` / `--prune-removed`、`--update-dataset`、`--recompute-analysis-only` 与 `--compact`。
4. **训练期 `0~4 s` 同歌手同音色只读前窗 + `0.15~0.3 s` `SP` 增强**：训练时按 `context_prob_zero: 0.25` 取 `0 s`，其余取紧邻前句（`2~4 s`）或同歌手同音色样本末尾（`0.5~4 s`），并在前窗与目标句间插入 `0.15~0.30 s` 全局 `'SP'` 静音帧（均只读、不计入任何 loss 或声码器裁窗）。
5. **ACO 训练前向物理状态微高斯抖动**：目标音频、目标 Mel 与主 `f0`/`voiced`（及 `state[0..5]` 音高清浊轴）保持 100% 纯净不动，仅在训练前向对 `state[5..32]` 物理状态输入于编码空间 `[-1, 1]` 叠加 `std = 0.01~0.02` 微高斯抖动并夹回 `[-1, 1]`。
6. **`checkpoints/vr` 谐噪分离接管 8 维高频标签**：保留 `analyzer.onnx` 负责 `egg_contact_quotient` 与 4 轴口腔投影，`hf_harmonic_db_0..3` 与 `hf_aperiodic_db_0..3` 改由 `checkpoints/vr`（`CascadedNet`）分离出的 `harmonic` 与 `aperiodic` 两轨按 `6~20 kHz` 四子带同频段 STFT 直接计算，32 维契约哈希、模型结构与对齐 `v2` 的导出声库格式完全不变。
7. **`no_label` 切片前整曲级纯线性有声段 LUFS 响度对齐**：在 `slice_recording` 切片前对每首完整原曲按 ITU-R BS.1770 有声段 Gated LUFS（K 加权仅用于测算响度，不改动原信号频响相位）施加唯一正标量纯线性增益对齐至 `target_lufs: -19.0`，并受 `peak_ceiling_dbfs: -1.0`（4x 真峰值静态上限）与 `max_gain_db: 18.0` 约束；严禁单切片级标准化、单切片峰值拉升或任何压缩器/限幅器/软削波，确保微观声门脉冲不对称度、谐波锁相、宏观水滴包络与句间强弱比例 100% 零失真。

---

## H. 2026-12-10 跨唱法声学与 GTSinger 全量实测驱动的物理耦合、去气躁与动态张力升级规范

本节为 `v3`（768d）与 `v3-flash`（384d）共享的损失、耦合监督与验收升级契约（基于民族/流行歌剧/流行 3 首专业现场干声与 `GTSinger` 全部 13,966 条棚录干声的同尺度实测；完整明细见 `v3` H 节）。**严格保持 32 维物理状态契约、既有二进制缓存与导出声库接口 100% 不变，无需重跑预处理缓存。**

1. **两条唱法边界修订**：（1）流行弱声元音允许在 `2.5-8 kHz` 保留均匀轻气声，但 `< 2 kHz` 低频骨架必须维持 `>= 0.99` 级别周期锁相，且推大响度时气声自动退潮让位给锐利谐波；（2）民族/歌剧以渐起颤音为主，流行高潮长音常为直音配大幅起音滑腔（中位 `263c`）与句尾下坠（`24% < -100c`），严禁对所有长音强加颤音。
2. **ACO 新增两项逐窗相对 GT 的可微波形/声门损失（`training/waveform_losses.py`）**：
   - `lf_cycle_coherence`（默认权重 `0.05`）：`<= 2 kHz` 低通后按亚样点 `lag = sr / f0` 约束相邻基频周期归一化相干度不低于同窗 GT，根治弱气声发散与实声毛躁；
   - `glottal_tilt`（默认权重 `0.03`）：基于 2048/4096 点 STFT 约束同窗 `H1-H2` 与 `H1-A3`（`2.4-4.5 kHz`）相对 GT 的 Smooth L1，迫使 ACO 随 `dynamics + egg` 非线性重构声门脉冲波形。
3. **ACO 谐波谷底损失双频段自适应门控（`interharmonic_valley_loss`）**：拆分为 `2.0-4.5 kHz` 与 `4.5-10.0 kHz` 双子带（覆盖流行强声高次谐波延伸），并按同窗 GT 实测谐噪干净度软加权（无梯度权重 `0.25-1.0`），强实声严禁填谷、弱气声仅罚多余气躁。
4. **VAR 强弱-闭合联动与滑腔保真（`training/physical_objective.py`）**：新增 `state_coupling_diff`（默认权重 `0.05`）监督 `egg_contact_quotient`、`dyn_log_rms`、`dyn_sf_ring`、`hf_harmonic`、`hf_aperiodic` 的相邻帧一阶差分联动；音符边界前后 `150 ms` 音高轨迹施加 `glide_edge_weight: 1.5` 保住流行滑腔与句尾下坠。
5. **采样分工与强弱分层验证看板**：支持可选 `dynamic_range_oversample`（上限 `<= 2.0x`）补偿长句高动态样本；验证汇总新增 `Soft (<= p25)` vs `Loud (>= p75)` 分层的 `lf_cycle_coh`、`pvr_2_4p5k_db`、`pvr_4p5_10k_db`、`h1_h2_soft_to_loud_delta_db` 与 `sf_soft_to_loud_delta_db` 指标。
