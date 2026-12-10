# Chaosinger v3 / v3-flash 训练提速优化 Spec

## 0. 目标与作用范围
- **作用范围**：同步落地至 `H:\Chaosinger\v3`（768d）与 `H:\Chaosinger\v3-flash`（384d），本地门禁全部通过后再同步至云端。
- **硬约束**：
  1. 严格保持 `schema_version: 3`、32 维物理状态契约、ONNX 导出接口（`chaosinger.v3.onnx.v1`）与断点严格续训语义（`strict resume`）不变。
  2. 不削弱模型容量、不引入近似注意力、不恢复 `source_only` 波形梯度截断。
  3. 每项优化须在 `configs/base.yaml` 中保留清晰可配开关，确保 CPU 单元测试、ONNX 导出验真与 CUDA 长训各自安全运行。

---

## 1. 优化项一：GPU 常驻 EMA（消除每步全模型 PCIe 拷回与 CPU 更新）
- **现状定位**：`training/runner.py` 在每次 `optimizer.step()` 后逐参数执行 `self.ema[name].lerp_(value.detach().cpu(), 1. - t.ema_decay)`。对 768d 模型（约 600M 参数、FP32 约 2.4 GB），每步都在训练关键路径上同步执行全量 GPU->CPU 拷贝与 CPU 逐元素计算。
- **修改方案**：
  1. 在 `training` 配置新增：
     - `ema_device: auto`（可选 `auto` / `cuda` / `cpu`；`auto` 在 CUDA 训练且非 CPU 调试时优先与模型同设备）
     - `ema_update_every: 1`（正整数；当用户显式设 `ema_device: cpu` 省显存时，可配合 `ema_update_every > 1`，每 `K` 步更新一次并自动使用等效衰减 `ema_decay ** K`）
  2. 当 EMA 位于 GPU 时：
     - 构造按 `(dtype, device)` 分组的 `ema_params` 与 `model_params` 列表；
     - 每步（或每 `K` 步）用 `torch._foreach_lerp_(ema_list, model_list, 1. - effective_decay)` 原地更新，非浮点 buffer 直接 `copy_`；
     - `save()` 时再执行 `cpu_tree(self.ema)` 落盘，`restore()` 时校验完成后迁回目标 `ema_device`，断点格式与校验完全兼容。
  3. 验证阶段若 `validation_device == ema_device`，直接复用同设备 EMA 权重，避免多余跨设备搬运。

---

## 2. 优化项二：冻结缓存读取提速与 DataLoader `persistent_workers`
- **现状定位**：
  - `preprocessing/v3_cache.py` 中 `FrozenFeatureReader.load_entry()` 每次 `__getitem__` 前后都会调用两次 `_unchanged()` 对 manifest、tables、data 文件与全部生成源码执行 `stat`，`_load_payload()` 每次重新 `open()` 两次并对整块字节重算 `hashlib.sha256`；开启 `0-4 s` 前窗增强后，75% 的样本每步读取两条记录，I/O 与哈希开销翻倍。
  - `training/runner.py` 中 `_loader()` 固定写死 `persistent_workers: False`，每个 epoch 都销毁并重建 worker 进程。
- **修改方案**：
  1. `FrozenFeatureReader` 保持启动时完整绑定与文件身份校验；每个 worker 内维护懒加载的只读文件句柄（或只读 `mmap`），不再逐条重复 `open()/close()`。
  2. 将逐样本内容 SHA256 校验与 `_unchanged()` 改为可配置策略（`training.cache_verify_mode: once` / `every_read`，正式训练默认 `once`：每条样本首次读取时完整验 SHA256 与结构并记入进程内已验集合，后续同进程复用跳过重复哈希；显式设 `every_read` 可恢复逐条强校验用于审计）。
  3. `runner.py` 的 `_loader()` 在 `num_workers > 0` 时启用 `persistent_workers: True`（在 `Trainer.close()` 时安全释放），并将 `DataLoader` 实例跨 epoch 复用；`sampler` 已通过 `(epoch, index)` 传递轮次，确认跨 epoch 与严格续训行为逐位一致。

---

## 3. 优化项三：`torch.compile`、原生融合 `RMSNorm`、RoPE 缓存与 TF32 矩阵精度
- **现状定位**：
  - `modules/neural/split.py` 已预留 `torch.compiler.is_compiling()` 判断，但训练入口尚未接入 `torch.compile`。
  - `modules/neural/blocks.py` 中 `RMSNorm` 为手写多算子组合；`RotaryAttention._rotate()` 每层每步均重新计算 `arange`、`cos`、`sin` 与 `stack`。
  - 未设置 `torch.set_float32_matmul_precision('high')`。
- **修改方案**：
  1. **`RMSNorm` 原生融合**：在非 ONNX 导出路径调用 `F.rms_norm(x, (self.weight.shape[0],), self.weight, 1e-6)`（保留 ONNX 导出兼容分支，确保导出图与 CPU/CUDA ORT 验真不受影响）。
  2. **RoPE `cos`/`sin` 缓存**：在 `RotaryAttention`（或共享旋转缓存）按 `(device, dtype)` 懒缓存 `cos`/`sin` 表，序列长度超出时按需扩展；ONNX 导出路径保持动态位置计算。
  3. **`torch.compile` 开关**：在 `training` 配置新增 `compile: false`（云端 CUDA 可一键设为 `true`）与 `compile_mode: default`，仅对训练图核心前向（主干 / Flow）启用，遇到动态形状时使用 `dynamic=True`，且不影响 checkpoint `state_dict` 键名（保存与加载始终针对未包装原模型 `self.model`）。
  4. **矩阵精度**：新增 `training.float32_matmul_precision: high`（CUDA 环境下生效，CPU 单测不触发），加速 FP32 线性层与声学辅助路径。

---

## 4. 优化项四：细粒度 `gradient_checkpointing` 策略（显存换速度）
- **现状定位**：`configs/base.yaml` 默认 `gradient_checkpointing: true`，所有 `SequenceStack` 层反向时全部重算前向，额外消耗约 25%~30% 训练时间；`v3-flash`（384d）在 RTX 5090 32GB 上显存余量充足。
- **修改方案**：
  1. 扩展 `model.gradient_checkpointing` 支持 `true` / `false` / `flow_only`（布尔向后兼容：`true` 全开，`false` 全关，`flow_only` 仅在 `ResidualFlow` 8 步积分路径开启 checkpointing，关闭主干 `encoder`/`state`/`phonator` 的重算）。
  2. `v3`（768d）默认保持 `true`（可按显存实测切 `flow_only`）；`v3-flash`（384d）在 5090 32GB 实测不 OOM 的前提下默认切为 `flow_only` 或 `false`。

---

## 5. 优化项五：Acoustic 阶段专有提速（coupled 批化、Teacher 跳过、融合 AdamW、窗缓存）
1. **coupled 8 步 Heun 终点批化（针对 `v3-flash` `waveform_samples: 2` / 多样本）**：
   - `training/waveform_training.py` 当前在 `for` 循环中逐条以 `B=1` 跑 8 步 Heun（2 句共 32 次串行 Flow 前向）。
   - 改为将选中的 `K` 条完整乐句按本组最大帧长拼为 `B=K` 的批量张量，一次性跑完 8 步 Heun `model.flow.endpoint(...)`（每句仍按各自 `phrase_index` 独立种子生成噪声，并严格按各自 `frame_mask` 掩码，损失分母保持逐句先均值再跨样本均值）。
2. **跳过全 GT 样本的冻结 Teacher 前向**：
   - `training/runner.py` 的 `condition()` 当前无条件对整批运行冻结 `VarianceSinger` 教师模型。
   - 改为仅对 `(~use_gt) | (batch['state_weight'] <= 0).any(dim=(1, 2)) | (~f0_mask).any(dim=1)` 的样本子集执行 Teacher 前向；若当前微批全部样本均走 GT 且全轴有效，直接跳过 Teacher 推理（在 `teacher_hold_steps` 阶段可省去绝大部分 VAR 前向开销）。
3. **CUDA 融合 AdamW**：
   - `training/optimizers.py` 中，允许通过配置 `adamw_args: {weight_decay: 0.0, fused: true}` 在 CUDA 上启用 PyTorch 原生 `fused=True`（CPU 参数组自动安全回退 `fused=False`，不破坏 CPU 确定性单测）。
4. **STFT 窗函数缓存**：
   - `training/waveform_losses.py` 的 `_spectrum()` 改为按 `(size, device, dtype)` 缓存 `torch.hann_window`，消除每步每尺度重复分配。

---

## 6. 验收与交付标准
1. **正确性与回归**：`v3` 与 `v3-flash` 全部单元测试通过；新增针对 GPU/CPU EMA 等价性、缓存 `once` 校验、coupled 批化 vs 逐句数值一致性、Teacher 子集跳过等价性、`persistent_workers` 跨 epoch 严格续训的单元测试（放 `test/` 且以 `test_` 开头）。
2. **ONNX 契约零回归**：`scripts.preflight` 本地 7 项门禁全部通过，CPU/CUDA ORT 误差不劣化。
3. **速度实测对比**：在同批预算下给出优化前后的单步耗时（VAR / ACO ms/step）与峰值显存对比，确认无 OOM 后再同步云端。
