# 四轴独立声区正式合同

更新日期：2026-12-06（初始定稿：2026-12-04）。本文描述 Chaosinger v2 的四轴独立声区软件与训练表示；合成张量工程测试仅验证契约、梯度与导出连通性，不代表新声库音质验收。总览见 [README.md](../README.md)，公开源码与发布边界见 [docs/github_upload.md](github_upload.md)。

## 输入和状态

`model.registration_control_revision` 只接受整数 `2`。四轴固定为
`chest, head, mix, falsetto`，位于 19 维状态的索引 `12,13,14,15`。
各轴独立 sigmoid，范围为 0..1，不要求和为 1，不自动重缩放其它轴。
起音的三类 softmax 语义保持。

谱面覆盖字段为 `registration_strengths`。谱面的 NaN 表示该项自动，
不得传入 ONNX；图内对应值置 0、mask 置 0。显式 0 对应 mask 为 1。
ONNX 的 `registration_strengths` 与 `registration_mask` 都是 `[B,T,4]`。
只覆盖一轴时，另三轴保留各自预测；同时覆盖四个 1 是合法输入。

导出清单中的合同为：

```json
{
  "version": "chaosinger.v2.registration.v2",
  "encoding": "independent_strengths_v1",
  "order": ["chest", "head", "mix", "falsetto"],
  "state_indices": [12, 13, 14, 15],
  "score_field": "registration_strengths",
  "intermediate_values_allowed": true
}
```

## 跨阶段身份

- VAR 接口：`chaosinger.v2.onnx.variance.v4`。
- ACO 接口：`chaosinger.v2.onnx.acoustic.v4`。
- 图 metadata：`chaosinger.registration_control_revision=2`。
- 权重必须持久化整数标量 `_registration_contract_revision=2`。
- ACO 条件缓存：`chaosinger.acoustic_cache.v2`。
- VAR 状态锚：`chaosinger.variance_state_anchor.v2`。

读取原始 checkpoint 时先核对 revision，再进行配置标准化；不能利用新配置默认值
补出缺失的旧合同。即使张量形状相同或调用者使用 `strict=False`，旧权重也拒绝加载。
旧 cache、teacher 和 anchor 均需重新生成，不能只修改 manifest 或配置数字。

## 正式训练路径

先后验对齐使用逐轴 Bernoulli KL，状态锚逐轴比对，时间平滑保留每轴独立语义。
Mel、Flow、F0、清浊、时长及现有梯度边界保持。新数据没有独立的胸声／头声／混声／
假声物理真值；这次修改提供独立数值控制和学习路径，不证明已获得生理解耦。
正式训练完成后，还必须以固定歌手、音素和音高的逐轴干预及听辨验收效果。

本地和云端正式配置分别保留其原有硬件、数据与学习率设置，仅统一新合同。
CPU 工程验收入口为 `python -B -m test.test_registration_v2_suite`，不执行优化器更新。

## 产品分线

两版 Windows x64 TuneLab 插件通过 GitHub Releases 分别发布且互斥：

- **TLX 2.3.5**：旧声库专版，只接受旧 `convex_weights_v1` 声库，不加载新独立声区声库。
- **TLX 2.4.1**：新独立声区专版，只接受上面的 `independent_strengths_v1` 新合同（VAR／ACO v4），不包含旧声库的解析、补全或运行分支。

两版插件均不含声库、RMVPE 或训练数据；新程序与插件准备完成不表示新声库已经训练完成，两者须分别交付和验收。
