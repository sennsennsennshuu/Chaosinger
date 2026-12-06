# Chaosinger v2 技术合同与公开源码说明

更新日期：2026-12-06。本文汇总 Chaosinger v2 的**四轴独立声区正式合同（`revision 2`）**与**公开源码边界、安装前提及发布核验规则**。项目总览与日常命令见 [README.md](../README.md)。

---

## 一、四轴独立声区正式合同（revision 2）

本节描述 Chaosinger v2 的四轴独立声区软件与训练表示；合成张量工程测试仅验证契约、梯度与导出连通性，不代表新声库音质验收。

### 1. 输入和状态

`model.registration_control_revision` 只接受整数 `2`。四轴固定为 `chest, head, mix, falsetto`，位于 19 维状态的索引 `12,13,14,15`。各轴独立 sigmoid，范围为 `0..1`，不要求和为 1，不自动重缩放其它轴。起音的三类 softmax 语义保持。

谱面覆盖字段为 `registration_strengths`。谱面的 `NaN` 表示该项自动，不得传入 ONNX；图内对应值置 `0`、mask 置 `0`。显式 `0` 对应 mask 为 `1`。ONNX 的 `registration_strengths` 与 `registration_mask` 都是 `[B,T,4]`。只覆盖一轴时，另三轴保留各自预测；同时覆盖四个 `1` 是合法输入。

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

### 2. 跨阶段身份与版本隔离

- VAR 接口：`chaosinger.v2.onnx.variance.v4`
- ACO 接口：`chaosinger.v2.onnx.acoustic.v4`
- 图 metadata：`chaosinger.registration_control_revision=2`
- 权重必须持久化整数标量 `_registration_contract_revision=2`
- ACO 条件缓存：`chaosinger.acoustic_cache.v2`
- VAR 状态锚：`chaosinger.variance_state_anchor.v2`

读取原始 checkpoint 时先核对 revision，再进行配置标准化；不能利用新配置默认值补出缺失的旧合同。即使张量形状相同或调用者使用 `strict=False`，旧权重也拒绝加载。旧 cache、teacher 和 anchor 均需重新生成，不能只修改 manifest 或配置数字。

### 3. 正式训练路径与工程验收

先后验对齐使用逐轴 Bernoulli KL，状态锚逐轴比对，时间平滑保留每轴独立语义。Mel、Flow、F0、清浊、时长及现有梯度边界保持。新数据没有独立的胸声／头声／混声／假声物理真值；本实现提供独立数值控制和学习路径，不证明已获得生理解耦。正式训练完成后，还必须以固定歌手、音素和音高的逐轴干预及听辨验收效果。

本地和云端正式配置分别保留其原有硬件、数据与学习率设置，仅统一新合同。CPU 工程验收入口为 `python -B -m test.test_registration_v2_suite`，不执行优化器更新。

### 4. TuneLab 插件产品分线

两版 Windows x64 TuneLab 插件通过 GitHub Releases 分别发布且互斥：

- **TLX 2.3.5**：旧声库专版，只接受旧 `convex_weights_v1` 声库，不加载新独立声区声库。
- **TLX 2.4.1**：新独立声区专版，只接受上述 `independent_strengths_v1` 新合同（VAR／ACO v4），不包含旧声库的解析、补全或运行分支。

两版插件均不含声库、RMVPE 或训练数据；新程序与插件准备完成不表示新声库已经训练完成，两者须分别交付和验收。

---

## 二、公开源码边界与发布检查

本仓库公开程序、通用配置、示例输入与可独立运行的通用检查。模型定义属于源码；训练权重、ONNX 图、歌手向量、声库包、录音与训练缓存不随仓库分发。

### 1. 文件选择与训练配方边界

根目录 `.gitignore` 采用白名单：公开 Python 源码树、三份主配置及数据来源模板、词典、示例乐谱、指定检查与本文档（`docs/reference.md`）。本地 `configs/datasets.yaml` 不入库，使用者从 `configs/dataset.yaml` 创建自己的配置。`configs/base.yaml` 已包含全部共同默认值（含 `model.registration_control_revision: 2`），两个任务直接继承它，无需额外默认层文件。

本地 `TODO.md`、`use.md`、历史实验说明、测试产物、部署记录、浏览器记录、TensorBoard 事件、运行环境、运行库 wheel 与本机凭据均不在公开集合。依赖历史研究驱动的一次性采用脚本也不作为通用训练入口发布。这些文件继续保留在原位置，准备公开源码不等于删除本地资产。公开目录与 ZIP 仍保留 `artifacts/`、`checkpoints/`、`data/` 三处目录骨架，每处只允许零字节 `.gitkeep`，其余内容仍受忽略规则与独立白名单阻断。

训练配方核对已选 VAR 68k 与 ACO 60512 完整权重的内嵌配置；保留已确认的共同学习率、主批量、音频规格和目标权重。ACO 的正式 Flow 纹理监督使用 `flow_singing_endpoint_samples: 1`，直接接替原纹理计算位置，保持原 `3000/6000` 预热日程；迁移比例固定为 `1`，避免额外叠加或重复渐入。研究父的 `60000/64` 接续日程不作为从零训练默认值。平均底模、10k 永久加最近 5 次保留及 `direct_trimmed` 执行方式继续生效；本机实验名、私人教师断点路径和权重本身不写入公开配置。

### 2. 安装前提

当前唯一依赖清单仍是 `requirements.txt`，不在发布阶段悄悄更换 ABI 或依赖版本。其中两份 Windows x64 / 标准 CPython 3.15 运行库 wheel 需由使用者自行准备：

```text
runtime/wheels/onnxruntime-1.32.0-cp315-cp315-win_amd64.whl
runtime/dependencies/h5py/h5py-3.16.0-cp315-cp315-win_amd64.whl
```

它们是运行库安装文件，但不随源码发布；运行库归档也可能内含示例模型。当前公开索引没有这两个版本对应的 `cp315 / win_amd64` wheel，不能把普通 `pip install` 描述成已验证的完整安装方案。需要自行按相同版本与 ABI 构建，或提供经过来源和完整性核验的匹配 wheel。安装入口会在缺文件时提前停止，不会先创建环境或安装一半后再因缺 wheel 失败。

解释器、外部音高提取器、辅助分析器及声码器资产也需另行准备；其许可、音频规格和元信息需各自匹配。没有这些资产时，可核对公开源码和配置，不能直接合成歌声。

### 3. 本地核验与打包

在已具备项目环境的根目录执行：

```powershell
.\env\Scripts\python.exe -B -m unittest test.test_github_release -v
.\env\Scripts\python.exe -B -m test.test_registration_v2_suite
.\env\Scripts\python.exe -B -m scripts.prepare_github
```

`test.test_github_release` 核验公开白名单、敏感信息阻断与内部导入闭包；`test.test_registration_v2_suite` 在无模型权重的情况下核验 27 项四轴独立声区 CPU 前后向、旧版本拒绝与 ONNX/ORT 导出检查。公开检查中的真实声码器梯度项、TensorBoard 真音频项需要另外准备匹配的外部权重及配置，缺少时会明确标记为跳过；纯源码检查通过不表示这两项已执行或通过。

发布工具使用 Git 自身的忽略规则枚举文件，再用独立路径白名单、UTF-8 / Python 语法、内部静态导入闭包和敏感内容规则复核，并为每个文件记录 SHA-256。检查包括函数中的延迟导入以及通用检查夹具，不能把本机存在但未打包当作依赖完整。若已有根仓库，也检查已经跟踪但本应排除的文件；忽略规则不会掩盖这些错误。

需要可上传的目录和 ZIP 时，明确选择项目内的新目标：

```powershell
.\env\Scripts\python.exe -B -m scripts.prepare_github `
  --out .maintenance/github_release/source `
  --archive .maintenance/github_release/Chaosinger-source.zip `
  --report .maintenance/github_release/report.json
```

只复制通过核验的文件；副本和 ZIP 内容均逐项核对摘要。已存在的目标拒绝覆盖，回执、审计索引和 ZIP 不会放进公开源码快照。工具不执行网络上传、远端建库、提交或推送，也不初始化项目根仓库或删除任何模型、数据、旧产物。

本地敏感模式扫描有明确覆盖边界；上传前仍应审阅最终目录与文件清单，不能把若干模式匹配未命中当作所有潜在信息都已获得公开授权。
