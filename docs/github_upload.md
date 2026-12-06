# 公开源码准备与本地资产边界

本仓库公开程序、通用配置、示例输入与可独立运行的通用检查。模型定义属于源码；
训练权重、ONNX 图、歌手向量、声库包、录音与训练缓存不随仓库分发。

## 文件选择

根目录 `.gitignore` 采用白名单：公开 Python 源码树、三份主配置及数据来源模板、
词典、示例乐谱、指定检查和公开文档（`docs/github_upload.md` 与
`docs/registration_independent_v2.md`）。本地 `configs/datasets.yaml` 不入库，
使用者从 `configs/dataset.yaml` 创建自己的配置。`configs/base.yaml` 已包含全部
共同默认值（含 `model.registration_control_revision: 2`），两个任务直接继承它，
无需额外默认层文件。

本地 `TODO.md`、`use.md`、历史实验说明、测试产物、部署记录、浏览器记录、
TensorBoard 事件、运行环境、运行库 wheel 与本机凭据均不在公开集合。
依赖历史研究驱动的一次性采用交易也不作为通用训练入口发布。
这些文件继续保留在原位置，准备公开源码不等于删除本地资产。
公开目录与 ZIP 仍保留 `artifacts/`、`checkpoints/`、`data/` 三处目录骨架，
每处只允许零字节 `.gitkeep`，其余内容仍受忽略规则与独立白名单阻断。

训练配方核对已选 VAR 68k 与 ACO 60512 完整权重的内嵌配置；保留已确认的
共同学习率、主批量、音频规格和目标权重。ACO 的正式 Flow 纹理监督使用
`flow_singing_endpoint_samples: 1`，直接接替原纹理计算位置，保持原 3000/6000
预热日程；迁移比例固定为 1，避免额外叠加或重复渐入。研究父的 60000/64
接续日程不作为从零训练默认值。
四轴独立声区正式合同见 [四轴独立声区正式合同](registration_independent_v2.md)；
新流程导出 `variance.v4` / `acoustic.v4` 供 TLX 2.4.1 使用，旧凸权重声库由
独立的 TLX 2.3.5 维护。
后续用户已指定的平均底模、10k永久加最近5次保留及新执行方式继续生效；
本机实验名、私人教师断点路径和权重本身不写入公开配置。

## 安装前提

当前唯一依赖清单仍是 `requirements.txt`，不在发布阶段悄悄更换 ABI 或依赖版本。
其中两份 Windows x64 / 标准 CPython 3.15 运行库 wheel 需由使用者自行准备：

```text
runtime/wheels/onnxruntime-1.32.0-cp315-cp315-win_amd64.whl
runtime/dependencies/h5py/h5py-3.16.0-cp315-cp315-win_amd64.whl
```

它们是运行库安装文件，但不随源码发布；运行库归档也可能内含示例模型。
当前公开索引没有这两个版本对应的 `cp315 / win_amd64` wheel，不能把普通
`pip install` 描述成已验证的完整安装方案。需要自行按相同版本与 ABI 构建，
或提供经过来源和完整性核验的匹配 wheel。安装入口会在缺文件时提前停止，
不会先创建环境或安装一半后再因缺 wheel 失败。

解释器、外部音高提取器、辅助分析器及声码器资产也需另行准备；其许可、音频规格
和元信息需各自匹配。没有这些资产时，可核对公开源码和配置，不能直接合成歌声。

## 本地核验与打包

在已具备项目环境的根目录执行：

```powershell
.\env\Scripts\python.exe -B -m unittest test.test_github_release -v
.\env\Scripts\python.exe -B -m test.test_registration_v2_suite
.\env\Scripts\python.exe -B -m scripts.prepare_github
```

`test.test_github_release` 核验公开白名单、敏感信息阻断与内部导入闭包；
`test.test_registration_v2_suite` 在无模型权重的情况下核验 27 项四轴独立声区
CPU 前后向、旧版本拒绝与 ONNX/ORT 导出检查。公开检查中的真实声码器梯度项、
TensorBoard 真音频项需要另外准备匹配的外部权重及配置，缺少时会明确标记为跳过；
纯源码检查通过不表示这两项已执行或通过。

发布工具使用 Git 自身的忽略规则枚举文件，再用独立路径白名单、UTF-8 / Python
语法、内部静态导入闭包和敏感内容规则复核，并为每个文件记录 SHA-256。检查包括
函数中的延迟导入以及通用检查夹具，不能把本机存在但未打包当作依赖完整。若已有根仓库，也检查
已经跟踪但本应排除的文件；忽略规则不会掩盖这些错误。

需要可上传的目录和 ZIP 时，明确选择项目内的新目标：

```powershell
.\env\Scripts\python.exe -B -m scripts.prepare_github `
  --out .maintenance/github_release/source `
  --archive .maintenance/github_release/Chaosinger-source.zip `
  --report .maintenance/github_release/report.json
```

只复制通过核验的文件；副本和 ZIP 内容均逐项核对摘要。已存在的目标拒绝覆盖，
回执、审计索引和 ZIP 不会放进公开源码快照。工具不执行网络上传、远端建库、
提交或推送，也不初始化项目根仓库或删除任何模型、数据、旧产物。

本地敏感模式扫描有明确覆盖边界；上传前仍应审阅最终目录与文件清单，
不能把若干模式匹配未命中当作所有潜在信息都已获得公开授权。
