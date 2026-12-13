# Vocal2Midi 2.0 独立自动标注运行说明

所有命令在 v3 项目根执行，使用真实环境，不启动训练。入口会固定核对项目根；
从其他 cwd 调用时明确报错，不向其他目录的 artifacts 写入。

源码固定 Xiantaidu/Vocal2Midi main commit
`a83789da0f79e1a5998cca87d13e0a35de69fb0a`，许可见同目录 LICENSE。
内部统一独立命名空间，不改变 sys.path，不注册顶层 inference 或 gguf 别名。
Qwen 原生 ABI 固定 llama.cpp `b9453`，不使用另一个版本的 llama-cpp-python DLL。

## 必需和可选依赖

实际 Qwen GGUF → TiFA → GAME → CSV/JSONL 主链需要：
`numpy scipy soundfile onnxruntime librosa numba llvmlite PyYAML mido`。
`mido` 是保留的 primary note_io 数据结构模块的直接 import 依赖，虽然本入口不导出 MIDI。
实际安装版本、Python、provider 写入每次内部收据，统一 requirements 由主代理维护。

`tokenizers` 仅用于未选用的纯 ONNX Qwen decoder；`textgrid` 仅用于可选 TextGrid 导出；
`opencc-python-reimplemented` 仅用于可选繁简转换；`pypinyin` 不是当前中文转换主路径
（实际使用随源码保存的 cpp_pinyin 字典）。这些包已经安装，但不把它们的存在当作真实模型执行证据。
`fugashi/unidic/pyopenjtalk` 是未选用的日语替代转换路径；
`sentencepiece/transformers/mistral_common` 是 GGUF 工具中其他 tokenizer 的可选分支；
`pydub` 是上游音频路径的可选分支。当前主链无需安装它们，也不使用其失败回退。
日文主路径必须显式使用已提供的 kashi-g2p ONNX，不能默默换成另一 G2P 模型。

Windows 真实环境使用v3根目录的唯一依赖清单，不安装上游整套环境或另一个ORT版本：

```powershell
./env/Scripts/python.exe -B -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple --extra-index-url https://download.pytorch.org/whl/cu132 -r requirements.txt
./env/Scripts/python.exe -B -m preprocessing.vocal2midi_setup --runtime-dir artifacts/vocal2midi_runtime/b9453
```

bootstrap 下载官方同版本 CPU 运行库并核对 release SHA，生成 runtime_manifest.json。
不下载、不转换、不替换任何 Qwen/TiFA/GAME 权重。推理入口自身不会联网安装。

Linux 本地或云端真实环境（只有显式执行 bootstrap 才联网）：

```bash
./env/bin/python -B -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple --extra-index-url https://download.pytorch.org/whl/cu132 -r requirements.txt
./env/bin/python -B -m preprocessing.vocal2midi_setup --runtime-dir artifacts/vocal2midi_runtime/b9453
```

Linux 需要宿主已安装 git、CMake、C/C++ 编译器。bootstrap 只检出 b9453，
核对 tag commit，以 CPU/shared 模式构建 libllama.so、libggml*.so，所有源码和构建
均留在 artifacts，生成包含 tag/commit/平台/所有实际库 SHA 的 manifest。
Windows DLL不复制到Linux；独立项目里同一相对路径按平台生成DLL或SO。
根requirements在Linux选择onnxruntime-gpu，在Windows315选择已验真的本机ABI轮子。
禁止在GPU环境里额外安装CPU版onnxruntime来覆盖同名Python模块。本次Windows
实测不等于Linux实测；清华不可用时按统一setup脚本切换阿里镜像。

## 公开 API 和逐图目录

```python
from preprocessing.auto_label import auto_label_dataset, model_preflight

options = {
    'checkpoint_root': 'checkpoints/vocal2midi2',
    'llama_runtime_dir': 'artifacts/vocal2midi_runtime/b9453',  # 独立项目内按平台准备运行库
    'asr_engine': 'qwen3',
    'device': 'cpu',
}
# 不加载模型、不下载；核对全部真实文件、词表和原生库身份并计算SHA。
preflight = model_preflight(options, language='zh')
result = auto_label_dataset(dataset, options, 'artifacts/auto_labels/my_dataset', stage='pretrain')
```

`llama_runtime_dir` 必须显式给出，没有隐藏的一次性目录默认值。
逐图默认目录如下，可用同名键显式指定 checkpoint_root 下其他目录：

- qwen_model_dir: Qwen3-ASR-1.7B-dml，强制 fp16 frontend/backend 与 f16 GGUF。
- tifa_model_dir: tifa-1.0-onnx，spectrogram/prepare/score/select/model 五图与完整词典。
- game_model_dir: GAME-1.0.3-medium-onnx，encoder/segmenter/estimator/dur2bd/bd2dur 五图。
- kashi_model_dir: kashi-g2p-onnx，日文必须存在模型与 resources/lexicon.txz。
- pinyin_model_dir: pinyinASR；romaji_model_dir: romajiASR，仅显式选择相应 ASR 时执行。

Qwen 不可用时失败，不自动切换 CTC。CTC 导出若仅输出整数 token，不补造概率；
配置要求 ASR 置信门槛时会拒绝不可测置信度。GAME scores 是 MIDI 半音，绝非置信度。
Qwen token 几何平均概率和 TiFA 相似度均明确标为未校准指标/代理，保留来源。
可显式设置 vocabulary 或 vocabulary_path 以增加训练目标词表的 language:phone OOV 检查；
未设置时仍严格通过 TiFA 模型词表验证，收据声明词表检查范围。

`dataset` 是显式映射，包含 dataset_name/name、label_mode=auto_vocal2midi2、speaker、language。
来源可用 raw_data_dir+audio_dir，或明确的 audio_files 相对路径列表。原文件一律只读。
pretrain/finetune 检查来源 stages；finetune 仅接受 full_label 且禁止 quality_tier=low，auto_vocal2midi2 禁止进入 finetune。
支持阶段 slicer/asr/tifa/game/word_note_alignment/all，或训练阶段配 stop_after 做诊断。
正式全链必须 all；部分阶段不会发布假训练行。

返回 passed、accepted_count、rejected_count、csv_path、jsonl_path、report_path、prepared_dataset。
CSV 使用现有 name/ph_seq/ph_dur/ph_num/note_seq/note_dur/note_slur 合同；
JSONL 保留源采样偏移、phone_events、word/mora、元音起拍、音符/音节/slur映射和内部来源绑定。
prepared_dataset 可供主代理接入原CSV解析器；原始分组/身份规则由调用方继续保持。

完整录音经 primary slicer 提案及200ms低能量切点门控保留全部采样。
没有合法气口的超12秒持续元音明确过滤 oversized_unsegmentable，不按最小幅值硬切。
所有输出在 artifacts，阶段提交绑定源码/模型/原生库/tokenizer/字典/配置/原音SHA，
损坏或变化的阶段不复用。中断遗留锁不擅自删除，需核实进程后由操作者处理。
连续 F0/voiced 由外部 RMVPE 生成，本子系统不将 GAME 当 F0。

## 验证入口

```powershell
./env/Scripts/python.exe -B -m unittest test.test_v3_auto_label
./env/Scripts/python.exe -B -m test.test_v3_auto_label --real
```

第二条实际运行一条显式原录音完整链路，发布 artifacts/v3_gates/auto_label.json。
不使用 mock/stub。默认单元测试不加载大模型，真实失败会如实写 passed=false。
