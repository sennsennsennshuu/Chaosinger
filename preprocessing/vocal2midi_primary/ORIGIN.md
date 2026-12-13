# Vocal2Midi 2.0 必要推理源码

来自 Xiantaidu/Vocal2Midi main，固定 commit `a83789da0f79e1a5998cca87d13e0a35de69fb0a`。上游 Apache-2.0 许可保留在 LICENSE。

仅保存 Qwen3 split encoder/GGUF、TiFA/G2P/Viterbi、GAME、slicer 与所需数据结构；不包含 GUI、旧 HFA 模型或训练代码。

本地修改：llama.py 允许显式项目内 b9453 DLL 目录；aligner.py 去除旧 HFA 修边依赖。严格 v3 主流程在相邻 vocal2midi_runtime.py 实现，无 pitch-only 或模型替换回退。后续本地修改请以源码 SHA 收据为准。

独立命名空间修改：全部顶层 inference/gguf 导入改为 preprocessing.vocal2midi_primary.inference 下的限定路径；移除 sys.path 插入及 gguf 全局别名，防止污染 Singer。
