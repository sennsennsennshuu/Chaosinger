"""保留上游GGUF工具兼容模块，转发到同一独立包，不注册或重载顶层gguf。

原兼容入口通过sys.path/importlib.reload重新导入通用包，会污染宿主；
v3在原包内转发属性，实际解析仍使用固定上游GGUFReader/GGUFWriter实现。
"""
from preprocessing.vocal2midi_primary.inference.qwen3asr_dml import gguf as _package


def __getattr__(name):
    return getattr(_package, name)


def __dir__():
    return dir(_package)
