"""真实独立ORT环境的跨平台位置；测试不能硬编码Windows目录后冒称云端可跑。"""
import os
from pathlib import Path


def ort_interpreter():
    path = Path('env-ort')/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not path.is_file():
        raise FileNotFoundError('缺少真实独立ORT环境，请使用CPython3.12运行scripts.setup_env --ort-gpu-only')
    return path.as_posix()
