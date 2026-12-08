"""从项目根执行的 v3 双轨注册准备命令；必须明确选择阶段。"""
from pathlib import Path
import sys

# 直接执行 scripts/xxx.py 时 Python 默认只把 scripts 放进导入路径。
# 这里只增加当前项目根，不改变工作目录、不导入 v2 或外部工程。
root = str(Path(__file__).resolve().parents[1])
if root not in sys.path:
    sys.path.insert(0, root)
from preprocessing.pipeline import main

if __name__ == '__main__':
    main()
