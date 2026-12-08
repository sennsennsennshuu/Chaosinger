"""在项目真实目录创建独立环境；Linux/Windows共用依赖声明与清华/阿里镜像。

此入口不导入Torch、不创建模型、不启动训练。CUDA轮子仍来自官方固定源；
平台原生库缺失时明确失败，不能拿v2环境当v3的新独立安装。
"""
from __future__ import annotations
import argparse,os,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MIRRORS=('https://pypi.tuna.tsinghua.edu.cn/simple','https://mirrors.aliyun.com/pypi/simple/')


def run(command):
    subprocess.run(command,cwd=ROOT,check=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python',default=sys.executable)
    # 环境可以在无卡模式预先安装；只有显式资源验收才要求CUDA实际运算。
    parser.add_argument('--check-cuda',action='store_true',help='安装完成后额外执行真实CUDA资源门禁；无卡准备时不传')
    parser.add_argument('--ort-gpu-only',action='store_true',help='用CPython3.12创建真实env-ort，不改主env')
    args=parser.parse_args(argv)
    if Path.cwd().resolve()!=ROOT:raise ValueError('请从v3项目根运行')
    name='env-ort' if args.ort_gpu_only else 'env'
    executable=Path(name)/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
    if not (ROOT/name/'pyvenv.cfg').is_file():
        run([args.python,'-m','venv',name])
    python=executable.as_posix()
    version=subprocess.check_output([python,'-c','import sys;print(f"{sys.version_info.major}.{sys.version_info.minor}")'],text=True).strip()
    if args.ort_gpu_only and version!='3.12':raise ValueError('独立ORT CUDA验证环境固定CPython3.12')
    if not args.ort_gpu_only and os.name!='nt' and version!='3.12':
        raise ValueError('云端v3主环境使用CPython3.12，避免缺少CUDA ORT ABI')
    artifacts=ROOT/'artifacts/cache/pip';artifacts.mkdir(parents=True,exist_ok=True)
    extra=(['onnxruntime-gpu[cuda,cudnn]==1.32.0','onnx==1.23.2','numpy==2.5.5','scipy==1.18.1','soundfile==0.14.0','PyYAML==6.0.4']
        if args.ort_gpu_only else ['-r','requirements.txt'])
    errors=[]
    for mirror in MIRRORS:
        command=[python,'-m','pip','install','--only-binary',':all:','--cache-dir','artifacts/cache/pip','--index-url',mirror]
        if not args.ort_gpu_only:command+=['--extra-index-url','https://download.pytorch.org/whl/cu132']
        try:run(command+extra);break
        except subprocess.CalledProcessError as error:errors.append(str(error))
    else:raise RuntimeError('清华与阿里依赖安装均失败：'+'; '.join(errors))
    run([python,'-m','pip','check'])
    if args.ort_gpu_only:
        run([python,'-c','import onnxruntime as o;o.preload_dlls();assert "CUDAExecutionProvider" in o.get_available_providers();print(o.get_available_providers())'])
    else:
        # 默认只校验环境与模型规格。检测到CUDA provider不等于有卡资源已通过，
        # 因而正式训练前仍须另行执行doctor --check-cuda与实际云端吞吐门禁。
        run([python,'-B','-m','scripts.doctor']+(['--check-cuda'] if args.check_cuda else []))


if __name__=='__main__':main()
