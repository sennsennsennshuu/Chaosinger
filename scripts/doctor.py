"""环境诊断只读配置/权重规格，不扫描语料，不执行预处理或训练。"""
from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import torch
from basics.config import PROJECT_ROOT, load_config, project_path
from basics.controls import CONTROL_DIM, STATE_DIM, registry_hash
from utils.audio import AudioSpec


def main() -> None:
    parser = argparse.ArgumentParser(description='检查 v2 独立环境和声码器规格')
    parser.add_argument('--config', default='configs/base.yaml')
    parser.add_argument('--check-cuda', action='store_true', help='另做少量合成张量 GPU 运算，不读取数据')
    args = parser.parse_args()
    if Path(sys.prefix).resolve() != (PROJECT_ROOT / 'env').resolve():
        raise RuntimeError('请使用 .\\env\\Scripts\\python.exe 运行项目')
    config = load_config(args.config)
    spec = AudioSpec(**config.audio)
    vocoder = project_path(config.vocoder_checkpoint)
    if not vocoder.is_file():
        raise FileNotFoundError(config.vocoder_checkpoint)
    spec.validate_vocoder_config(json.loads(vocoder.with_name('config.json').read_text(encoding='utf-8')))
    result = {'python': sys.version, 'environment': 'env',
        'packages': {name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'scipy', 'soundfile', 'PyYAML', 'tqdm')},
        'cuda_available': torch.cuda.is_available(), 'torch_cuda': torch.version.cuda,
        'audio': spec.to_dict(), 'continuous_controls': CONTROL_DIM, 'state_encoding_channels': STATE_DIM,
        'registry_hash': registry_hash(), 'vocoder_config_match': True}
    if torch.cuda.is_available():
        result['gpu'] = torch.cuda.get_device_name(0)
        result['bf16_supported'] = torch.cuda.is_bf16_supported()
        result['compiled_cuda_architectures'] = torch.cuda.get_arch_list()
    if args.check_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError('GPU 运算检查需要可用的 CUDA')
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            a = torch.arange(64, device='cuda', dtype=torch.float32).reshape(8, 8) / 64
            value = a @ a.transpose(0, 1)
            if not bool(torch.isfinite(value).all()):
                raise FloatingPointError('GPU 合成张量运算产生非有限值')
        torch.cuda.synchronize()
        result['gpu_operation_check'] = 'passed'
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
