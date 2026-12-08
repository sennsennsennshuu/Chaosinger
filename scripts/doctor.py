"""v3环境与原件规格只读检查，不扫描全语料、不运行训练。"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
import onnxruntime as ort
from basics.config import PROJECT_ROOT,load_config,project_path
from basics.contract import contract
from utils.audio import AudioSpec
from preprocessing.vr_separator import DEFAULT_CHECKPOINT, inspect_vr_checkpoint

def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/base.yaml')
    parser.add_argument('--check-cuda',action='store_true')
    args=parser.parse_args(argv);config=load_config(args.config)
    spec=AudioSpec(**config.audio);checkpoint=project_path(config.vocoder_checkpoint)
    spec.validate_vocoder_config(json.loads(checkpoint.with_name('config.json').read_text(encoding='utf-8')))
    # 只读取 VR 文件、配置和哈希；不实例化 CascadedNet，不调用 torch.load。
    vr = inspect_vr_checkpoint(getattr(config.analysis, 'vr_checkpoint', DEFAULT_CHECKPOINT))
    vr['requested_device'] = getattr(config.analysis, 'vr_device', 'cpu')
    if vr['requested_device'] not in ('cpu', 'cuda', 'auto'):
        raise ValueError('analysis.vr_device 必须为 cpu、cuda 或 auto')
    result={'schema_version':3,'python':sys.version,'torch':str(torch.__version__),'cuda':torch.cuda.is_available(),
        'ort':ort.__version__,'ort_providers':ort.get_available_providers(),'contract':contract(),'vocoder_spec_valid':True,'vr':vr}
    if args.check_cuda:
        if not torch.cuda.is_available():raise RuntimeError('未检测到本机CUDA设备')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            value=torch.ones(64,64,device='cuda')@torch.ones(64,64,device='cuda')
        if not torch.isfinite(value).all():raise RuntimeError('CUDA运算非有限')
        result['device']=torch.cuda.get_device_name(0)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=='__main__':main()

