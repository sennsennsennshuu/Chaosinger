"""固定FFT工作区档位，原窗口/归一化/完整波形目标不变的隔离执行候选。

只在FFT输入右侧临时补零，并在abs/log/归约前裁回原STFT帧数。原窗口
可见性按真实frame_mask生成，新增FFT窗永不计入监督或分母。
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


def bucketed_waveform_objective(predicted,target,frame_mask,hop,*,reduction='mean',bucket_frames=128):
    """保留原三档STFT的逐句等权，减少真实句长变化造成的FFT计划种类。"""
    if reduction not in ('mean','none'):
        raise ValueError('波形损失 reduction 必须为 mean 或 none')
    if type(bucket_frames) is not int or bucket_frames<1:
        raise ValueError('FFT工作区档位须为正整数')
    mask=frame_mask.repeat_interleave(hop,dim=1)
    if predicted.shape!=target.shape or target.shape!=mask.shape:
        raise ValueError('样本域目标的波形与掩码不等长')
    original=predicted.shape[1]
    quantum=hop*bucket_frames
    extra=((original+quantum-1)//quantum)*quantum-original
    with torch.autocast(device_type=predicted.device.type,enabled=False):
        predicted,target=predicted.float(),target.float()
        terms=[]
        for size in (256,512,1024):
            step,pad=size//4,size//2
            visible=F.pad(mask,(pad,pad)).unfold(1,size,step).all(dim=-1)
            count=visible.shape[-1]
            window=torch.hann_window(size,device=predicted.device)
            # 先截回真实窗，再执行原abs/log/归约，新增零窗不能改变归一化。
            p=torch.stft(F.pad(predicted,(pad,pad+extra)),size,step,window=window,
                         center=False,return_complex=True)[...,:count].abs()
            y=torch.stft(F.pad(target,(pad,pad+extra)),size,step,window=window,
                         center=False,return_complex=True)[...,:count].abs()
            weight=visible[:,None,:]
            axes=(1,2)
            log_error=((torch.log1p(p)-torch.log1p(y)).abs()*weight).sum(axes)
            spectral_error=((p-y).abs()*weight).sum(axes)/(y*weight).sum(axes).clamp_min(1.)
            terms.append(log_error/(weight.sum(axes)*p.shape[1]).clamp_min(1)+.25*spectral_error)
    result=sum(terms)/len(terms)
    return result if reduction=='none' else result.mean()
