"""v3录音域监督：多尺度谱、谐波谷底、周期气声与双极性亚帧包络。

逐窗与GT比较；禁止把固定峰谷比、接触商或调制率强加给所有唱法。padding和
清辅音不参与有声谐波目标，避免以降噪指标吞掉真实气口。所有计算保留VJP。
"""
from __future__ import annotations
import torch
from torch.nn import functional as F


def macro_envelopes(waveform, subhop=128):
    blocks = waveform.unfold(-1,subhop,subhop)
    return torch.stack((blocks.clamp_min(0).amax(-1),(-blocks).clamp_min(0).amax(-1),
                        (blocks.square().mean(-1)+1e-10).sqrt()),-1)


def weighted_mean(values,mask):
    weight = mask.to(values.dtype)
    while weight.ndim<values.ndim:
        weight = weight.unsqueeze(-1)
    return (torch.where(weight>0,values,torch.zeros_like(values))*weight).sum()/weight.expand_as(values).sum().clamp_min(1)


def _spectrum(waveform,size,step):
    window = torch.hann_window(size,device=waveform.device)
    return torch.stft(F.pad(waveform,(size//2,size//2)),size,step,
        window=window,center=False,return_complex=True).abs().clamp_min(1e-7).transpose(1,2)


def _visible(sample_mask,size,step):
    return F.pad(sample_mask,(size//2,size//2)).unfold(-1,size,step).all(-1)


def multiresolution_stft(predicted,target,sample_mask,sizes=(256,512,1024,2048,4096)):
    terms=[]
    for size in sizes:
        step=size//4
        p,y=_spectrum(predicted,size,step),_spectrum(target,size,step)
        visible=_visible(sample_mask,size,step)
        terms.append(weighted_mean((p.log()-y.log()).abs(),visible)
            +weighted_mean((p-y).abs(),visible)/weighted_mean(y,visible).clamp_min(1e-5))
    return sum(terms)/len(terms)


def interharmonic_valley_loss(predicted,target,f0,voiced,frame_mask,*,sample_rate=44100,hop=512):
    """惩罚高于同窗GT的(k+0.5)F0谷底，不给所有元音伪造28dB真值。"""
    sample_mask=frame_mask.repeat_interleave(hop,1)
    terms=[]
    for size in (2048,4096):
        p,y=_spectrum(predicted,size,hop),_spectrum(target,size,hop)
        count=p.shape[1]
        index=torch.arange(count,device=f0.device).clamp_max(f0.shape[1]-1)
        fundamental=f0.index_select(1,index).clamp_min(40)
        active=voiced.index_select(1,index)&_visible(sample_mask,size,hop)
        active=active&(torch.arange(count,device=f0.device)[None,:]<f0.shape[1])
        harmonic=torch.arange(0,251,device=f0.device).float()[None,None,:]+.5
        frequency=fundamental[...,None]*harmonic
        bins=(frequency*size/sample_rate).round().long().clamp(0,p.shape[-1]-1)
        selected=(frequency>=2000)&(frequency<=10000)&active[...,None]
        excess=(p.gather(-1,bins).log()-y.gather(-1,bins).log()).clamp_min(0)
        terms.append(weighted_mean(excess,selected))
    return sum(terms)/len(terms)


def hf_glottal_modulation(waveform,f0,voiced,frame_mask,*,sample_rate=44100,hop=512):
    """高频包络一个声门周期的相关代理，使用亚样点lag减少F0取整偏差。

    只返回有充分有声支持的结果，不能冒认空间立体感或生理因果的真值。
    """
    n=waveform.shape[-1]
    spectrum=torch.fft.rfft(waveform.float())
    freq=torch.fft.rfftfreq(n,1/sample_rate).to(waveform.device)
    analytic=spectrum*((freq>=5000)&(freq<=11000))*2
    full=torch.zeros((*spectrum.shape[:-1],n),device=spectrum.device,dtype=spectrum.dtype)
    full[...,:analytic.shape[-1]]=analytic
    envelope=torch.fft.ifft(full).abs()
    envelope=F.avg_pool1d(envelope[:,None,:],33,1,16)[:,0,:]
    fundamental=f0.repeat_interleave(hop,1).clamp_min(40)
    active=(voiced&frame_mask).repeat_interleave(hop,1)
    positions=torch.arange(n,device=waveform.device)[None,:]+sample_rate/fundamental
    left=positions.floor().long().clamp(0,n-1)
    right=(left+1).clamp_max(n-1)
    valid=active&active.gather(1,left)&active.gather(1,right)&(positions<n-1)
    shifted=torch.lerp(envelope.gather(1,left),envelope.gather(1,right),positions-positions.floor())
    weight=valid.float()
    count=weight.sum(-1,keepdim=True).clamp_min(1)
    a=envelope-(envelope*weight).sum(-1,keepdim=True)/count
    b=shifted-(shifted*weight).sum(-1,keepdim=True)/count
    corr=(a*b*weight).sum(-1)/((a.square()*weight).sum(-1)*(b.square()*weight).sum(-1)+1e-16).sqrt()
    return corr,valid.sum(-1)>sample_rate//20


def waveform_objectives(predicted,target,f0,voiced,frame_mask,*,sample_rate=44100,hop=512):
    if predicted.shape!=target.shape or predicted.shape[-1]!=frame_mask.shape[1]*hop:
        raise ValueError('波形、目标及有效帧时轴必须完全等长')
    sample_mask=frame_mask.repeat_interleave(hop,1)
    p,y=macro_envelopes(predicted,hop//4),macro_envelopes(target,hop//4)
    visible=frame_mask.repeat_interleave(4,1)
    macro=weighted_mean((p-y).abs(),visible)
    derivative=weighted_mean(((p[:,1:]-p[:,:-1])-(y[:,1:]-y[:,:-1])).abs(),visible[:,1:]&visible[:,:-1])
    pm,pv=hf_glottal_modulation(predicted,f0,voiced,frame_mask,sample_rate=sample_rate,hop=hop)
    ym,yv=hf_glottal_modulation(target,f0,voiced,frame_mask,sample_rate=sample_rate,hop=hop)
    return {'wave_stft':multiresolution_stft(predicted,target,sample_mask),
        'wave_valley':interharmonic_valley_loss(predicted,target,f0,voiced,frame_mask,sample_rate=sample_rate,hop=hop),
        'wave_macro':macro,'wave_macro_delta':derivative,'wave_hf_mod':weighted_mean((pm-ym).abs(),pv&yv)}
