"""完整句Flow真实终点与短窗冻结声码器VJP的正式训练编排。

只对声码器裁窗；八步积分保留所选乐句的完整有效上下文，不以局部窗口取代
模型整句注意力。随机计划由seed和真实更新步数寻址，严格续训不改变抽样序列。
"""
from __future__ import annotations
import math
import torch
from modules.neural.acoustic_waveform import render_acoustic_waveform
from training.physical_objective import ramp
from training.context import loss_frame_mask
from training.waveform_losses import waveform_objectives,weighted_mean
from basics.contract import STATE_INDEX,decode_state


def _runs(mask):
    # 每步仅复制一次小型bool时轴，避免为每个候选窗口同步GPU。
    values=mask.detach().cpu().tolist();start=None
    for i,value in enumerate([*values,False]):
        if value and start is None:start=i
        elif not value and start is not None:
            yield start,i;start=None


def window_context(frame_mask_row, start, end):
    """声码器 halo 限制在目标句有效 run 内，禁止把前文/SP 当作波形裁窗。"""
    for first, last in _runs(frame_mask_row):
        if first <= start < end <= last:
            return max(first, start - 32), min(last, end + 32)
    raise ValueError('声码器裁窗跨越无效帧或只读边界')


def choose_window(frame_mask,config,step,*,rank=0,sample_sequence=0):
    dt=config.audio['hop_size']/config.audio['sample_rate']
    minimum=math.ceil(config.training.waveform_min_seconds/dt)
    maximum=math.floor(config.training.waveform_max_seconds/dt)
    candidates=[(i,a,b) for i,row in enumerate(frame_mask) for a,b in _runs(row) if b-a>=minimum]
    if not candidates:raise ValueError('当前批次没有0.5s连续有效波形窗；不能静默跳过coupled监督')
    generator=torch.Generator().manual_seed(config.training.seed+104729*step+rank+32452843*sample_sequence)
    i,a,b=candidates[int(torch.randint(len(candidates),(1,),generator=generator))]
    length=int(torch.randint(minimum,min(maximum,b-a)+1,(1,),generator=generator))
    start=int(torch.randint(a,b-length+1,(1,),generator=generator))
    return i,start,start+length


def coupled_waveform_objectives(model,output,batch,config,vocoder,step,*,rank=0,sample_sequence=0):
    if config.loss.waveform_gradient_mode!='coupled':
        raise ValueError('v3仅允许coupled，禁止波形梯度封锁模式')
    ratio=ramp(step,config.loss.waveform_start_step,config.loss.waveform_warmup_steps)
    enabled=config.loss.waveform>0 and ratio>0
    endpoint_ratio=ramp(step,config.loss.flow_endpoint_start_step,config.loss.flow_endpoint_warmup_steps)
    if not enabled and not endpoint_ratio:return {'total':output['mel'].sum()*0}
    supervised = loss_frame_mask(batch) & batch.get('audio_frame_mask', batch['frame_mask'])
    i,start,end=choose_window(supervised,config,step,rank=rank,sample_sequence=sample_sequence)
    frames=int(torch.nonzero(batch['frame_mask'][i],as_tuple=False)[-1,0])+1
    # 只选择一条真实完整乐句，避免全批八步反传。所有选中张量保留主干图。
    def row(value):return value[i:i+1,:frames]
    coarse=row(output['coarse_normalized_mel'])
    hidden=row(output['flow_hidden']);code=row(output['code']);mask=row(batch['frame_mask'])
    generator=torch.Generator(device=coarse.device).manual_seed(config.training.seed+1009*step+rank+32452843*sample_sequence)
    noise=torch.randn(coarse.shape,device=coarse.device,dtype=coarse.dtype,generator=generator)
    endpoint=model.flow.endpoint(coarse,hidden,code,mask,noise,steps=config.model.flow_steps)
    endpoint_mel=endpoint.float()*config.model.mel_std+config.model.mel_mean
    terms={}
    if config.loss.flow_endpoint>0:
        target=row(batch['mel'])
        endpoint_mask = row(supervised)
        target = torch.where(endpoint_mask[..., None], target, endpoint_mel.detach())
        error=(endpoint_mel-target).abs()
        terms['flow_endpoint']=weighted_mean(error,endpoint_mask)*config.loss.flow_endpoint*endpoint_ratio
    if enabled:
        # 声码器额外读取左右32帧上下文；只监督中心有效0.5–1.0s，不学习零填边缘。
        a,b=window_context(supervised[i],start,end)
        mel=endpoint_mel[:,a:b]
        full_f0=output['f0'][i:i+1].float()
        f0=full_f0[:,a:b];voiced=row(output['voiced'])[:,a:b]
        visible=row(supervised)[:,a:b];voiced=voiced & visible;parameters=row(output['source_filter'])[:,a:b].float()
        source_noise=torch.randn((1,1,(b-a)*vocoder.generator.upp),device=mel.device,generator=generator)
        # 声码器始终FP32。autocast关闭不等于no_grad，Mel/Flow/微观头VJP全部保留。
        with torch.autocast(device_type=mel.device.type,enabled=False):
            audio=render_acoustic_waveform(vocoder,model.wave_source,parameters,mel.float(),f0.float(),voiced,visible,source_noise,
                phase=vocoder.generator.source_phase(full_f0)[:,:,a*vocoder.generator.upp:b*vocoder.generator.upp])
            hop=config.audio['hop_size'];left=(start-a)*hop;right=(end-a)*hop
            audio=audio[:,left:right]
            target=batch['waveform'][i:i+1,start*hop:end*hop].float()
            target_f0=batch['f0'][i:i+1,start:end]
            target_voiced=batch['voiced'][i:i+1,start:end]
            losses=waveform_objectives(audio,target,target_f0,target_voiced,supervised[i:i+1,start:end],
                sample_rate=config.audio['sample_rate'],hop=hop)
            scales={'wave_stft':config.loss.waveform_stft,'wave_valley':config.loss.inter_harmonic_valley,
                'wave_macro':config.loss.waveform_macro,'wave_macro_delta':config.loss.waveform_macro_difference,
                'wave_hf_mod':config.loss.glottal_modulation}
            terms.update({key:value*scales[key]*config.loss.waveform*ratio for key,value in losses.items()})
            # 第一微观参数预测接触商代理，同时影响有界脉冲；不监督未知CQ帧。
            index=STATE_INDEX['egg_contact_quotient']
            physical=decode_state(batch['state_target'][i:i+1,a:b])
            cq=physical['egg_contact_quotient']
            cq_weight=batch['state_weight'][i:i+1,a:b,index]*visible
            terms['micro_contact']=weighted_mean((parameters[...,0].sigmoid()-cq).abs(),cq_weight)*config.loss.glottal*ratio
    return {'total':sum(terms.values(),output['mel'].sum()*0),**terms}
