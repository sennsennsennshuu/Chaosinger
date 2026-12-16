"""纯v3分体原生推理：严格checkpoint→完整乐谱→VAR→ACO→统一FrozenVocoder。"""
from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4
import numpy as np
import torch

from basics.config import config_from_dict, inference_config_fingerprint
from basics.contract import CONTRACT_BUFFER, require_contract
from basics.phonemes import vocabulary_size
from deployment.contracts import relative_path, sha256_file
from deployment.speakers import validate_deployment_tables, PHONEME_METADATA_NAMES
from inference.native_score import load_score, plan_score


def read_inference_checkpoint(path, *, allow_untrained=False):
    """使用weights_only且先验证schema/revision；不迁移或重新标记旧状态。"""
    from utils.checkpoint import read_checkpoint, resolve_checkpoint_reference
    resolved = relative_path(path)
    # 索引可能在读取权重期间切到下一步。固定本次验过的 PT，避免旧参数绑定新摘要。
    if resolved.suffix == '.json':
        index = json.loads(resolved.read_bytes())
        resolved, digest = resolve_checkpoint_reference(path)
        if index.get('sha256') != digest:
            raise ValueError('读取期间检查点索引已变化，请重试')
    else:
        index, digest = None, sha256_file(resolved)
    payload = read_checkpoint(resolved.relative_to(Path(__file__).resolve().parents[1]).as_posix())
    if index is not None and payload.get('step') != index.get('step'):
        raise ValueError('检查点索引步数与实际 PT 不同')
    if type(payload.get('step')) is not int or payload['step'] < (0 if allow_untrained else 1):
        raise ValueError('推理需要已完成训练步的v3检查点；随机结构仅用于显式验收')
    raw = payload.get('config')
    config = config_from_dict(raw)
    # runner唯一根格式：即使metadata内存在同名字段，也不能替代这些必需字段。
    # 归一化尺度包含在完整有效配置指纹中，32维顺序由完整状态合同单独核验。
    if payload.get('config_hash') != inference_config_fingerprint(config, raw):
        raise ValueError('检查点根config_hash缺失或与完整v3配置摘要不匹配')
    require_contract(payload.get('state_contract'))
    if payload.get('task') != config.task:
        raise ValueError('检查点根task与v3配置任务不相符')
    tables = payload.get('tables')
    # 表元数据参与 checkpoint 本身的 SHA，恢复时逐项验证而不丢弃全局音素声明。
    if not isinstance(tables,dict) or not set(PHONEME_METADATA_NAMES) <= tables.keys():
        raise ValueError('检查点tables缺少完整音素词表元数据，必须使用新v3检查点')
    result = validate_deployment_tables(tables)
    if any(result[name] != tables[name] for name in PHONEME_METADATA_NAMES):
        raise ValueError('检查点tables音素元数据不是规范形式')
    state = payload.get('ema') if payload.get('ema') is not None else payload.get('model')
    if (not isinstance(state,dict) or not state or any(not isinstance(t,torch.Tensor) for t in state.values())):
        raise ValueError('需要完整v3模型state_dict')
    marker = state.get(CONTRACT_BUFFER)
    if marker is None or marker.dtype != torch.int64 or marker.ndim != 0 or marker.item() != 3:
        raise ValueError('检查点缺少int64标量revision3，禁止旧权重混载')
    for name,value in state.items():
        if value.layout != torch.strided or not torch.isfinite(value).all():
            raise ValueError(f'权重数值/布局无效：{name}')
    return {**payload,**result,'resolved_config':config,'weights':state,
            'resolved_path':path,'checkpoint_sha256':digest}


def load_model_checkpoint(path, *, allow_untrained=False):
    """strict=True校验全部键、类型和形状，不静默填头或跳过身份参数。"""
    from modules.neural.split import VarianceSinger,AcousticSinger
    payload = read_inference_checkpoint(path,allow_untrained=allow_untrained)
    config = payload['resolved_config']
    cls = VarianceSinger if config.task=='variance' else AcousticSinger
    # meta+assign避免2.4GB检查点之外再保留一份随机初始化大权重。
    with torch.device('meta'):
        # 检查点按真实共享 Token 行恢复，多个别名不能额外分配 embedding。
        model = cls(config,vocabulary_size(payload['vocabulary']),len(payload['speakers']),len(payload['languages']))
    reference = model.state_dict()
    weights = payload['weights']
    if set(reference) != set(weights):
        raise ValueError('v3权重键不完整或出现未定义分支')
    for name,value in weights.items():
        if value.shape != reference[name].shape or value.dtype != reference[name].dtype:
            raise ValueError(f'v3权重形状/精度不符：{name}')
    model.load_state_dict(weights,strict=True,assign=True)
    # persistent=False缓存在meta构造中同样是meta；仅重建这些不承载训练权重的时钟。
    for module in model.modules():
        for name,buffer in list(module.named_buffers(recurse=False)):
            if buffer.device.type != 'meta':
                continue
            if name == 'frequency':
                import math
                replacement = torch.exp(torch.linspace(0,math.log(1000),buffer.numel()))
            elif name == 'inv_frequency':
                # RoPE频率为非持久确定性缓存，不在checkpoint中；meta构造后按原公式
                # 重建，不能把meta张量留给后续注意力或把它当成缺失训练权重。
                from modules.neural.blocks import RotaryAttention
                if not isinstance(module, RotaryAttention) or buffer.numel() != module.head_dim // 2:
                    raise RuntimeError('RoPE非持久缓存所属模块/长度不符')
                replacement = 10000 ** (-torch.arange(0, module.head_dim, 2, dtype=torch.float32) / module.head_dim)
            elif name == 'harmonics':
                replacement = torch.arange(1,buffer.numel()+1,dtype=buffer.dtype)
            else:
                raise RuntimeError(f'未定义的非持久meta缓存：{name}')
            setattr(module,name,replacement)
    model.eval()
    return model,payload


def write_synthesis(score_path, output_path, synthesize, *, seed=0, overwrite=False):
    """WAV最后提交；同目录临时文件全部位于artifacts，成功后回读PCM24几何。"""
    import soundfile as sf
    output = relative_path(output_path,output=True)
    if output.suffix.lower() != '.wav':
        raise ValueError('输出必须为artifacts内的.wav')
    targets = (output.with_suffix('.state.npz'),output.with_suffix('.report.json'),output)
    if not overwrite and any(path.exists() for path in targets):
        raise FileExistsError('音频或配套状态已存在，请换名或显式overwrite')
    audio,report,state = synthesize(load_score(score_path),seed=seed)
    if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise RuntimeError('输出音频不是完整有限单声道')
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary = [target.with_name('.'+target.name+'.'+uuid4().hex+'.tmp') for target in targets]
    try:
        with temporary[0].open('xb') as stream:
            np.savez_compressed(stream,**state)
        temporary[1].write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        sf.write(temporary[2],audio,report['sample_rate'],format='WAV',subtype='PCM_24')
        info=sf.info(temporary[2])
        if (info.frames,info.channels,info.samplerate,info.subtype)!=(len(audio),1,report['sample_rate'],'PCM_24'):
            raise RuntimeError('WAV回读规格不一致')
        for source,target in zip(temporary,targets,strict=True):
            if overwrite:
                os.replace(source,target)
            else:
                # 同目录rename在Windows上不覆盖并发创建的目标。
                if os.name=='nt':
                    os.rename(source,target)
                else:
                    os.link(source,target)
                    source.unlink()
        return {**report,'output':output_path}
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)


class Singer:
    """原生推理始终串联独立VAR/ACO；任何旧统一模型入口都已删除。"""
    def __init__(self, variance, acoustic, device='cpu'):
        if device not in ('cpu','cuda','auto'):
            raise ValueError('device需要cpu/cuda/auto')
        if device=='auto':
            device='cuda' if torch.cuda.is_available() else 'cpu'
        if device=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('显式CUDA不可用，拒绝CPU回落')
        self.device=torch.device(device)
        self.variance,self.v_payload=load_model_checkpoint(variance)
        self.acoustic,self.a_payload=load_model_checkpoint(acoustic)
        if (self.variance.config.task,self.acoustic.config.task)!=('variance','acoustic'):
            raise ValueError('VAR/ACO检查点任务不匹配')
        for name in ('vocabulary','speakers','languages','vocab_size','global_phonemes','merged_phoneme_groups','dictionary_sha256'):
            if self.v_payload[name]!=self.a_payload[name]:
                raise ValueError(f'VAR/ACO{name}不匹配')
        if self.variance.config.audio!=self.acoustic.config.audio:
            raise ValueError('VAR/ACO音频规格不一致')
        self.config=self.variance.config
        # 两个独立768d模型合计约4.8GB权重；显式设备选择由调用者负责协调。
        self.variance.to(self.device)
        self.acoustic.to(self.device)
        from inference.performance_renderer import load_performance
        self.performance = load_performance(self)
        from modules.neural.acoustic_waveform import FrozenVocoder
        from utils.audio import AudioSpec
        self.vocoder=FrozenVocoder(relative_path(self.acoustic.config.vocoder_checkpoint),
                                  audio_spec=AudioSpec(**self.config.audio)).to(self.device)

    def _prepend_previous(self, plan, previous, *, context_seconds):
        """将已规划前句末尾接到模型输入，独立保留两句物理编辑和局部相位。

        单句 language_id 是现有公开条件，故前句需使用相同语言/身份/强度。
        这里只扩展原生可选入口，不改变三图 ONNX 张量签名或声库目录协议。
        """
        from dataclasses import replace
        from training.context import prepend_context
        if (type(context_seconds) not in (int, float) or not np.isfinite(context_seconds)
                or not 2. <= context_seconds <= 4.):
            raise ValueError('原生前句 context_seconds 必须为 2~4 秒')
        for name in ('speaker_id', 'language_id', 'speaker_strength'):
            if not torch.equal(plan.batch[name], previous.batch[name]):
                raise ValueError('原生前句必须与目标句使用相同歌手、语言及身份强度')
        def item(source):
            result = {name: value[0] for name, value in source.batch.items()}
            result['_override_state'] = source.overrides['state'][0]
            result['_override_mask'] = source.overrides['state_mask'][0]
            return result
        hop, rate = self.config.audio['hop_size'], self.config.audio['sample_rate']
        vocabulary = self.v_payload['vocabulary']
        if type(vocabulary.get('SP')) is not int or vocabulary['SP'] < 1:
            raise ValueError('原生前窗需要完整的全局 SP 词表合同')
        merged = prepend_context(item(plan), item(previous),
            frames=max(1, round(context_seconds * rate / hop)), sp_frames=0,
            sp_token_id=vocabulary['SP'], hop_size=hop, sample_rate=rate)
        prefix_frames = int(merged.pop('context_frames'))
        overrides = {'state': merged.pop('_override_state')[None],
                     'state_mask': merged.pop('_override_mask')[None]}
        batch = {name: value[None] for name, value in merged.items()}
        metadata = {**plan.metadata, 'context_frames': prefix_frames,
            'context_seconds': prefix_frames * hop / rate,
            'model_frames': batch['frame_mask'].shape[1]}
        return replace(plan, batch=batch, overrides=overrides, metadata=metadata), prefix_frames

    @torch.inference_mode()
    def synthesize(self,score,*,seed=0,prev_score=None,context_seconds=3.,detail=False):
        from modules.neural.acoustic_waveform import render_acoustic_waveform
        plan=plan_score(score,self.variance,self.config,self.v_payload['vocabulary'],
            self.v_payload['speakers'],self.v_payload['languages'],self.device,
            global_phonemes=self.v_payload['global_phonemes'])
        prefix_frames = prefix_tokens = 0
        if prev_score is not None:
            previous = plan_score(prev_score,self.variance,self.config,self.v_payload['vocabulary'],
                self.v_payload['speakers'],self.v_payload['languages'],self.device,
                global_phonemes=self.v_payload['global_phonemes'])
            target_tokens = plan.batch['tokens'].shape[1]
            plan, prefix_frames = self._prepend_previous(plan, previous, context_seconds=context_seconds)
            prefix_tokens = plan.batch['tokens'].shape[1] - target_tokens
        if self.performance is not None and detail:
            raise ValueError('修复包不叠加旧版手工细节处理')
        values=(self.variance.infer(plan.batch,plan.overrides) if self.performance is None
                else self.performance.predict(self,plan))
        if detail:
            from inference.aco_detail import score_pitch, articulate
            values = score_pitch(values, plan.batch, plan.overrides)
        generator=torch.Generator(device=self.device).manual_seed(seed)
        batch,frames=plan.batch['frame_mask'].shape
        noise=torch.randn(batch,frames,self.config.audio['num_mels'],device=self.device,generator=generator)
        if self.performance is None:
            acoustic=self.acoustic.render_external(plan.batch,values['f0'],values['voiced'],
                values['condition_state'],noise=noise,steps=8)
        else:
            acoustic=self.performance.render(self.acoustic,plan.batch,values,noise)
        if detail:
            from inference.aco_release import release_mel
            mel = articulate(acoustic['mel'], acoustic['voiced'], plan.batch['frame_mask'])
            acoustic['mel'] = release_mel(mel, acoustic['voiced'], plan.batch['frame_mask'],
                                          values['condition_state'], plan.overrides)
        vocoder_noise=torch.randn(batch,1,frames*self.vocoder.generator.upp,device=self.device,generator=generator)
        waveform=render_acoustic_waveform(self.vocoder,self.acoustic.wave_source,acoustic['source_filter'],
            acoustic['mel'],acoustic['f0'],acoustic['voiced'],plan.batch['frame_mask'],vocoder_noise)
        if waveform.shape!=(batch,frames*self.config.audio['hop_size']):
            raise RuntimeError('声码器波形长度不符')
        # 模型和声码器完整读取前窗，音频与逐帧/逐音素状态只在输出边界裁除。
        first_sample = prefix_frames * self.config.audio['hop_size']
        audio=waveform[0,first_sample:first_sample+plan.samples].float().cpu().numpy()
        state = {}
        for name, value in values.items():
            if not isinstance(value, torch.Tensor):
                continue
            offset = prefix_tokens if name in ('log_duration', 'duration_logits', 'durations') else prefix_frames
            state[name] = value[0, offset:].cpu().numpy()
        state.update({name:acoustic[name][0,prefix_frames:].cpu().numpy()
            for name in ('mel','source_filter','macro_pos_env','macro_neg_env','macro_rms_env')})
        report={'schema_version':3,'interface':'chaosinger.v3.onnx.v1','backend':'torch',
            'sample_rate':self.config.audio['sample_rate'],'samples':len(audio),'seed':seed,
            'variance_step':self.v_payload['step'],'acoustic_step':self.a_payload['step'],
            'flow_steps':8,**plan.metadata}
        if detail:
            report['aco_detail'] = True
        if self.performance is not None:
            report.update(performance_sha256=self.performance.sha,
                          decoder='residual_rotation', residual_scale=self.performance.scale)
        return audio,report,state

    def synthesize_file(self,score_path,output_path,*,seed=0,overwrite=False,
                        prev_score_path=None,context_seconds=3.,detail=False):
        """文件入口可选读取前句乐谱；所有路径沿用项目相对路径校验。"""
        previous = None if prev_score_path is None else load_score(prev_score_path)
        def synthesize(score, *, seed=0):
            return self.synthesize(score,seed=seed,prev_score=previous,context_seconds=context_seconds,detail=detail)
        return write_synthesis(score_path,output_path,synthesize,seed=seed,overwrite=overwrite)
