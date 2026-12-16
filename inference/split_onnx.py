"""v3完整乐谱的VAR→ACO→Vocoder ONNX推理，严格共享物理状态而不做二次归一化。"""
from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4
import numpy as np
import torch

from basics.contract import decode_state, validate_state
from deployment.contracts import ROOT, read_json, relative_path, sha256_file, safe_member
from deployment.ort_runtime import create_session, inspect_cuda_profile, load_package, validate_feed
from inference.native import write_synthesis
from inference.native_score import plan_score


class _Voicebank:
    """包完整性、真实图元数据和provider先通过门禁，随后才允许输入实际乐谱。"""
    def __init__(self,path,task,*,provider='cpu',allow_untrained_fixture=False):
        self.directory,self.metadata,graph_path=load_package(path,task)
        if not allow_untrained_fixture and (self.metadata.get('training_step',0)<1
                                           or not self.metadata.get('production_architecture')):
            raise ValueError('随机结构/小fixture不是已训练声库，不能用于正式乐谱推理')
        self.graph_path=graph_path
        self.provider=provider
        self.executions=0
        self.profile=None
        prefix=('artifacts/ort_profiles/'+uuid4().hex+'/'+task) if provider=='cuda' else None
        self.session=create_session(graph_path,provider=provider,profile_prefix=prefix)
        self.inputs=set(self.metadata['inputs'])

    def evaluate(self,values):
        if self.session is None:
            raise RuntimeError('ORT会话已经关闭')
        if 'condition_state' in values:
            code=torch.from_numpy(values['condition_state'])
            mask=torch.from_numpy(values['frame_mask'])
            validate_state(code,mask)
            decoded=decode_state(code,mask)
            if not np.allclose(decoded['f0'].numpy(),values['condition_f0'],atol=1e-3,rtol=1e-5):
                raise ValueError('ACO的f0与同一32维状态内物理F0不一致')
            if not np.array_equal(decoded['voiced'].numpy()>=.5,values['condition_voiced']):
                raise ValueError('ACO的voiced与同一32维状态不一致')
        feed=validate_feed(self.session,values)
        observed=self.session.run(self.metadata['outputs'],feed)
        self.executions+=1
        if any(not np.isfinite(value).all() for value in observed):
            raise RuntimeError('ORT输出包含NaN/Inf')
        return dict(zip(self.metadata['outputs'],observed,strict=True))

    def close(self):
        if self.session is None:
            return
        if self.provider=='cuda':
            path=self.session.end_profiling()
            if self.executions:
                self.profile=inspect_cuda_profile(path,self.graph_path)
        self.session=None


class SplitOnnxSinger:
    """公开CPU/CUDA入口保留词典、时长、元音起拍与物理轨迹编辑。"""
    def __init__(self,variance=None,acoustic=None,vocoder=None,*,suite=None,provider='cpu',
                 allow_untrained_fixture=False,voicebank=None):
        if voicebank is not None:
            if suite is not None:
                raise ValueError('voicebank与suite二选一')
            suite = voicebank
        if suite is not None:
            if any(value is not None for value in (variance,acoustic,vocoder)):
                raise ValueError('suite与三个组件目录二选一')
            root=relative_path(suite)
            suite_manifest=root/'suite.json'
            if suite_manifest.is_file():
                summary=read_json(safe_member(root,'suite.json'))
                if summary.get('schema_version')!=3 or summary.get('interface')!='chaosinger.v3.onnx.v1':
                    raise ValueError('只接受v3三图suite')
                directories={}
                for task in ('variance','acoustic','vocoder'):
                    declaration=summary['components'][task]
                    # directory必须是包内规范目录，不能允许../链接到另一份模型。
                    member=declaration['directory']
                    safe_member(root,member+'/manifest.json')
                    path=root/member
                    if sha256_file(path/'manifest.json')!=declaration['manifest_sha256']:
                        raise ValueError('suite组件manifest摘要不匹配')
                    directories[task]=path.relative_to(ROOT).as_posix()
            else:
                # 兼容 v2 风格声库目录：直接按 var/、aco/、vocoder/ 自动发现三组件。
                directories={}
                for task,member in (('variance','var'),('acoustic','aco'),('vocoder','vocoder')):
                    safe_member(root,member+'/manifest.json')
                    directories[task]=(root/member).relative_to(ROOT).as_posix()
            variance,acoustic,vocoder=(directories[task] for task in ('variance','acoustic','vocoder'))
        if any(value is None for value in (variance,acoustic,vocoder)):
            raise ValueError('必须提供完整VAR/ACO/Vocoder三组件目录，推荐使用suite')
        self.variance=self.acoustic=self.vocoder=None
        try:
            self.variance=_Voicebank(variance,'variance',provider=provider,allow_untrained_fixture=allow_untrained_fixture)
            self.acoustic=_Voicebank(acoustic,'acoustic',provider=provider,allow_untrained_fixture=allow_untrained_fixture)
            self.vocoder=_Voicebank(vocoder,'vocoder',provider=provider,allow_untrained_fixture=allow_untrained_fixture)
            v,a,c=(bank.metadata for bank in (self.variance,self.acoustic,self.vocoder))
            if v.get('performance_sha256') != a.get('performance_sha256'):
                raise ValueError('VAR 与 ACO 演唱层不配套')
            for key in ('audio','vocabulary','languages','speakers','vocab_size','global_phonemes',
                        'merged_phoneme_groups','dictionary_sha256','state_contract_sha256'):
                if v[key]!=a[key]:
                    raise ValueError(f'VAR/ACO配对{key}不一致')
            for key in ('audio','state_contract_sha256'):
                if a[key]!=c[key]:
                    raise ValueError(f'VAR/ACO/Vocoder配对{key}不一致')
            if isinstance(a.get('vocoder'),dict) and 'manifest_sha256' in a['vocoder']:
                if sha256_file(self.vocoder.directory/'manifest.json')!=a['vocoder']['manifest_sha256']:
                    raise ValueError('ACO声明的vocoder manifest摘要与实际声码器不匹配')
            self.speakers=v['speakers']
            self.provider=provider
            self.config=SimpleNamespace(audio=v['audio'],data={'max_phrase_seconds':min(
                v['max_phrase_seconds'],a['max_phrase_seconds'])})
        except BaseException:
            self.close()
            raise

    def predict_durations(self,tokens,speaker_id,language_id,note_midi,note_rest,speaker_strength=None,
                          duration_score=None):
        """显式token音符直接进VAR时长头；一帧占位只供同图其余无关输出。"""
        batch=tokens.shape[0]
        shape=(batch,1)
        if duration_score is None:
            blank = torch.zeros_like(note_midi)
            duration_score = torch.stack((blank, blank, blank, note_midi, note_rest.float()), -1)
        values={'tokens':tokens.cpu().numpy(),'speaker_id':speaker_id.cpu().numpy(),
            'duration_score':duration_score.cpu().numpy().astype(np.float32),
            'language_id':language_id.cpu().numpy(),
            'speaker_strength':np.ones(batch,np.float32) if speaker_strength is None else speaker_strength.cpu().numpy(),
            'token_note_midi':note_midi.cpu().numpy().astype(np.float32),
            'token_note_rest':note_rest.cpu().numpy(),
            'mel2ph':np.ones(shape,np.int64),'frame_mask':np.ones(shape,bool),
            'note_midi':note_midi[:,:1].cpu().numpy().astype(np.float32),
            'note_rest':note_rest[:,:1].cpu().numpy(),
            'note_phase':np.zeros(shape,np.float32),'phone_phase':np.zeros(shape,np.float32),
            'note_duration':np.ones(shape,np.float32),
            'state':np.zeros((*shape,32),np.float32),'state_mask':np.zeros((*shape,32),np.float32)}
        return torch.from_numpy(self.variance.evaluate(values)['durations'])

    def synthesize(self,score,*,seed=0,detail=False):
        metadata=self.variance.metadata
        if detail and metadata.get('performance_sha256'):
            raise ValueError('演唱层已内置，不叠加旧版手工细节处理')
        plan=plan_score(score,self,self.config,metadata['vocabulary'],metadata['speakers'],
                        metadata['languages'],torch.device('cpu'),
                        global_phonemes=metadata['global_phonemes'])
        base={name:value.cpu().numpy() for name,value in plan.batch.items()}
        conditions=self.variance.evaluate({**base,**{name:value.cpu().numpy() for name,value in plan.overrides.items()}})
        if detail:
            from inference.aco_detail import score_pitch, articulate
            # 与原生入口共用处理；实际送入图的音高和最终导出的状态必须一致。
            corrected = score_pitch({k:torch.from_numpy(v) for k,v in conditions.items()},
                                    plan.batch, plan.overrides)
            conditions = {k:v.numpy() for k,v in corrected.items()}
        batch,frames=base['frame_mask'].shape
        rng=np.random.default_rng(seed)
        acoustic=self.acoustic.evaluate({**base,'condition_f0':conditions['f0'],
            'condition_voiced':conditions['voiced'],'condition_state':conditions['condition_state'],
            'noise':rng.standard_normal((batch,frames,self.config.audio['num_mels']),dtype=np.float32)})
        if not np.array_equal(conditions['voiced'],acoustic['voiced']) or not np.array_equal(conditions['f0'],acoustic['f0']):
            raise RuntimeError('ACO使用的实际F0/清浊与VAR条件不同')
        if detail:
            from inference.aco_release import release_mel
            uv = torch.from_numpy(acoustic['voiced'])
            mel = articulate(torch.from_numpy(acoustic['mel']), uv, plan.batch['frame_mask'])
            acoustic['mel'] = release_mel(mel, uv, plan.batch['frame_mask'],
                                          corrected['condition_state'], plan.overrides).numpy()
        waveform=self.vocoder.evaluate({**acoustic,'frame_mask':base['frame_mask'],
            'vocoder_noise':rng.standard_normal((batch,1,frames*self.vocoder.metadata['source_upp']),dtype=np.float32)})['waveform']
        if waveform.shape!=(batch,frames*self.config.audio['hop_size']):
            raise RuntimeError('ONNX波形时长与完整乐谱不符')
        audio=waveform[0,:plan.samples]
        state={name:value[0] for name,value in conditions.items()}
        state.update({name:acoustic[name][0] for name in ('mel','source_filter','macro_pos_env','macro_neg_env','macro_rms_env')})
        report={'schema_version':3,'interface':'chaosinger.v3.onnx.v1','backend':'onnx',
            'provider':self.provider,'sample_rate':self.config.audio['sample_rate'],
            'samples':len(audio),'seed':seed,'flow_steps':self.acoustic.metadata.get('flow_steps',8),
            'manifest_sha256':{task:sha256_file(bank.directory/'manifest.json') for task,bank in
                (('variance',self.variance),('acoustic',self.acoustic),('vocoder',self.vocoder))},**plan.metadata}
        if metadata.get('performance_sha256'):
            report.update({name:self.acoustic.metadata[name]
                           for name in ('performance_sha256','decoder','residual_scale')})
        if detail:
            report['aco_detail'] = True
        return audio,report,state

    def synthesize_file(self,score_path,output_path,*,seed=0,overwrite=False,detail=False):
        from functools import partial
        return write_synthesis(score_path,output_path,partial(self.synthesize,detail=detail),
                               seed=seed,overwrite=overwrite)

    def close(self):
        for bank in (self.variance,self.acoustic,self.vocoder):
            if bank is not None:
                bank.close()

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()
