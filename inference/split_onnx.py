"""读取VAR、ACO及可选独立声码器，以用户音素时长串联真实合成。"""
from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import soundfile as sf
import torch

from basics.config import Config, project_path
from basics.controls import (CATEGORIES, CONTROL_DIM, registration_control, REGISTRATION_STRENGTHS,
                             registration_revision, require_registration_compatible, registry_hash)
from deployment.native import sha256_file
from inference.native_score import load_score, plan_score


class _Voicebank:
    def __init__(self, path, task):
        import onnxruntime as ort

        directory = project_path(path, output=True)
        metadata = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        expected = f'chaosinger.v2.onnx.{task}.v4' if task in ('variance', 'acoustic') else f'chaosinger.v2.onnx.{task}.v1'
        if metadata.get('interface') != expected or metadata.get('model') != 'model.onnx':
            raise ValueError(f'新正式程序只接受{task}新接口，旧声库请使用2.3.5独立产品')
        self.registration_control_revision = None
        if task in ('variance', 'acoustic'):
            self.registration_control_revision = registration_revision(metadata.get('controls', {}).get('registration_control'))
            if metadata['controls'].get('registry_hash') != registry_hash():
                raise ValueError('新声库注册表不是独立声区revision2')
        files = metadata['files']
        if 'model.onnx' not in files:
            raise ValueError('发布清单没有模型摘要')
        for name, expected in files.items():
            if Path(name).name != name or '/' in name or '\\' in name or ':' in name:
                raise ValueError('发布清单包含非法资产路径')
            file = directory / name
            if (not file.is_file() or file.is_symlink() or file.is_junction()
                    or file.resolve().parent != directory or sha256_file(file) != expected):
                raise ValueError(f'发布资产缺失或校验失败：{name}')
        from deployment.voicebank_config import verify_voicebank_config
        verify_voicebank_config(directory, metadata)
        # 新底模资产与主声线一样受清单保护；旧包缺声明时仍读取完整身份。
        from deployment.speaker_base import read_speaker_base
        self.speaker_base = read_speaker_base(directory, metadata)
        if task == 'acoustic':
            from deployment.speakers import validate_acoustic_identity_manifest
            validate_acoustic_identity_manifest(metadata)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory / 'model.onnx'), sess_options=options,
                                            providers=['CPUExecutionProvider'])
        self.inputs = tuple(value.name for value in self.session.get_inputs())
        self.outputs = tuple(value.name for value in self.session.get_outputs())
        if self.inputs != tuple(metadata['inputs']) or self.outputs != tuple(metadata['outputs']):
            self.close()
            raise ValueError(f'{task} 图的真实张量名称与发布清单不一致')
        if task == 'acoustic':
            # manifest/YAML不能把旧图冒充为新版；数值标记与实际noise支路
            # 必须同时一致，防止仅更新配置却未替换完整身份图。
            revision = metadata.get('acoustic_identity_revision', 0)
            graph_metadata = self.session.get_modelmeta().custom_metadata_map
            declared = graph_metadata.get('chaosinger.acoustic_identity_revision')
            flow = graph_metadata.get('chaosinger.acoustic_identity_flow')
            norm = graph_metadata.get('chaosinger.acoustic_identity_norm')
            layers = graph_metadata.get('chaosinger.acoustic_identity_layers')
            if ((revision in (1, 2) and (declared != str(revision) or flow != str(int(bool(metadata['flow_steps'])))
                                   or ('noise' in self.inputs) != bool(metadata['flow_steps'])))
                    or (revision == 2 and (norm != 'bounded_post_rms_film_v1'
                        or layers != str(metadata['identity_normalization']['layers'])))
                    or (revision in (0, 1) and (norm is not None or layers is not None))
                    or (revision == 0 and (declared is not None or flow is not None))):
                self.close()
                raise ValueError('声学身份manifest与真实ONNX图版本或Flow支路不一致')
        self.metadata = metadata
        self.input_shapes = {value.name: tuple(value.shape) for value in self.session.get_inputs()}
        if task in ('variance', 'acoustic'):
            declared = self.session.get_modelmeta().custom_metadata_map.get('chaosinger.registration_control_revision')
            if declared != '2':
                self.close()
                raise ValueError('新声库合同与真实ONNX独立声区版本不一致，禁止只改manifest')
        if task == 'variance':
            from basics.vocal_outputs import VARIANCE_OUTPUT_NAMES, vocal_output_contract
            shape = self.input_shapes.get(REGISTRATION_STRENGTHS, ())
            types = {value.name: value.type for value in self.session.get_inputs()}
            if (self.outputs != VARIANCE_OUTPUT_NAMES or metadata.get('vocal_outputs') != vocal_output_contract()
                    or shape[-1:] != (4,) or len(shape) != 3
                    or self.input_shapes.get('registration_mask') != shape
                    or types.get(REGISTRATION_STRENGTHS) != 'tensor(float)'
                    or types.get('registration_mask') != 'tensor(float)'
                    or 'registration' in self.inputs or 'registration_weights' in self.inputs):
                self.close()
                raise ValueError('Variance v4具名输出或独立声区[B,T,4]图输入不一致')

    def close(self):
        # 移除 Python 持有的会话引用，及时解除 ORT 对外部权重文件的映射。
        self.session = None

    def evaluate(self, values):
        if self.session is None:
            raise RuntimeError('ONNX 会话已关闭')
        if self.metadata.get('task') == 'variance':
            if REGISTRATION_STRENGTHS not in values or 'registration_mask' not in values:
                raise ValueError('Variance v4必须使用独立声区强度和逐轴mask')
            strengths, mask = values[REGISTRATION_STRENGTHS], values['registration_mask']
            expected = (*values['frame_mask'].shape, 4)
            if (strengths.dtype != np.float32 or mask.dtype != np.float32
                    or strengths.shape != expected or mask.shape != expected
                    or not np.isfinite(strengths).all() or not np.isfinite(mask).all()
                    or ((strengths < 0) | (strengths > 1)).any() or ((mask != 0) & (mask != 1)).any()
                    or 'registration_weights' in values or 'registration' in values):
                raise ValueError('Variance v4声区必须为有限[0,1]强度及0/1逐轴mask，NaN仅允许在谱面层')
        elif self.metadata.get('task') == 'acoustic':
            state, mask = values['condition_state'], values['frame_mask']
            if (state.dtype != np.float32 or state.shape != (*mask.shape, 19)
                    or not np.isfinite(state).all() or (np.abs(state[..., :12]) > 1.000002).any()
                    or ((state[..., 12:] < 0) | (state[..., 12:] > 1.000002)).any()
                    or not np.allclose(state[..., 16:19].sum(-1)[mask], 1., rtol=2e-6, atol=2e-6)):
                raise ValueError('Acoustic v4条件必须保持独立声区和onset概率合同，禁止重标旧缓存')
        result = self.session.run(list(self.outputs), {name: np.ascontiguousarray(values[name]) for name in self.inputs})
        if not all(np.isfinite(value).all() for value in result):
            raise FloatingPointError('ORT 合成产生非有限值')
        return dict(zip(self.outputs, result, strict=True))


class SplitOnnxSinger:
    """使用公开声音 ID 配对。时长编辑由乐谱控制，生成只接收实际对齐帧。"""

    def __init__(self, variance, acoustic, vocoder=None):
        self.variance = _Voicebank(variance, 'variance')
        self.acoustic = None
        self.vocoder = None
        try:
            self.acoustic = _Voicebank(acoustic, 'acoustic')
            v, a = self.variance.metadata, self.acoustic.metadata
            for key in ('audio', 'languages', 'vocabulary'):
                if v[key] != a[key]:
                    raise ValueError(f'Acoustic 与 Variance 的 {key} 契约不一致')
            require_registration_compatible(a['controls'].get('registration_control'), self.variance.registration_control_revision)
            if v['controls']['registry_hash'] != a['controls']['registry_hash']:
                raise ValueError('两模型使用不同声乐状态顺序')
            from deployment.variance_carrier import validate_carrier_contract
            if 'acoustic_conditioning' in v and v['acoustic_conditioning'] is None:
                raise ValueError('显式载波条件桥不能为null')
            self.acoustic_conditioning = validate_carrier_contract(
                v.get('acoustic_conditioning'), source_manifest=v, acoustic_manifest=a)
            if 'waveform' not in self.acoustic.outputs:
                reference = a.get('vocoder')
                if (a['interface'] != 'chaosinger.v2.onnx.acoustic.v4'
                        or not isinstance(reference, dict)
                        or set(reference) != {'directory', 'manifest_sha256'}
                        or not isinstance(reference.get('directory'), str)
                        or not reference['directory'].startswith('../')
                        or reference['directory'][3:] in ('', '.', '..')
                        or Path(reference['directory'][3:]).name != reference['directory'][3:]):
                    raise ValueError('Acoustic缺少合法的同级独立声码器绑定')
                expected = project_path(acoustic, output=True).parent / reference['directory'][3:]
                selected = project_path(vocoder, output=True) if vocoder is not None else expected
                relative = selected.relative_to(project_path('.')).as_posix()
                if sha256_file(selected / 'manifest.json') != reference['manifest_sha256']:
                    raise ValueError('独立声码器与ACO绑定的manifest SHA不一致')
                self.vocoder = _Voicebank(relative, 'vocoder')
                if (self.vocoder.metadata['audio'] != a['audio']
                        or self.vocoder.metadata['source_filter_revision'] != a.get('source_filter_revision')
                        or self.vocoder.metadata['source_phase_clock'] != a.get('source_phase_clock')
                        or self.acoustic.outputs != ('mel', 'f0', 'voiced', 'source_filter')):
                    raise ValueError('独立声码器的时基、相位或声门输出契约与ACO不一致')
            elif vocoder is not None:
                raise ValueError('内联声码器的旧ACO不能再附加第二个声码器')
            self.config = Config(audio=a['audio'])
            # 同一公开声线可以在两包中占不同数值行。调用各图前分别换算，不能直接复制行号。
            self.speakers = {name: index for name, index in v['speakers'].items() if name in a['speakers']}
            if not self.speakers:
                raise ValueError('两张图没有可以配对的公开声线')
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.vocoder is not None:
            self.vocoder.close()
        if self.acoustic is not None:
            self.acoustic.close()
        self.variance.close()

    def __enter__(self):
        if self.variance.session is None or self.acoustic.session is None:
            raise RuntimeError('歌声合成器已关闭')
        return self

    def __exit__(self, *_):
        self.close()

    def predict_durations(self, tokens, speaker, language, note_midi, note_rest):
        # 时长头在音符帧条件注入之前计算，与真实帧布局无循环依赖。
        # 为同一图提供一帧合法占位；其余输出丢弃，实际合成重用真实乐谱帧。
        batch = tokens.shape[0]
        shape = (batch, 1)
        registration = {REGISTRATION_STRENGTHS: np.zeros((*shape, 4), np.float32)}
        observed = self.variance.evaluate({**registration, 'tokens': tokens.numpy(), 'speaker_id': speaker.numpy(),
            'language_id': language.numpy(), 'mel2ph': np.ones(shape, np.int64),
            'frame_mask': np.ones(shape, bool), 'note_midi': note_midi[:, :1].numpy().astype(np.float32),
            'note_rest': note_rest[:, :1].numpy(), 'note_phase': np.zeros(shape, np.float32),
            'phone_phase': np.zeros(shape, np.float32), 'note_duration': np.ones(shape, np.float32),
            'controls': np.zeros((*shape, CONTROL_DIM), np.float32),
            'control_mask': np.zeros((*shape, CONTROL_DIM), np.float32),
            'registration_mask': np.zeros((*shape, 4), np.float32),
            'onset': np.full(shape, -1, np.int64), 'onset_mask': np.zeros(shape, np.float32)})
        return torch.from_numpy(observed['durations'])

    def synthesize(self, score, *, seed=0):
        v, a = self.variance.metadata, self.acoustic.metadata
        plan = plan_score(score, self, self.config, v['vocabulary'], self.speakers,
                          v['languages'], torch.device('cpu'),
                          registration_control_revision=self.variance.registration_control_revision)
        base = {name: value.numpy() for name, value in plan.batch.items()}
        var_feed = {**base, **{name: value.numpy() for name, value in plan.overrides.items()}}
        conditions = self.variance.evaluate(var_feed)
        from deployment.variance_carrier import acoustic_carrier_state
        aco_feed = {**base, 'speaker_id': np.asarray([a['speakers'][score['speaker']]], dtype=np.int64),
                    'condition_f0': conditions['f0'], 'condition_voiced': conditions['voiced'],
                    'condition_state': acoustic_carrier_state(conditions['condition_state'],
                        base['frame_mask'], self.acoustic_conditioning)}
        rng = np.random.default_rng(seed)
        frames = base['frame_mask'].shape[1]
        if 'noise' in self.acoustic.inputs:
            aco_feed['noise'] = rng.standard_normal((1, frames, a['audio']['num_mels']), dtype=np.float32)
        if 'vocoder_noise' in self.acoustic.inputs:
            shape = self.acoustic.input_shapes['vocoder_noise']
            aco_feed['vocoder_noise'] = rng.standard_normal((1, shape[1], frames), dtype=np.float32)
        result = self.acoustic.evaluate(aco_feed)
        if self.vocoder is not None:
            vocoder_feed = {**result, 'frame_mask': base['frame_mask']}
            if 'vocoder_noise' in self.vocoder.inputs:
                shape = self.vocoder.input_shapes['vocoder_noise']
                vocoder_feed['vocoder_noise'] = rng.standard_normal((1, shape[1], frames), dtype=np.float32)
            result['waveform'] = self.vocoder.evaluate(vocoder_feed)['waveform']
        if (not np.array_equal(conditions['voiced'], result['voiced'])
                or not np.array_equal(conditions['f0'], result['f0'])):
            raise RuntimeError('Acoustic 的实际 F0/清浊与上游条件不一致')
        if result['waveform'].shape != (1, frames * a['audio']['hop_size']):
            raise RuntimeError('ONNX 波形长度与实际乐句几何不一致')
        return result['waveform'][0, :plan.samples], plan

    def synthesize_file(self, score_path, output_path, *, seed=0, overwrite=False):
        output = project_path(output_path, output=True)
        if output.suffix.lower() != '.wav' or output.exists() and not overwrite:
            raise ValueError('输出必须为项目内 WAV，且已有文件需要 --overwrite')
        audio, plan = self.synthesize(load_score(score_path), seed=seed)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f'.{output.stem}.{uuid4().hex}.wav')
        rate = self.config.audio['sample_rate']
        try:
            sf.write(temporary, audio, rate, subtype='PCM_24')
            info = sf.info(temporary)
            if (info.samplerate, info.channels, info.frames, info.subtype) != (rate, 1, len(audio), 'PCM_24'):
                raise RuntimeError('PCM24 音频回读不一致')
            if overwrite:
                os.replace(temporary, output)
            else:
                # Windows 同目录 rename 不覆盖突然出现的目标。
                if os.name == 'nt':
                    temporary.rename(output)
                else:
                    os.link(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
        return {'output': output_path, 'sample_rate': rate, 'samples': len(audio),
                'bit_depth': 24, 'frames': plan.metadata['frames'], 'seed': seed}
