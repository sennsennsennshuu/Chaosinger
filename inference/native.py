"""可部署的 Python 推理接口；公开编辑面只接受具名声乐参数。"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import soundfile as sf
import torch

from basics.config import PROJECT_ROOT, config_from_dict, project_path
from basics.controls import CONTROL_NAMES, CONTROL_SEMANTICS, denormalize_array, registry_hash, registration_control, require_registration_compatible
from inference.native_score import load_score, plan_score
from modules.neural.model import NeuralSinger
from modules.vocoders.pc_nsf import PCNSFHiFiGAN
from utils.audio import AudioSpec


def _validate_table(table: Any, name: str, padding: bool = False) -> dict[str, int]:
    if not isinstance(table, dict) or not table or any(not isinstance(k, str) or type(v) is not int for k, v in table.items()):
        raise ValueError(f'{name} 必须是非空 symbol:id 字典')
    if set(table.values()) != set(range(len(table))):
        raise ValueError(f'{name} 的 ID 必须唯一且从零连续')
    if padding and table.get('<pad>') != 0:
        raise ValueError('音素词表需要 <pad>:0')
    return table


def read_inference_checkpoint(path: str) -> dict[str, Any]:
    """CPU 也能读取在 CUDA 上保存的模型；从不恢复优化器或设备 RNG。"""
    file = project_path(path)
    if file.is_dir():
        file = file / 'latest.json'
    expected_step = None
    if file.suffix.lower() == '.json':
        from deployment.native import sha256_file
        index = json.loads(file.read_text(encoding='utf-8'))
        name = index.get('checkpoint')
        if index.get('format_version') != 1 or not isinstance(name, str) or Path(name).name != name:
            raise ValueError('latest.json 的版本或 checkpoint 文件名无效')
        candidate = (file.parent / name).resolve()
        if candidate.parent != file.parent.resolve() or not candidate.is_relative_to(PROJECT_ROOT):
            raise ValueError('latest.json 不能指向其它目录')
        if not candidate.is_file() or sha256_file(candidate) != index.get('sha256'):
            raise ValueError('latest.json 与 checkpoint 的 SHA256 不一致')
        expected_step = index.get('step')
        file = candidate
    if not file.is_file():
        raise FileNotFoundError(f'找不到已训练的 v2 checkpoint：{path}；本轮没有运行训练')
    from deployment.native import verify_bundle
    verify_bundle(file)
    payload = torch.load(file, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict) or payload.get('kind') not in ('training', 'inference'):
        raise ValueError('只接受 v2 训练 checkpoint 或原生推理 bundle，不接受其它模型格式')
    if payload.get('kind') == 'training':
        # 复用公共训练载荷检查，绑定根字段、metadata、词表和 EMA，避免两套加载规则漂移。
        from utils.checkpoint import _check_public_payload
        _check_public_payload(payload)
    if payload.get('format_version') != 1 or (expected_step is not None and payload.get('step') != expected_step):
        raise ValueError('checkpoint 格式或 latest 步数不匹配')
    metadata = payload.get('metadata', {})
    if not isinstance(metadata, dict):
        raise ValueError('checkpoint metadata 必须为字典')
    config_data = payload.get('config', metadata.get('config'))
    if not isinstance(config_data, dict):
        raise ValueError('checkpoint 缺少版本化配置')
    if type(config_data.get('model', {}).get('registration_control_revision')) is not int or config_data['model']['registration_control_revision'] != 2:
        raise ValueError('旧或缺失声区revision的checkpoint不能由新正式程序加载；请使用2.3.5')
    if payload.get('kind') == 'inference':
        require_registration_compatible(metadata.get('registration_control'))
        if (metadata.get('registry_hash') != registry_hash()
                or metadata.get('config_hash') != hashlib.sha256(json.dumps(config_data, sort_keys=True, ensure_ascii=False,
                    separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()):
            raise ValueError('新checkpoint的原始saved config与metadata声区身份不一致')
    from modules.neural.registration_contract import validate_registration_weights
    for key in ('model', 'ema'):
        if payload.get(key) is not None:
            validate_registration_weights(payload[key])
    config = config_from_dict(config_data)
    declared_hash = payload.get('registry_hash', metadata.get('registry_hash'))
    if declared_hash != registry_hash(config.model.registration_control_revision):
        raise ValueError('checkpoint 原生声乐参数契约不匹配，拒绝同维度但不同语义的加载')
    bundle = verify_bundle(file)
    if bundle is not None:
        require_registration_compatible(bundle.get('registration_control'), config.model.registration_control_revision)
    if type(payload.get('step')) is not int or payload['step'] < 1:
        raise ValueError('checkpoint 没有已完成的训练步；不能把随机初始化作为可用歌唱模型')
    nested = metadata.get('vocabularies', {})
    tables = {name: _validate_table(payload.get(name, nested.get(name)), name, padding=name == 'vocabulary')
              for name in ('vocabulary', 'speakers', 'languages')}
    if 'config_hash' in metadata:
        encoded = json.dumps(config_data, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        if hashlib.sha256(encoded.encode()).hexdigest() != metadata['config_hash']:
            raise ValueError('checkpoint 配置摘要无效')
    for name, table in tables.items():
        expected = metadata.get('vocabulary_hashes', {}).get(name)
        if expected:
            actual = hashlib.sha256(json.dumps(table, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            if actual != expected:
                raise ValueError(f'checkpoint 的 {name} 摘要无效')
    return {**payload, 'resolved_config': config, 'resolved_path': file.relative_to(PROJECT_ROOT).as_posix(), **tables}


class Singer:
    """从已训练权重生成乐句。构造不读取任何原始语料，也不运行音高提取。"""
    def __init__(self, checkpoint: str, device: str = 'auto'):
        if device not in ('auto', 'cpu', 'cuda'):
            raise ValueError('device 只允许 auto/cpu/cuda')
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('已选择 CUDA，但当前 PyTorch 或显卡不可用')
        self.device = torch.device(device)
        payload = read_inference_checkpoint(checkpoint)
        self.config = payload['resolved_config']
        if self.config.task != 'unified':
            raise ValueError('独立模型请先导出，使用 --acoustic 与 --variance 串联推理')
        self.vocabulary, self.speakers, self.languages = (payload[name] for name in ('vocabulary', 'speakers', 'languages'))
        self.model = NeuralSinger(self.config, len(self.vocabulary), len(self.speakers), len(self.languages))
        weights = payload.get('ema') or payload.get('model')
        if not isinstance(weights, dict) or not weights or any(not isinstance(v, torch.Tensor) for v in weights.values()):
            raise ValueError('checkpoint 没有完整的模型/EMA state_dict')
        for key, value in weights.items():
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError(f'checkpoint 权重含非有限值：{key}')
        reference = self.model.state_dict()
        if set(weights) != set(reference):
            raise ValueError('checkpoint 的模型参数名称不完整或含多余字段')
        for key, value in weights.items():
            if value.dtype != reference[key].dtype or value.shape != reference[key].shape or value.layout != reference[key].layout:
                raise ValueError(f'checkpoint 参数形状/类型不匹配：{key}')
        self.model.load_state_dict(weights, strict=True)
        self.model.to(self.device).eval()
        self.step, self.checkpoint = payload['step'], checkpoint
        from deployment.native import verify_bundle
        resolved_checkpoint = project_path(payload['resolved_path'])
        bundle = verify_bundle(resolved_checkpoint)
        if bundle and bundle.get('vocoder'):
            bundled_vocoder = (resolved_checkpoint.parent / bundle['vocoder']).resolve()
            self.config.vocoder_checkpoint = bundled_vocoder.relative_to(PROJECT_ROOT).as_posix()
        self.spec = AudioSpec(**self.config.audio)
        self._vocoder = None

    @torch.inference_mode()
    def synthesize(self, score: dict[str, Any], *, seed: int = 0, steps: int | None = None) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
        if steps is not None and (type(steps) is not int or steps < 1):
            raise ValueError('steps 必须为正整数或 None')
        plan = plan_score(score, self.model, self.config, self.vocabulary, self.speakers, self.languages, self.device)
        if self._vocoder is None:
            self._vocoder = PCNSFHiFiGAN(project_path(self.config.vocoder_checkpoint), self.spec, device=str(self.device))
        devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()] if self.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            use_flow = self.config.loss.flow > 0 and self.step > self.config.loss.flow_start_step
            result = self.model.infer(plan.batch, plan.overrides, steps=steps, seed=seed, use_flow=use_flow)
            waveform = self._vocoder(result['mel'].float(), result['f0'].float())
        audio = waveform[0, :plan.samples].float().cpu().numpy()
        if len(audio) != plan.samples or not np.isfinite(audio).all():
            raise RuntimeError('声码器输出长度/数值无效，拒绝截短后冒充完整音频')
        state = {key: (value[0] if value.dtype == torch.bool else value[0].float()).cpu().numpy() for key, value in result.items() if key != 'mel'}
        state['controls'] = denormalize_array(state['controls'])
        state['control_names'] = np.asarray(CONTROL_NAMES)
        report = {'schema_version': 2, 'checkpoint': self.checkpoint, 'training_step': self.step,
            'audio': self.spec.to_dict(), 'speaker': score['speaker'], 'language': score['language'],
            'seed': seed, 'flow_steps': (steps or self.config.model.flow_steps) if use_flow else 0, **plan.metadata,
            'flow_active': use_flow,
            'samples': len(audio), 'peak': float(np.abs(audio).max(initial=0)),
            'control_semantics': CONTROL_SEMANTICS,
            'registration_control': registration_control(self.config.model.registration_control_revision),
            'scope': 'neural_generation; quality_requires_independent_listening_and_holdout_validation'}
        return audio, report, state

    def synthesize_file(self, score_path: str, output_path: str, *, seed: int = 0, steps: int | None = None,
                        overwrite: bool = False) -> dict[str, Any]:
        output = project_path(output_path, output=True)
        if output.suffix.lower() != '.wav':
            raise ValueError('输出路径必须为 .wav')
        report_path = output.with_suffix('.report.json')
        state_path = output.with_suffix('.controls.npz')
        if not overwrite and any(p.exists() for p in (output, report_path, state_path)):
            raise FileExistsError('输出或配套元数据已存在；请换路径或显式使用 --overwrite')
        audio, report, state = self.synthesize(load_score(score_path), seed=seed, steps=steps)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary: list[Path] = []
        try:
            for target, kind in ((state_path, 'state'), (report_path, 'report'), (output, 'audio')):
                temp = target.with_name(f'.{target.name}.{uuid.uuid4().hex}.tmp')
                temporary.append(temp)
                with temp.open('wb') as handle:
                    if kind == 'state':
                        np.savez_compressed(handle, **state)
                    elif kind == 'report':
                        handle.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8'))
                    else:
                        sf.write(handle, audio, self.spec.sample_rate, format='WAV', subtype='PCM_24')
                    handle.flush()
                    os.fsync(handle.fileno())
            # WAV 最后提交，成功出现的 WAV 始终伴随已完成的控制记录和报告。
            for temp, target in zip(temporary, (state_path, report_path, output), strict=True):
                os.replace(temp, target)
            return report
        finally:
            for path in temporary:
                path.unlink(missing_ok=True)
