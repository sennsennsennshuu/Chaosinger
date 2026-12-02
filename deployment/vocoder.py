"""独立声码器发布：保持原声门相位数学，只改变声学图与波形图的资产边界。"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from uuid import uuid4

import torch
from torch import nn

from basics.config import PROJECT_ROOT, project_path
from deployment.assets import vocoder_license_bytes
from deployment.native import sha256_file, verify_bundle
from deployment.onnx import OPSET, _VocoderGraph, _export_graph, _verify_graph
from deployment.voicebank_config import write_voicebank_config, verify_voicebank_config
from modules.neural.acoustic_waveform import render_acoustic_waveform
from modules.neural.source_filter import SourceFilter


class VocoderGraph(nn.Module):
    """Mel/F0及ACO所学8维补充参数到波形；原PCNSF内部相位仍只积分一次。"""
    output_names = ('waveform',)

    def __init__(self, vocoder, source_filter):
        super().__init__()
        self.vocoder, self.source_filter = vocoder, source_filter
        self.input_names = ('mel', 'f0', 'voiced', 'frame_mask', 'source_filter')
        if vocoder.has_noise:
            self.input_names += ('vocoder_noise',)

    def forward(self, *arguments):
        values = dict(zip(self.input_names, arguments, strict=True))
        noise = (values['vocoder_noise'],) if self.vocoder.has_noise else ()
        return render_acoustic_waveform(self.vocoder, self.source_filter,
            values['source_filter'], values['mel'], values['f0'], values['voiced'],
            values['frame_mask'], *noise)


def _source_checkpoint(payload):
    source = project_path(payload['resolved_path'])
    bundle = verify_bundle(source)
    return ((source.parent / bundle['vocoder']).resolve()
            if bundle and bundle.get('vocoder') else project_path(payload['resolved_config'].vocoder_checkpoint))


def export_vocoder(checkpoint_path, output_dir):
    """独立图不含歌手embedding、词表或训练清单，LICENSE只覆盖声码器依赖。"""
    from inference.native import read_inference_checkpoint
    from modules.vocoders.pc_nsf import PCNSFHiFiGAN
    from utils.audio import AudioSpec

    output = project_path(output_dir, output=True)
    if output.exists() or output == PROJECT_ROOT:
        raise FileExistsError('独立声码器输出必须是项目内尚不存在的目录')
    payload = read_inference_checkpoint(checkpoint_path)
    config = payload['resolved_config']
    if config.task != 'acoustic' or config.model.source_filter_revision != 2:
        raise ValueError('当前独立声码器只接受声门revision2的Acoustic契约')
    checkpoint = _source_checkpoint(payload)
    with torch.random.fork_rng(devices=[]):
        vocoder = PCNSFHiFiGAN(checkpoint, AudioSpec(**config.audio), device='cpu')
        wrapped = _VocoderGraph(vocoder.generator).eval()
        source = SourceFilter(config.audio['sample_rate'], config.audio['hop_size'], revision=2)
        graph = VocoderGraph(wrapped, source).eval()
    examples = []
    for batch, frames in ((1, 41), (2, 67), (4, 29), (1, 1)):
        rng = torch.Generator().manual_seed(1000 + frames)
        mask = torch.arange(frames)[None] < (frames - torch.arange(batch) * min(3, frames // 2))[:, None]
        voiced = mask & ((torch.arange(frames)[None] % 5) != 1)
        values = {'mel': torch.randn(batch, frames, config.audio['num_mels'], generator=rng) * .2 - 3.,
                  'f0': torch.where(voiced, torch.full((batch, frames), 233.), 0.),
                  'voiced': voiced, 'frame_mask': mask,
                  'source_filter': torch.randn(batch, frames, 8, generator=rng) * .4}
        if wrapped.has_noise:
            values['vocoder_noise'] = torch.zeros(batch, vocoder.generator.conv_pre.out_channels, frames)
        examples.append(values)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name('.' + output.name + '.' + uuid4().hex + '.staging')
    stage.mkdir()
    try:
        _export_graph(graph, stage / 'model.onnx', examples[0], graph.output_names,
                      vocoder=True, external_weights=False)
        validation = _verify_graph(graph, stage / 'model.onnx', examples, graph.output_names)
        notices = {name: checkpoint.with_name(name).read_bytes()
                   for name in ('NOTICE.txt', 'NOTICE.zh-CN.txt')}
        (stage / 'LICENSE').write_bytes(vocoder_license_bytes(notices))
        manifest = {'schema_version': 2, 'format': 'onnx', 'model_version': '2',
                    'task': 'vocoder', 'interface': 'chaosinger.v2.onnx.vocoder.v1',
                    'model': 'model.onnx', 'audio': dict(config.audio), 'opset': OPSET,
                    'inputs': list(graph.input_names), 'outputs': ['waveform'],
                    'source_filter_revision': 2, 'source_phase_clock': 'pcnsf_internal_linear_f0_v1',
                    'input_contract': {'mel': 'float32_B_T_M_natural_log', 'f0': 'float32_B_T_Hz',
                        'voiced': 'bool_B_T', 'frame_mask': 'bool_B_T',
                        'source_filter': 'float32_B_T_8_predicted_excitation_parameters'},
                    'validation': validation,
                    'files': {p.name: sha256_file(p) for p in stage.iterdir() if p.is_file()}}
        write_voicebank_config(stage, manifest)
        verify_voicebank_config(stage, manifest)
        (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2,
            allow_nan=False) + '\n', encoding='utf-8')
        os.replace(stage, output)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def export_acoustic_with_vocoder(checkpoint_path, output_dir, vocoder_dir, **options):
    """先在独占暂存根完成两图，再发布同级aco/vocoder；不触碰已有模型目录。"""
    from deployment.onnx import export_onnx

    acoustic = project_path(output_dir, output=True)
    vocoder = project_path(vocoder_dir, output=True)
    if acoustic.parent != vocoder.parent or acoustic == vocoder:
        raise ValueError('aco与vocoder必须是同一产品根目录下的两个不同目录')
    if acoustic.exists() or vocoder.exists():
        raise FileExistsError('独立声码器联合导出不覆盖已有aco或vocoder')
    acoustic.parent.mkdir(parents=True, exist_ok=True)
    stage = acoustic.parent / ('.separate_vocoder_' + uuid4().hex + '.staging')
    stage.mkdir()
    a_stage, v_stage = stage / 'aco', stage / 'vocoder'
    try:
        v_manifest = export_vocoder(checkpoint_path, v_stage.relative_to(PROJECT_ROOT).as_posix())
        a_manifest = export_onnx(checkpoint_path, a_stage.relative_to(PROJECT_ROOT).as_posix(),
                                 expose_source_filter=True, **options)
        a_manifest['vocoder'] = {
            'directory': '../' + vocoder.name,
            'manifest_sha256': sha256_file(v_stage / 'manifest.json')}
        write_voicebank_config(a_stage, a_manifest)
        verify_voicebank_config(a_stage, a_manifest)
        (a_stage / 'manifest.json').write_text(json.dumps(a_manifest, ensure_ascii=False, indent=2,
            allow_nan=False) + '\n', encoding='utf-8')
        os.replace(v_stage, vocoder)
        try:
            os.replace(a_stage, acoustic)
        except BaseException:
            # 第二个目录发布失败时撤回本调用刚创建的声码器，不留下半套成品。
            os.replace(vocoder, v_stage)
            raise
        return {'acoustic': a_manifest, 'vocoder': v_manifest}
    finally:
        if stage.exists():
            shutil.rmtree(stage)
