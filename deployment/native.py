"""原生部署包导出与完整性校验；不把固定长度 trace 冒充动态模型导出。"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any
import uuid
import torch

from basics.config import PROJECT_ROOT, project_path
from basics.controls import CONTROL_SEMANTICS, registry_hash, registration_control, registration_revision
from utils.checkpoint import stable_hash


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_bundle(checkpoint: Path) -> dict[str, Any] | None:
    file = checkpoint.parent / 'bundle.json'
    if not file.is_file():
        return None
    manifest = json.loads(file.read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 2 or manifest.get('registry_hash') != registry_hash(registration_revision(manifest.get('registration_control'))):
        raise ValueError('部署包格式/声乐参数契约无效')
    files = manifest.get('files')
    if not isinstance(files, dict) or checkpoint.name not in files:
        raise ValueError('部署包没有包含待加载的 checkpoint 摘要')
    if manifest.get('vocoder') is not None and manifest['vocoder'] not in files:
        raise ValueError('部署包声码器必须包含在完整性清单中')
    for name, expected in files.items():
        relative = Path(name)
        target = (file.parent / relative).resolve()
        if relative.is_absolute() or relative.drive or not target.is_relative_to(file.parent.resolve()):
            raise ValueError('部署包文件清单包含越界路径')
        if not target.is_file() or sha256_file(target) != expected:
            raise ValueError(f'部署包完整性检查失败：{name}')
    return manifest


def export_bundle(checkpoint_path: str, output_dir: str, include_vocoder: bool = False) -> dict[str, Any]:
    from inference.native import read_inference_checkpoint
    payload = read_inference_checkpoint(checkpoint_path)
    if payload['resolved_config'].task != 'unified':
        raise ValueError('独立 Acoustic/Variance 请使用 ONNX 导出')
    source = project_path(payload['resolved_path'])
    output = project_path(output_dir, output=True)
    if output == PROJECT_ROOT or output.exists():
        raise FileExistsError('部署输出必须是尚不存在的项目内目录，避免覆盖已验收产物')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name(f'.{output.name}.{uuid.uuid4().hex}.staging')
    stage.mkdir()
    try:
        weights = payload.get('ema') or payload['model']
        compact = {'format_version': 1, 'kind': 'inference', 'step': payload['step'],
            'config': payload['resolved_config'].to_dict(), 'registry_hash': registry_hash(payload['resolved_config'].model.registration_control_revision),
            **{name: payload[name] for name in ('vocabulary', 'speakers', 'languages')},
            'model': {name: value.detach().cpu() for name, value in weights.items()}, 'ema': None,
            'metadata': {'source_checkpoint_sha256': sha256_file(source),
                         'control_semantics': CONTROL_SEMANTICS,
                         'registration_control': registration_control(),
                         'registry_hash': registry_hash(),
                         'config_hash': stable_hash(payload['resolved_config'].to_dict())}}
        with (stage / 'model.pt').open('wb') as handle:
            torch.save(compact, handle)
            handle.flush()
            os.fsync(handle.fileno())
        # 对精简模型实际 strict 加载，不能只检查 ZIP 文件是否可打开。
        from modules.neural.model import NeuralSinger
        cpu_model = NeuralSinger(payload['resolved_config'], len(payload['vocabulary']), len(payload['speakers']), len(payload['languages']))
        reread = torch.load(stage / 'model.pt', map_location='cpu', weights_only=True)
        cpu_model.load_state_dict(reread['model'], strict=True)
        for value in reread['model'].values():
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError('精简模型含非有限权重')
        vocoder_file = None
        if include_vocoder:
            existing_bundle = verify_bundle(source)
            source_vocoder = ((source.parent / existing_bundle['vocoder']).resolve()
                              if existing_bundle and existing_bundle.get('vocoder')
                              else project_path(payload['resolved_config'].vocoder_checkpoint))
            if not source_vocoder.is_file():
                raise FileNotFoundError('找不到待随包发布的 PC-NSF 权重')
            vocoder = stage / 'vocoder'
            vocoder.mkdir()
            shutil.copy2(source_vocoder, vocoder / 'model.ckpt')
            shutil.copy2(source_vocoder.with_name('config.json'), vocoder / 'config.json')
            for name in ('NOTICE.txt', 'NOTICE.zh-CN.txt', 'STATEMENTS.txt'):
                path = source_vocoder.with_name(name)
                if path.is_file():
                    shutil.copy2(path, vocoder / name)
            vocoder_file = 'vocoder/model.ckpt'
        manifest = {'schema_version': 2, 'interface': 'Python: inference.native.Singer',
            'registry_hash': registry_hash(payload['resolved_config'].model.registration_control_revision),
            'registration_control': registration_control(payload['resolved_config'].model.registration_control_revision),
            'training_step': payload['step'],
            'audio': payload['resolved_config'].audio, 'vocoder': vocoder_file,
            'requires_project_source': True, 'requires_python': '3.15',
            'files': {p.relative_to(stage).as_posix(): sha256_file(p) for p in stage.rglob('*') if p.is_file()}}
        (stage / 'bundle.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        verify_bundle(stage / 'model.pt')
        os.replace(stage, output)
        return manifest
    finally:
        # stage 由当前调用独占，且必须是项目内同一父目录中的随机后缀目录。
        if stage.exists():
            if not stage.resolve().is_relative_to(PROJECT_ROOT) or stage.parent != output.parent or not stage.name.endswith('.staging'):
                raise RuntimeError('临时部署目录安全检查失败，拒绝递归清理')
            shutil.rmtree(stage)
