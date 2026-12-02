"""对已经封口的分析数据执行只读的生产兼容性核验。"""
from __future__ import annotations

from contextlib import closing
from pathlib import Path

from basics.config import PROJECT_ROOT, Config, project_path
from preprocessing import articulation_store
from preprocessing.prepare_analysis import (PeriodicityReader, _audit, _base_snapshot,
                                            _check_snapshot, _identity, _load_recordings, _meta)
from training.split_data import inspect_analysis


def check_analysis(config: Config, output_dir: str | Path) -> dict:
    """重算摘要和逐乐句检查，复用训练的验签路径；不加载分析图、不重新解码录音。"""
    base = project_path(output_dir, output=True)
    if base == PROJECT_ROOT or not base.is_dir():
        raise ValueError('请指定项目内已发布的完整二值化目录')
    path = base / config.analysis.filename
    identity = _identity(path)
    digests, states = _base_snapshot(base)
    with closing(PeriodicityReader(path)) as reader:
        binding = _meta(reader.db, 'binding')
        if not isinstance(binding, dict) or binding.get('base') != digests:
            raise ValueError('分析与现有基础二值化的七个文件摘要不同，请核对快照来源')
        records, splits = _load_recordings(base, config)
        completion = _audit(reader.db, records, splits)
        if completion != reader.completion:
            raise ValueError('既有分析的完成记录与逐句读回不一致')
        articulation_binding = _meta(reader.db, 'articulation_binding')
        if reader.articulation is None or articulation_binding is None:
            raise ValueError('构音观察尚未封口，请先执行 --append-analysis')
        articulation = articulation_store.audit(reader.db, splits, frames_expected=completion['frames'])
        if articulation != reader.articulation:
            raise ValueError('构音观察的完成记录与逐句读回不一致')

    # 与训练共用图和策略验签，覆盖同名 ONNX 或元数据已被替换的情况。
    training_view = {'containers': {'features.data': digests['features.data']}, 'splits': {
        split: {'records': count, 'manifest_sha256': digests[f'{split}.jsonl']['sha256']}
        for split, count in completion['phrases'].items()
    }}
    analysis = inspect_analysis(config, base, training_view, include_articulation=True)
    _check_snapshot(base, states)
    if _identity(path) != identity:
        raise ValueError('分析在检查期间变化，请重试')
    return {'status': 'verified', 'mode': 'read_only', 'path': path.relative_to(PROJECT_ROOT).as_posix(),
            'base': digests, 'analysis': analysis, 'graphs': binding['graphs'],
            # 历史周期性凭据供旧断点兼容，另报当前容器，避免把旧字节数当作现文件大小。
            'analysis_container': {'bytes': identity[2],
                                   'sha256': analysis['articulation']['container_sha256']},
            'observations': {'scores': binding['voice_fields'], 'acoustic': binding['acoustic_fields'],
                             'masks': binding['mask_fields'], 'articulation': articulation_binding['channels']},
            'completion': completion, 'articulation': articulation}
