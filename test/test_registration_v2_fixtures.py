"""revision2专用合成夹具；不读取正式数据或模型，不实现旧产品兼容。"""
from __future__ import annotations

import torch
from basics.config import Config,config_from_dict,project_path
from basics.controls import registration_control,registry_hash
from utils.checkpoint import stable_hash

def tiny_config() -> Config:
    values = Config().to_dict()
    values['model'].update(hidden_size=32, num_heads=2, encoder_layers=1, state_layers=1,
        phonator_layers=1, flow_layers=1, ffn_multiplier=2, kernel_size=3, dropout=0., flow_steps=2)
    values['training'].update(device='cpu', precision='fp32')
    values['loss'].update(flow_start_step=0, flow_warmup_steps=1)
    return config_from_dict(values)

def synthetic_batch() -> dict[str, torch.Tensor]:
    batch_size, frames, phones = 2, 24, 4
    valid = torch.arange(frames)[None, :] < torch.tensor([24, 17])[:, None]
    mapping = torch.arange(frames)[None, :].expand(batch_size, -1) // 6 + 1
    mapping = torch.where(valid, mapping, 0)
    batch = {
        'tokens': torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]]),
        'token_mask': torch.ones(batch_size, phones, dtype=torch.bool),
        'token_durations': torch.stack([(mapping == i).sum(-1) for i in range(1, phones + 1)], -1),
        'speaker_id': torch.tensor([0, 1]), 'language_id': torch.tensor([0, 1]),
        'mel2ph': mapping, 'frame_mask': valid,
        'note_midi': torch.full((batch_size, frames), 69.),
        'note_rest': torch.zeros(batch_size, frames, dtype=torch.bool),
        'note_phase': torch.linspace(0, 1, frames)[None].expand(batch_size, -1),
        'phone_phase': (torch.arange(frames) % 6 / 6.)[None].expand(batch_size, -1),
        'note_duration': torch.ones(batch_size, frames),
        'mel': -5 + torch.randn(batch_size, frames, 128) * .2,
        'f0': torch.full((batch_size, frames), 440.) * valid,
        'voiced': valid.clone(),
    }
    return batch

def write_checkpoint(root, model, *, step=1):
    """仅测试的严格推理载荷；刻意放入私密字符串，检查发布白名单。"""
    path = root / 'private_checkpoint.pt'
    payload = {'format_version': 1, 'kind': 'inference', 'step': step,
        'registry_hash': registry_hash(), 'config': model.config.to_dict(),
        'vocabulary': {'<pad>': 0, 'ja:k': 1, 'ja:a': 2, 'ja:SP': 3, 'zh:b': 4, 'zh:a': 5},
        'languages': {'ja': 0, 'zh': 1},
        'speakers': {'INTERNAL_DATASET_SENTINEL_ALPHA': 0, 'INTERNAL_DATASET_SENTINEL_BETA': 1},
        'metadata': {'provenance': 'SECRET_INTERNAL_PATH/manifests/raw.csv', 'samples': ['SECRET_SAMPLE_001'],
            'registration_control': registration_control(), 'registry_hash': registry_hash(),
            'config_hash': stable_hash(model.config.to_dict())},
        'model': model.state_dict(), 'ema': None}
    torch.save(payload, path)
    return path.relative_to(project_path('.')).as_posix()
