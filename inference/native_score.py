"""乐谱到神经发声边界条件；音素与音符可以跨边界，延音不重复发辅音。"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any
import numpy as np
import torch

from basics.config import Config, project_path
from basics.controls import encode_overrides


@dataclass
class ScorePlan:
    batch: dict[str, torch.Tensor]
    overrides: dict[str, torch.Tensor]
    samples: int
    metadata: dict[str, Any]


def validate_score(score: Any) -> dict[str, Any]:
    """文件入口与 Python API 使用同一严格契约，避免直接传 dict 时忽略错误字段。"""
    if not isinstance(score, dict) or type(score.get('schema_version')) is not int or score['schema_version'] != 2:
        raise ValueError('乐谱需要 schema_version: 2；请参考 samples/example_score.json')
    allowed = {'schema_version', 'speaker', 'language', 'notes', 'controls', 'title'}
    if set(score) - allowed:
        raise ValueError(f'乐谱出现未知字段：{sorted(set(score) - allowed)}')
    if not isinstance(score.get('controls', {}), dict):
        raise ValueError('controls 必须为具名声乐参数字典')
    if not isinstance(score.get('speaker'), str) or not isinstance(score.get('language'), str):
        raise ValueError('speaker 和 language 必须为固定映射表中的字符串名称')
    return score


def load_score(path: str) -> dict[str, Any]:
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'乐谱 JSON 存在重复字段：{key}')
            result[key] = value
        return result
    with project_path(path).open(encoding='utf-8-sig') as handle:
        score = json.load(handle, object_pairs_hook=unique_object)
    return validate_score(score)


def _report_controls(value):
    """仅用于审计JSON：自动NaN写为null，绝不把null再送回图内当强度。"""
    if isinstance(value, dict):
        return {key: _report_controls(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_report_controls(item) for item in value]
    if type(value) is float and math.isnan(value):
        return None
    return value


def plan_score(score: dict[str, Any], model, config: Config, vocabulary: dict[str, int],
               speakers: dict[str, int], languages: dict[str, int], device: torch.device, *,
               registration_control_revision: int | None = None) -> ScorePlan:
    validate_score(score)
    if registration_control_revision is None:
        registration_control_revision = config.model.registration_control_revision
    speaker, language = score.get('speaker'), score.get('language')
    if speaker not in speakers:
        raise ValueError(f'未知歌手 {speaker!r}；可选：{sorted(speakers)}')
    if language not in languages:
        raise ValueError(f'未知语言 {language!r}；可选：{sorted(languages)}')
    notes = score.get('notes')
    if not isinstance(notes, list) or not notes:
        raise ValueError('乐谱必须至少有一个音符')
    phones: list[str] = []
    token_notes: list[float] = []
    token_rests: list[bool] = []
    events: list[dict[str, Any]] = []
    elapsed = 0.
    for i, note in enumerate(notes):
        if not isinstance(note, dict) or set(note) - {'midi', 'duration', 'phonemes', 'phone_durations', 'tie'}:
            raise ValueError(f'第 {i + 1} 个音符字段无效')
        if isinstance(note.get('duration'), bool) or type(note.get('tie', False)) is not bool:
            raise ValueError('duration 必须为秒数，tie 必须为布尔值')
        duration = float(note.get('duration', 0))
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f'第 {i + 1} 个音符时长必须为正秒数')
        pitch = note.get('midi')
        rest = pitch is None
        if not rest and (isinstance(pitch, bool) or not isinstance(pitch, (int, float)) or not math.isfinite(pitch) or not 0 <= pitch <= 127):
            raise ValueError('midi 必须在 [0,127] 内；休止使用 null')
        tie = bool(note.get('tie', False))
        if tie:
            if rest or not phones or token_rests[-1] or note.get('phonemes') or 'phone_durations' in note:
                raise ValueError('延音必须延续前一个有声音素，不能同时创建新音素/时长')
            indices = [len(phones) - 1]
            weights = None
        else:
            sequence = note.get('phonemes', ['SP'] if rest else None)
            if not isinstance(sequence, list) or not sequence or any(not isinstance(p, str) or not p or p.strip() != p for p in sequence):
                raise ValueError(f'第 {i + 1} 个有声音符需要显式 phonemes，延音使用 tie:true')
            if rest and sequence != ['SP']:
                raise ValueError('休止音符的 phonemes 只能是 ["SP"]')
            indices = list(range(len(phones), len(phones) + len(sequence)))
            phones.extend(sequence)
            token_notes.extend([0. if rest else float(pitch)] * len(sequence))
            token_rests.extend([rest] * len(sequence))
            weights = note.get('phone_durations')
            if weights is not None:
                weights = np.asarray(weights, dtype=np.float64)
                if weights.shape != (len(sequence),) or not np.isfinite(weights).all() or (weights < 0).any() or abs(float(weights.sum()) - duration) > 1e-5:
                    raise ValueError('phone_durations 必须与音素等长、非负且和为对应音符秒数')
        events.append({'start': elapsed, 'end': elapsed + duration, 'pitch': 0. if rest else float(pitch),
                       'rest': rest, 'indices': indices, 'weights': weights, 'tie': tie})
        elapsed += duration
    max_seconds = float(config.data['max_phrase_seconds'])
    if elapsed > max_seconds + 1e-6:
        raise ValueError(f'当前入口一次处理最长 {max_seconds:g} 秒乐句；请按音乐乐句拆分，不能静默截断 {elapsed:g} 秒')
    keys = [f'{language}:{p}' for p in phones]
    unknown = sorted({key for key in keys if key not in vocabulary})
    if unknown:
        raise ValueError(f'词表没有这些音素，拒绝静默改成 UNK：{unknown}')
    tokens = torch.tensor([[vocabulary[key] for key in keys]], device=device, dtype=torch.long)
    speaker_id = torch.tensor([speakers[speaker]], device=device, dtype=torch.long)
    language_id = torch.tensor([languages[language]], device=device, dtype=torch.long)
    with torch.inference_mode():
        predicted = model.predict_durations(tokens, speaker_id, language_id,
                     torch.tensor([token_notes], device=device), torch.tensor([token_rests], device=device)).squeeze(0).float().cpu().numpy()
    sample_rate, hop = config.audio['sample_rate'], config.audio['hop_size']
    samples = round(elapsed * sample_rate)
    frames = math.ceil(samples / hop)
    if frames < 1:
        raise ValueError('乐谱短于一个可生成采样')
    mapping = np.zeros(frames, np.int64)
    midi = np.zeros(frames, np.float32)
    rest_mask = np.ones(frames, bool)
    note_phase = np.zeros(frames, np.float32)
    note_duration = np.zeros(frames, np.float32)
    token_durations = np.zeros(len(phones), np.int64)
    token_begin = np.full(len(phones), np.nan, np.float64)
    token_end = np.full(len(phones), np.nan, np.float64)
    frame_times = np.arange(frames, dtype=np.float64) * hop / sample_rate
    zero_events = []
    start = 0
    for i, event in enumerate(events):
        # 与训练共用 start <= frame_time < end，不能用 round() 给亚帧事件造出发声。
        end = int(np.searchsorted(frame_times, event['end'], side='left'))
        count = end - start
        if count == 0:
            zero_events.append(i)
        weights = event['weights'] if event['weights'] is not None else predicted[event['indices']]
        weights = np.asarray(weights, dtype=np.float64)
        if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError('音素时长模型输出了无效分配比例')
        boundaries = event['start'] + np.cumsum(weights / weights.sum()) * (event['end'] - event['start'])
        boundaries[-1] = event['end']
        cursor = start
        phone_start = event['start']
        for index, phone_end in zip(event['indices'], boundaries, strict=True):
            phone_stop = int(np.searchsorted(frame_times, phone_end, side='left'))
            length = phone_stop - cursor
            mapping[cursor:phone_stop] = index + 1
            token_durations[index] += length
            if not event['tie']:
                token_begin[index] = phone_start
            token_end[index] = phone_end
            phone_start, cursor = phone_end, phone_stop
        times = frame_times[start:end]
        midi[start:end], rest_mask[start:end] = event['pitch'], event['rest']
        note_phase[start:end] = np.clip((times - event['start']) / (event['end'] - event['start']), 0, 1)
        note_duration[start:end] = event['end'] - event['start']
        start = end
    if (mapping == 0).any():
        raise RuntimeError('乐谱帧未被音素覆盖，拒绝补造发声')
    phone_phase = np.zeros(frames, np.float32)
    for i in range(len(phones)):
        positions = np.flatnonzero(mapping == i + 1)
        if len(positions):
            phone_phase[positions] = np.clip((frame_times[positions] - token_begin[i]) /
                                              max(1e-12, token_end[i] - token_begin[i]), 0, 1)
    arrays = {'mel2ph': mapping, 'note_midi': midi, 'note_rest': rest_mask, 'note_phase': note_phase,
              'phone_phase': phone_phase, 'note_duration': note_duration, 'frame_mask': np.ones(frames, bool),
              'token_durations': token_durations, 'token_mask': np.ones(len(phones), bool)}
    batch = {key: torch.from_numpy(value).unsqueeze(0).to(device) for key, value in arrays.items()}
    batch.update(tokens=tokens, speaker_id=speaker_id, language_id=language_id)
    encoded = encode_overrides(score.get('controls'), frames, hop / sample_rate,
                               registration_control_revision=registration_control_revision)
    overrides = {key: torch.from_numpy(value).unsqueeze(0).to(device) for key, value in encoded.items()}
    return ScorePlan(batch, overrides, samples, {'duration_seconds': elapsed, 'frames': frames,
        'phonemes': phones, 'zero_frame_note_events': zero_events, 'time_origin': 'frame_start',
        'note_pitch_unit': 'MIDI_semitones', 'controls_requested': _report_controls(score.get('controls', {}))})
