"""可恢复的单卡/多卡训练、独立后验/先验验证与在线执行资源调整。

此模块没有导入时训练副作用。只有 run_training(..., dry_run=False) 才创建优化器并更新参数。
数据和模型模块延迟导入，便于多个开发者同时落实既定接口。
"""
from __future__ import annotations

from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
import json
import math
import os
import platform
import random
import sys
import traceback
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from basics.config import Config, PROJECT_ROOT, config_from_dict
from basics.controls import CONTROL_SEMANTICS, registry, registry_hash, feature_registry_hash, registration_control
from basics.masking import supervision_mask, acoustic_supervision_mask
from training.distributed import DistributedContext, RankBatchSampler
from training.batch_transport import HostBatch, transfer_batch
from utils.progress import Progress, write_message
from utils.shared_features import base_feature_identity
from utils.checkpoint import (FORMAT_VERSION, CheckpointError, CheckpointManager,
                              capture_rng_state, contained_path, cpu_tree, file_sha256,
                              preserve_rng_state, read_checkpoint, restore_rng_state, stable_hash)

# 明确列举先验允许读取的内容/身份输入；目标音频、标签及其 mask 不得意外透传。
PRIOR_INPUT_KEYS = frozenset({
    "tokens", "token_mask", "token_durations", "mel2ph", "frame_mask",
    "speaker_id", "language_id", "note_midi", "note_rest", "note_phase",
    "phone_phase", "note_duration", "token_note_midi", "token_note_rest",
})


def _validate_config(config: Config) -> None:
    """补齐运行时约束，不改写共享配置文件或偷偷修正用户提供的数值。"""
    config_from_dict(config.to_dict())
    value = config.training
    integers = ("seed", "max_steps", "warmup_steps", "accumulate_grad_batches",
                "max_batch_frames", "max_batch_size", "num_workers", "validate_every",
                "save_every", "log_every", "keep_checkpoints")
    for name in integers:
        if type(getattr(value, name)) is not int:
            raise ValueError(f"training.{name} 必须是整数")
    if not 0 <= value.seed < 2**63 or not 0 <= value.warmup_steps < value.max_steps:
        raise ValueError("seed 需要位于 [0, 2**63)，warmup_steps 需要位于 [0, max_steps)")
    for name in ("learning_rate", "min_learning_rate", "weight_decay", "grad_clip", "ema_decay"):
        number = getattr(value, name)
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
            raise ValueError(f"training.{name} 必须是有限数")
    if value.weight_decay < 0 or value.grad_clip <= 0:
        raise ValueError("weight_decay 必须非负，grad_clip 必须严格大于零")
    for name in ("kl_warmup_steps", "flow_start_step", "flow_warmup_steps"):
        if type(getattr(config.loss, name)) is not int:
            raise ValueError(f"loss.{name} 必须是非负整数")
    contained_path(value.output_dir)
    contained_path(value.prepared_dir)
    if config.task == 'acoustic':
        teacher = value.variance_checkpoint
        if teacher is None and value.teacher_min_ratio < 1.:
            # 默认日程需要上游预测。缺失教师时拒绝启动，避免全程用实测条件却误以为已经过渡。
            raise ValueError('Acoustic 教师强制日程需要 training.variance_checkpoint；'
                             '纯录音条件诊断请显式设置 training.teacher_min_ratio=1')
        if teacher is not None and not contained_path(teacher).is_file():
            raise FileNotFoundError(f'冻结 Variance 检查点不存在：{teacher}')


def _json_unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON 存在重复键：{key}")
        result[key] = value
    return result


def _read_table(path: Path, name: str) -> dict[str, int]:
    with path.open(encoding="utf-8-sig") as handle:
        table = json.load(handle, object_pairs_hook=_json_unique)
    minimum = 2 if name == "vocabulary" else 1
    if (not isinstance(table, dict) or len(table) < minimum
            or any(not isinstance(symbol, str) or not symbol or type(index) is not int
                   for symbol, index in table.items())
            or sorted(table.values()) != list(range(len(table)))):
        raise ValueError(f"{name} 必须是连续从 0 开始的 {{symbol:id}} 映射，且条目数至少为 {minimum}")
    return table


def _mapping_paths(config: Config) -> dict[str, Path]:
    base = contained_path(config.training.prepared_dir)
    return {"vocabulary": base / "vocabulary.json", "speakers": base / "speakers.json",
            "languages": base / "languages.json"}


def _relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def _empty_coverage() -> dict[str, Any]:
    return {"frames": 0, "aligned_frames": 0, "score_conflict_frames": 0, "total_frames": 0, "records": 0}


def _scan_feature(path: Path, record: dict[str, Any], config: Config,
                  tables: dict[str, dict[str, int]], coverage: dict[str, Any], *, store=None) -> int:
    """读取真实数组并统计 mask；集中条目和旧迁移输入使用相同数值校验。"""
    from training.data import validate_feature_arrays, open_feature_arrays
    with open_feature_arrays(record, store=store) as values:
        frames, _ = validate_feature_arrays(values, expected_frames=record.get('num_frames'),
                                            expected_mels=config.audio['num_mels'])
        mel = values['mel']
        frame_mask = values["frame_mask"]
        if frame_mask.dtype != np.dtype("bool") or frame_mask.shape != (frames,) or not frame_mask.any():
            raise ValueError(f"{record['uid']} 的 frame_mask 必须是非空有效 bool [T]")
        if not np.isfinite(mel).all():
            raise ValueError(f"{record['uid']} 的 mel 包含非有限值")
        for name in ('note_rest', 'voiced'):
            if values[name].dtype != np.dtype('bool') or values[name].shape != (frames,):
                raise ValueError(f"{record['uid']} 的 {name} 必须是 bool [T]")
        effective = supervision_mask(values)
        if not acoustic_supervision_mask(values).any():
            raise ValueError(f"{record['uid']} 没有声学重建有效帧")
        # 兼容 worker 的常见元数据命名，但绝不信任错误的长度提示。
        metadata = record.get("metadata", {})
        hints = [record.get(key) for key in ("frames", "num_frames", "frame_lengths")]
        if isinstance(metadata, dict):
            hints.extend(metadata.get(key) for key in ("frames", "num_frames", "frame_lengths"))
        for hint in hints:
            if hint is None:
                continue
            if isinstance(hint, list) and len(hint) == 1:
                hint = hint[0]
            if type(hint) is not int or hint != frames:
                raise ValueError(f"{record['uid']} 的帧数元数据与实际数组不一致：{hint!r} != {frames}")
        tokens = values["tokens"]
        if (tokens.ndim != 1 or len(tokens) == 0 or tokens.dtype.kind not in "iu"
                or (tokens <= 0).any() or (tokens >= len(tables["vocabulary"])).any()):
            raise ValueError(f"{record['uid']} 的有效 tokens 必须在 [1, vocab_size) 内")
        for field, table, key in (("speaker_id", "speakers", "singer"), ("language_id", "languages", "language")):
            if tables[table].get(record.get(key)) != int(values[field]):
                raise ValueError(f"{record['uid']} 的 {field} 与清单和固定身份表不一致")
        expected_tokens = np.asarray([tables['vocabulary'][f'{record["language"]}:{phone}']
                                      for phone in record['phones']], dtype=np.int64)
        if not np.array_equal(expected_tokens, tokens):
            raise ValueError(f"{record['uid']} 的音素编号与词表、清单不一致")
        coverage["frames"] += int(effective.sum())
        coverage["aligned_frames"] += int(frame_mask.sum())
        coverage["score_conflict_frames"] += int((frame_mask & ~effective).sum())
        coverage["total_frames"] += frames
        coverage["records"] += 1
        return frames


@dataclass
class PreparedInventory:
    """初始化时得到的不可变数据快照；恢复时重新读取实际文件并比较摘要。"""
    tables: dict[str, dict[str, int]]
    records: dict[str, list[dict[str, Any]]]
    lengths: dict[str, list[int]]
    metadata: dict[str, Any]


def _serial_manifest_preflight(manifest):
    """保留原 Acoustic 串行清单读取；数值检查仍在主进程原位置执行。"""
    with manifest.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                yield line_number, json.loads(line, object_pairs_hook=_json_unique), None


def inspect_prepared_data(config: Config, *, progress=None) -> PreparedInventory:
    paths = _mapping_paths(config)
    base = contained_path(config.training.prepared_dir)
    missing = [_relative(path) for path in [*paths.values(), base / "train.jsonl", base / "valid.jsonl"]
               if not path.is_file()]
    if missing:
        raise FileNotFoundError("训练需要已准备的数据，缺少：" + ", ".join(missing)
                                + "。本入口不会自动预处理；仅检查模型可使用 --dry-run")
    from training.data import FeatureStore
    tables = {name: _read_table(path, name) for name, path in paths.items()}
    tables_digest = stable_hash(tables)
    container_files = {}
    records, lengths, splits = {}, {}, {}
    all_uids: set[str] = set()
    group_sets = {}
    with FeatureStore() as feature_store:
        for split in ("train", "valid"):
            manifest = base / f"{split}.jsonl"
            manifest_digest = file_sha256(manifest)
            entries, sizes, features = [], [], []
            coverage = _empty_coverage()
            datasets: dict[str, int] = {}
            singers: dict[str, int] = {}
            groups: set[str] = set()
            if config.task == 'variance':
                from training.variance_preflight_io import iter_manifest_preflight
                scanned = iter_manifest_preflight(manifest, config, tables,
                    store=feature_store, container_files=container_files)
            else:
                scanned = _serial_manifest_preflight(manifest)
            with closing(scanned):
                for line_number, record, verified in scanned:
                    if (not isinstance(record, dict)
                            or any(not isinstance(record.get(key), str) or not record[key]
                                   for key in ("uid", "dataset", "singer", "group", "feature"))):
                        raise ValueError(f"{split}.jsonl:{line_number} 缺少 uid/dataset/singer/group/feature 字符串")
                    if "audio_spec" in record and record["audio_spec"] != config.audio:
                        raise ValueError(f"{record['uid']} 的 prepared audio_spec 与训练音频配置不一致")
                    if record.get("registry_hash") != feature_registry_hash():
                        raise ValueError(f"{record['uid']} 的 prepared 控制契约已变更，请迁移旧二值化数据")
                    if "table_fingerprint" in record and record["table_fingerprint"] != tables_digest:
                        raise ValueError(f"{record['uid']} 的 prepared 词表指纹与当前固定映射不一致")
                    uid = record["uid"]
                    if uid in all_uids:
                        raise ValueError(f"训练/验证数据出现重复 uid：{uid}")
                    all_uids.add(uid)
                    feature = feature_store.path(record)
                    indexed = feature_store.is_indexed(record)
                    if not feature.is_file():
                        raise FileNotFoundError(f"{uid} 的特征文件不存在：{record['feature']}")
                    before = feature.stat()
                    if indexed:
                        container_files.setdefault(feature, before)
                    if verified is None:
                        # Acoustic 保留原 FeatureStore 与原串行数值/SHA 检查路径。
                        frames = _scan_feature(feature, record, config, tables, coverage, store=feature_store)
                    else:
                        # VAR 工作进程执行的是同一个 _scan_feature，按原序合并整数分母。
                        frames, item_coverage = verified
                        for key in coverage:
                            coverage[key] += item_coverage[key]
                    digest = record['feature_sha256'] if indexed else file_sha256(feature)
                    after = feature.stat()
                    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
                            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
                        raise RuntimeError(f"读取期间特征文件被修改：{record['feature']}")
                    if frames > config.training.max_batch_frames:
                        raise ValueError(f"{uid} 有 {frames} 帧，超过 max_batch_frames={config.training.max_batch_frames}；"
                                         "请明确增大预算或在独立预处理阶段正确切句，runner 不会截断样本")
                    entries.append(record)
                    sizes.append(frames)
                    features.append({"uid": uid, "feature": _relative(feature),
                                     "dataset": record["dataset"], "singer": record["singer"],
                                     "group": record["group"], "language": record.get("language"),
                                     "sha256": digest, "bytes": record["feature_bytes"] if indexed else after.st_size,
                                     **({"feature_index": record["feature_index"],
                                         "feature_format": record["feature_format"]} if indexed else {}),
                                     "frames": frames})
                    datasets[record["dataset"]] = datasets.get(record["dataset"], 0) + 1
                    singers[record["singer"]] = singers.get(record["singer"], 0) + 1
                    groups.add(record["group"])
                    if progress is not None:
                        progress(record, frames)
            if manifest_digest != file_sha256(manifest):
                raise RuntimeError(f"读取期间 {split}.jsonl 被修改，拒绝建立不一致的数据快照")
            if not entries:
                raise ValueError(f"{split}.jsonl 为空；实际训练要求训练集和独立验证集都非空")
            records[split], lengths[split], group_sets[split] = entries, sizes, groups
            splits[split] = {"manifest": _relative(manifest), "manifest_sha256": manifest_digest,
                             "features": features, "records": len(entries), "groups": len(groups),
                             "datasets": datasets, "singers": singers, "supervision_coverage": coverage}
    overlap = group_sets["train"] & group_sets["valid"]
    if overlap:
        raise ValueError(f"训练/验证存在原歌曲 group 泄漏：{sorted(overlap)[:10]}")
    data = {"format_version": 1, "splits": splits}
    if container_files:
        # 基础数据身份仅含原特征区间。更新同文件的教师推断区间不影响 VAR 的恢复。
        # 每条数组自己的摘要已在 _scan_feature/read 中逐一完整验过。
        containers = {}
        for path, before in container_files.items():
            digest = base_feature_identity(path)
            after = path.stat()
            if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
                    after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
                raise RuntimeError(f"完整验收期间集中容器被修改：{_relative(path)}")
            containers[_relative(path)] = digest
        data.update(format_version=2, containers=containers)
    if config.task == 'variance' or (config.task == 'acoustic' and config.loss.waveform > 0.
                                     and config.training.acoustic_condition_mode != 'embedded'):
        from training.split_data import inspect_analysis
        data['analysis'] = inspect_analysis(config, base, data, include_articulation=(
            config.task == 'variance' and config.loss.articulation_direction > 0.))
    if config.task == 'acoustic' and config.loss.waveform > 0.:
        vocoder = contained_path(config.vocoder_checkpoint)
        if vocoder.is_dir():
            vocoder /= 'model.ckpt'
        data['training_vocoder'] = {name: file_sha256(path) for name, path in {
            'weights': vocoder, 'config': vocoder.with_name('config.json')}.items()}
    if config.training.variance_checkpoint is not None:
        teacher = contained_path(config.training.variance_checkpoint)
        if teacher.suffix.lower() == '.json':
            # latest 的字节也绑定；实际权重的摘要由只读 checkpoint 入口验证。
            data['variance_teacher_index_sha256'] = file_sha256(teacher)
        else:
            data['variance_teacher_weights_sha256'] = file_sha256(teacher)
    if config.task == 'acoustic' and config.training.acoustic_condition_mode in ('cached', 'embedded'):
        from training.acoustic_cache import inspect_training_cache
        data['acoustic_cache'] = inspect_training_cache(config, data, tables)
    if config.task == 'variance' and config.loss.variance_state_anchor > 0.:
        from training.variance_state_anchor import open_variance_state_anchor
        anchor = open_variance_state_anchor(config)
        try:
            evidence = anchor.metadata
            # 把冻结父、完整缓存及其索引写入恢复合同；换缓存必须显式迁移，
            # 不能仅凭路径相同把不同工作坐标送给已训练的ACO。
            data['variance_state_anchor'] = {
                'path': config.training.variance_state_anchor_path,
                'sha256': file_sha256(contained_path(config.training.variance_state_anchor_path)),
                'binding_sha256': evidence['binding_sha256'],
                'index_sha256': evidence['index_sha256'],
                'parent_sha256': evidence['parent_sha256'], 'records': evidence['count']}
        finally:
            anchor.close()
    data["fingerprint"] = stable_hash(data)
    metadata = {"config": config.to_dict(), "config_hash": stable_hash(config.to_dict()),
                "registration_control": registration_control(),
                "registry": registry(config.model.registration_control_revision),
                "registry_hash": registry_hash(config.model.registration_control_revision), "vocabularies": tables,
                "vocabulary_hashes": {name: stable_hash(table) for name, table in tables.items()},
                "data": data,
                "supervision_coverage": {split: splits[split]["supervision_coverage"] for split in ("train", "valid")},
                "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                            "numpy": str(np.__version__), "platform": sys.platform}}
    return PreparedInventory(tables, records, lengths, metadata)


class FrameBatchSampler:
    """按 padding 后的 B*max(T) 限制显存；预取不推进可恢复游标。"""

    def __init__(self, lengths: list[int], max_frames: int, max_size: int,
                 seed: int, *, shuffle: bool = True):
        if not lengths or any(type(size) is not int or not 0 < size <= max_frames for size in lengths):
            raise ValueError("帧预算 sampler 收到空数据或超预算样本")
        self.lengths = tuple(lengths)
        self.max_frames, self.max_size, self.seed = max_frames, max_size, seed
        self.shuffle = shuffle
        self.epoch, self.cursor, self.consumed_batches = 0, 0, 0
        self.order: list[int] = []
        self.batches: list[list[int]] = []
        self._plan()

    def _order_for_epoch(self, epoch: int) -> list[int]:
        order = list(range(len(self.lengths)))
        if self.shuffle:
            random.Random(self.seed + epoch).shuffle(order)
        return order

    def _plan(self) -> None:
        self.order = self._order_for_epoch(self.epoch)
        batches, batch, largest = [], [], 0
        for index in self.order:
            size = self.lengths[index]
            if batch and (len(batch) == self.max_size or max(largest, size) * (len(batch) + 1) > self.max_frames):
                batches.append(batch)
                batch, largest = [], 0
            batch.append(index)
            largest = max(largest, size)
        if batch:
            batches.append(batch)
        self.batches = batches

    def __iter__(self) -> Iterator[list[int]]:
        # 固定本次迭代的起点，DataLoader 预取若干 batch 也不会影响 commit。
        yield from self.batches[self.cursor:]

    def __len__(self) -> int:
        return len(self.batches) - self.cursor

    def commit(self) -> None:
        if self.cursor >= len(self.batches):
            raise RuntimeError("sampler 游标已经越界")
        self.cursor += 1
        self.consumed_batches += 1

    def next_epoch(self) -> None:
        if self.cursor != len(self.batches):
            raise RuntimeError("还有未消费批次，不能提前开始下一 epoch")
        self.epoch += 1
        self.cursor = 0
        self._plan()

    def state_dict(self) -> dict[str, Any]:
        return {"epoch": self.epoch, "cursor": self.cursor, "consumed_batches": self.consumed_batches,
                "order": list(self.order),
                "lengths_hash": stable_hash(self.lengths), "max_frames": self.max_frames,
                "max_size": self.max_size, "seed": self.seed, "shuffle": self.shuffle}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        settings = self.state_dict()
        for key in ("lengths_hash", "max_frames", "max_size", "seed", "shuffle"):
            if state.get(key) != settings[key]:
                raise CheckpointError(f"sampler 的 {key} 不匹配")
        if type(state.get("epoch")) is not int or state["epoch"] < 0:
            raise CheckpointError("sampler epoch 无效")
        self.epoch = state["epoch"]
        self._plan()
        if state.get("order") != self.order:
            raise CheckpointError("sampler 随机顺序与 seed/epoch 不一致")
        if type(state.get("cursor")) is not int or not 0 <= state["cursor"] <= len(self.batches):
            raise CheckpointError("sampler 批次游标无效")
        self.cursor = state["cursor"]
        consumed = state.get("consumed_batches")
        if (type(consumed) is not int or consumed < self.cursor
                or (self.epoch == 0 and consumed != self.cursor)):
            raise CheckpointError("sampler 总消费批次数无效")
        self.consumed_batches = consumed


class WarmupCosine:
    """兼容旧公开名称的调度器：旧余弦，或预热后的固定StepLR时钟。

    step表示成功完成的optimizer更新数；param_group.lr永远用于下一次更新。
    新StepLR不读取最终训练步数计算LR，也不以固定min_lr截断，长期趋近零。
    """

    def __init__(self, optimizer: torch.optim.Optimizer, config: Config):
        self.optimizer = optimizer
        value = config.training
        self.settings = {"base_lr": value.learning_rate, "min_lr": value.min_learning_rate,
                         "warmup_steps": value.warmup_steps, "max_steps": value.max_steps}
        if value.lr_scheduler == 'warmup_step':
            self.settings = {'kind': 'warmup_step', 'base_lr': value.learning_rate,
                             'warmup_steps': value.warmup_steps, 'max_steps': value.max_steps,
                             'decay_steps': value.lr_decay_steps, 'decay_gamma': value.lr_decay_gamma}
            if value.lr_slow_start_steps:
                self.settings.update(slow_start_steps=value.lr_slow_start_steps,
                                     slow_start_reference_steps=value.lr_slow_start_reference_steps)
        self.completed_steps = 0
        self._apply()

    def lr_for_update(self, update: int) -> float:
        value = self.settings
        if value.get('kind') == 'warmup_step':
            update = max(update, 1)
            warmup = value['warmup_steps']
            if warmup and update <= warmup:
                return value['base_lr'] * update / warmup
            decay_start, base_lr = warmup, value['base_lr']
            slow_start = value.get('slow_start_steps', 0)
            if slow_start:
                # 仅取固定100k参考余弦的早期平缓段，不读取训练终点。
                # 在20k实际值处接续StepLR；没有固定最低LR或终点重排。
                position = (min(update, slow_start) - warmup) / (value['slow_start_reference_steps'] - warmup)
                base_lr *= .5 * (1 + math.cos(math.pi * position))
                if update <= slow_start:
                    return base_lr
                decay_start = slow_start
            # 分界后的前decay_steps个完整更新使用接续值；该批更新提交后，
            # 下一次才切换倍率，与torch StepLR在optimizer.step后调度的约定一致。
            # 刻意不把update截到max_steps：该参数只控制训练何时停止。
            periods = max(0, update - decay_start - 1) // value['decay_steps']
            return base_lr * value['decay_gamma'] ** periods
        update = min(max(update, 1), value["max_steps"])
        extension = getattr(self, 'extension', None)
        if extension is not None:
            # 显式延长只接续未来日程，不按新终点反算并抬高已经衰减的学习率。
            if update > extension['at_step']:
                progress = (update - extension['at_step'] - 1) / max(1, value['max_steps'] - extension['at_step'] - 1)
                return value['min_lr'] + .5 * (extension['start_lr'] - value['min_lr']) * (1 + math.cos(math.pi * progress))
            value = extension['previous_settings']
        if value["warmup_steps"] and update <= value["warmup_steps"]:
            return value["base_lr"] * update / value["warmup_steps"]
        if value["warmup_steps"]:
            progress = (update - value["warmup_steps"]) / (value["max_steps"] - value["warmup_steps"])
        else:
            progress = (update - 1) / max(1, value["max_steps"] - 1)
        return value["min_lr"] + .5 * (value["base_lr"] - value["min_lr"]) * (1 + math.cos(math.pi * progress))

    def _apply(self) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = self.lr_for_update(self.completed_steps + 1)

    def step(self) -> None:
        if self.completed_steps >= self.settings["max_steps"]:
            raise RuntimeError("调度器超过 max_steps")
        self.completed_steps += 1
        self._apply()

    def state_dict(self) -> dict[str, Any]:
        result = {"settings": dict(self.settings), "completed_steps": self.completed_steps}
        if getattr(self, 'extension', None) is not None:
            from copy import deepcopy
            result['extension'] = deepcopy(self.extension)
        return result

    def extend_to(self, max_steps: int) -> None:
        """延长已恢复的日程；完整优化器、真实步数与下一步学习率均不重置。"""
        if (type(max_steps) is not int or max_steps <= self.settings['max_steps']
                or not self.settings['warmup_steps'] <= self.completed_steps <= self.settings['max_steps']
                or self.completed_steps <= 0 or getattr(self, 'extension', None) is not None):
            raise ValueError('延长需要已过warmup的完整原日程、新的更大终点，且不能重复迁移')
        if self.settings.get('kind') == 'warmup_step':
            # 固定衰减时钟本来就与终点无关；只移动停止边界，不创建接续段。
            self.settings = {**self.settings, 'max_steps': max_steps}
            self._apply()
            return
        self.extension = {'previous_settings': dict(self.settings), 'at_step': self.completed_steps,
                          'start_lr': self.lr_for_update(self.completed_steps + 1)}
        self.settings = {**self.settings, 'max_steps': max_steps}
        self._apply()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise CheckpointError("调度器状态必须为字典")
        settings = state.get('settings')
        # Python会把2000和2000.0视为相等；更新时钟必须保持真正的整数，
        # 防止损坏的断点用浮点步号通过等值比较后改变取整/衰减语义。
        integer_keys = ('warmup_steps', 'max_steps')
        if self.settings.get('kind') == 'warmup_step':
            integer_keys += ('decay_steps',)
            if 'slow_start_steps' in self.settings:
                integer_keys += ('slow_start_steps', 'slow_start_reference_steps')
            if 'extension' in state:
                raise CheckpointError('固定StepLR时钟不能含余弦扩训接续段')
        if (not isinstance(settings, dict) or settings != self.settings
                or any(type(settings.get(key)) is not int for key in integer_keys)):
            raise CheckpointError("学习率调度器配置不匹配")
        completed = state.get("completed_steps")
        if type(completed) is not int or not 0 <= completed <= self.settings["max_steps"]:
            raise CheckpointError("调度器步数无效")
        extension = state.get('extension')
        if extension is not None:
            if self.settings.get('kind') == 'warmup_step':
                raise CheckpointError('固定StepLR时钟不能含余弦扩训接续段')
            from copy import deepcopy
            from training.training_extension import validate_schedule_extension
            validate_schedule_extension(self.settings, extension, completed)
            self.extension = deepcopy(extension)
        else:
            self.extension = None
        expected = self.lr_for_update(completed + 1)
        if any(group["lr"] != expected for group in self.optimizer.param_groups):
            raise CheckpointError("优化器学习率与调度器步数不一致")
        self.completed_steps = completed
        self._apply()


class ModelEMA:
    """生成网络做 EMA；辅助观察头已有自己的教师 EMA，整段原样保存，证据不做均值。"""

    def __init__(self, model: nn.Module, decay: float):
        self.decay, self.updates = float(decay), 0
        self.shadow = ({name: value.detach().clone() for name, value in model.state_dict().items()}
                       if decay > 0 else None)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        if self.shadow is None:
            return
        groups: dict[tuple, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for name, value in model.state_dict().items():
            shadow = self.shadow[name]
            if torch.is_floating_point(shadow) or torch.is_complex(shadow):
                # 按真实设备和dtype分组，只把原来的逐张量lerp合并提交。
                # 不改变EMA系数、更新频率、权重精度或整数buffer的复制语义。
                key = (shadow.device, shadow.dtype, shadow.layout)
                targets, sources = groups.setdefault(key, ([], []))
                targets.append(shadow)
                sources.append(value.detach())
            else:
                shadow.copy_(value)
        for targets, sources in groups.values():
            torch._foreach_lerp_(targets, sources, 1 - self.decay)
        self.updates += 1

    def metadata(self) -> dict[str, Any]:
        return {"enabled": self.shadow is not None, "decay": self.decay, "updates": self.updates}

    def load(self, weights: dict[str, torch.Tensor] | None, state: dict[str, Any], model: nn.Module) -> None:
        if (state.get("enabled") != (self.shadow is not None) or state.get("decay") != self.decay
                or type(state.get("updates")) is not int or state["updates"] < 0):
            raise CheckpointError("EMA 配置或更新次数无效")
        if self.shadow is None:
            if weights is not None or state["updates"] != 0:
                raise CheckpointError("已禁用 EMA 却存在 EMA 权重或更新次数")
        else:
            _validate_weights(weights, model.state_dict(), "EMA")
            for name, target in self.shadow.items():
                target.copy_(weights[name].to(target))
        self.updates = state["updates"]

    @contextmanager
    def apply(self, model: nn.Module) -> Iterator[None]:
        if self.shadow is None:
            yield
            return
        # 备份放 CPU，验证期间不再复制一整份 GPU 模型。
        backup = cpu_tree(model.state_dict())
        try:
            model.load_state_dict(self.shadow, strict=True)
            yield
        finally:
            model.load_state_dict(backup, strict=True)


def _validate_weights(saved: Any, reference: dict[str, torch.Tensor], name: str) -> None:
    if not isinstance(saved, dict) or set(saved) != set(reference):
        raise CheckpointError(f"{name} 参数键不一致，拒绝 strict=False")
    for key, expected in reference.items():
        actual = saved[key]
        if (not isinstance(actual, torch.Tensor) or actual.shape != expected.shape
                or actual.dtype != expected.dtype or actual.layout != expected.layout):
            raise CheckpointError(f"{name}.{key} 的形状/类型不匹配")
        if (torch.is_floating_point(actual) or torch.is_complex(actual)) and not bool(torch.isfinite(actual).all()):
            raise CheckpointError(f"{name}.{key} 含非有限值")


def _new_model(config: Config, tables: dict[str, dict[str, int]]) -> nn.Module:
    from modules.neural.model import NeuralSinger
    if config.task == 'unified':
        model_type = NeuralSinger
    else:
        from modules.neural.split import AcousticSinger, VarianceSinger
        model_type = VarianceSinger if config.task == 'variance' else AcousticSinger
    return model_type(config, len(tables['vocabulary']), len(tables['speakers']), len(tables['languages'])).float()


def _new_optimizer(model: nn.Module, config: Config) -> torch.optim.Optimizer:
    # 项目自定义 Muon/AdamW 共用一个可恢复接口，不调用 torch.optim.Muon。
    from training.optimizers import build_optimizer
    return build_optimizer(model, config)


def _scaler(config: Config) -> torch.amp.GradScaler:
    # CPU 预检也按训练 precision 创建 CUDA scaler；不会执行任何 optimizer.step。
    enabled = config.training.precision == "fp16"
    return torch.amp.GradScaler("cuda", enabled=enabled)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_initialized():
        torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id: int) -> None:
    """顶层函数可被 Windows spawn pickle；worker 随机流不与模型随机流混用。"""
    seed = torch.initial_seed()
    random.seed(seed)
    np.random.seed(seed % 2**32)


def _device(config: Config) -> torch.device:
    name = config.training.device
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("training.device=cuda，但 CUDA 不可用；如需 CPU，请明确修改配置")
    if name == "cpu" and config.training.precision == "fp16":
        raise ValueError("此单卡 runner 的 fp16/GradScaler 路径要求 CUDA；CPU 请使用 fp32 或 bf16")
    if name == "cuda" and config.training.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前 CUDA 设备不支持 bf16，请明确选择 fp16 或 fp32")
    return torch.device(name, torch.cuda.current_device()) if name == 'cuda' else torch.device(name)


def _autocast(config: Config, device: torch.device):
    if config.training.precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if config.training.precision == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)


def _to_device(value: Any, device: torch.device) -> Any:
    # 内部CPU训练批通过显式协议只搬运张量，避免再次遍历纯JSON标注树。
    # 普通dict/列表继续旧递归，未知调用方的通用嵌套张量行为不改变。
    if isinstance(value, HostBatch):
        return transfer_batch(value, device)
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=device.type == "cuda")
    if isinstance(value, dict):
        # 长度只用于 Python 组批，不进入神经计算；留在 CPU，避免搬上去又同步读回。
        lengths = {'frame_lengths', 'token_lengths', 'lengths', 'num_frames'}
        result = {key: item if key in lengths else _to_device(item, device)
                  for key, item in value.items()}
        mask = value.get('frame_mask')
        if ('_cpu_frame_count' not in result and isinstance(mask, torch.Tensor)
                and mask.device.type == 'cpu'):
            result['_cpu_frame_count'] = int(mask.sum())
        return result
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    return value

class JsonlLogger:
    """逐行 UTF-8 中文日志；每次写入即 flush，禁止非法 JSON 数值。"""

    def __init__(self, directory: Path):
        import uuid
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"training_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:8]}.jsonl"
        self.handle = self.path.open("x", encoding="utf-8", newline="\n")

    def write(self, event: str, **values: Any) -> None:
        entry = {"time": datetime.now(timezone.utc).isoformat(), "event": event, **values}
        line = json.dumps(entry, ensure_ascii=False, allow_nan=False, sort_keys=True)
        self.handle.write(line + "\n")
        self.handle.flush()
        # 磁盘继续保存完整逐行 JSON；终端只呈现精简、可读的状态摘要，
        # 避免长 JSON 淹没 tqdm，且不污染 CLI 的 stdout JSON 通道。
        if event == '训练进度':
            metrics = values.get('objective_microbatch_means', {})
            fields = {key: metrics[key] for key in ('total', 'prior_mel', 'posterior_mel',
                      'prior_pitch', 'prior_voicing', 'duration', 'flow') if key in metrics}
            details = ', '.join(f'{key}={number:.5g}' for key, number in fields.items())
            write_message(f"[训练] step={values['step']} epoch={values['epoch'] + 1} "
                          f"lr(next)={values['learning_rate_next']:.5g} | {details}")
        elif event == '验证完成':
            metrics = values.get('objective_batch_means', {})
            details = ', '.join(f'{key}={number:.5g}' for key, number in metrics.items()
                                if key in ('total', 'prior_mel', 'posterior_mel', 'prior_pitch', 'prior_voicing'))
            write_message(f"[验证完成] step={values['step']} batches={values['batches']} | {details}")
        elif event in ('训练已启动', '训练结束', '断点已提交'):
            details = ' '.join(f'{key}={values[key]}' for key in
                ('pid', 'step', 'device', 'precision', 'resume', 'path', 'output_dir') if key in values)
            write_message(f'[{event}] {details}')
        else:
            write_message(f'[{event}] ' + json.dumps(values, ensure_ascii=False, allow_nan=False))

    def close(self) -> None:
        if not self.handle.closed:
            try:
                self.handle.flush()
            finally:
                self.handle.close()


class _RunLock:
    """操作系统文件锁阻止两个进程同时覆盖同一 run 的 latest；退出自动释放。"""

    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.handle = (directory / ".training.lock").open("a+b")
        try:
            self.handle.seek(0, os.SEEK_END)
            if self.handle.tell() == 0:
                self.handle.write(b"0")
                self.handle.flush()
            self.handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException as error:
            self.handle.close()
            if isinstance(error, OSError):
                raise RuntimeError(f"无法锁定 output_dir，可能被其它进程占用：{error}") from error
            raise

    def close(self) -> None:
        if not self.handle.closed:
            self.handle.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            finally:
                self.handle.close()


class _RouteMetrics:
    """直接累加有效元素分子/分母，避免短句与 padding 改变验证指标权重。"""

    def __init__(self):
        self.frames = self.mel_elements = self.target_voiced = self.joint_voiced = 0
        self.aligned_frames = self.score_conflict_frames = 0
        self.voicing_errors = self.false_negatives = 0
        self.note_unvoiced = self.note_false_positives = 0
        self.mel_error = self.pitch_error = self.target_voiced_pitch_error = 0.0
        self.target_voiced_pitch_frames = 0

    def add(self, prediction: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> None:
        frame = supervision_mask(batch)
        acoustic_frame = acoustic_supervision_mask(batch)
        self.aligned_frames += int(batch['frame_mask'].sum().item())
        self.score_conflict_frames += int((batch['frame_mask'] & ~frame).sum().item())
        mel, f0, voiced = (prediction[key] for key in ("mel", "f0", "voiced"))
        if (mel.shape != batch["mel"].shape or f0.shape != frame.shape
                or voiced.shape != frame.shape or voiced.dtype != torch.bool):
            raise ValueError("验证输出 mel/f0/voiced 不符合 batch 契约")
        if not bool(torch.isfinite(mel).all()) or not bool(torch.isfinite(f0).all()):
            raise FloatingPointError("验证输出 mel/f0 含非有限值")
        if bool(((f0 < 0) | (voiced & (f0 <= 0)) | (~voiced & (f0 != 0)))[frame].any()):
            raise ValueError("验证 F0 必须在有声帧大于零、清音帧等于零")
        target_voice = batch["voiced"]
        note = frame & ~batch['note_rest']
        pitched = note & target_voice
        silent = note & ~target_voice
        joint = pitched & voiced
        if bool((batch["f0"][pitched] <= 0).any()):
            raise ValueError("目标有声帧的 F0 必须大于零")
        self.frames += int(frame.sum().item())
        self.mel_elements += int(acoustic_frame.sum().item()) * mel.shape[-1]
        self.mel_error += float((mel.float() - batch["mel"].float()).abs()[acoustic_frame].double().sum().item())
        self.voicing_errors += int(((voiced != target_voice) & frame).sum().item())
        self.false_negatives += int((pitched & ~voiced).sum().item())
        self.note_unvoiced += int(silent.sum().item())
        self.note_false_positives += int((silent & voiced).sum().item())
        self.target_voiced += int(pitched.sum().item())
        self.joint_voiced += int(joint.sum().item())
        self.pitch_error += float((1200 * torch.log2(f0[joint].float() / batch["f0"][joint].float()))
                                  .abs().double().sum().item())
        # 独立于清浊门，全部目标有声帧均纳入音准；另留原双有声口径供对照。
        if 'pitch_cents' in prediction:
            expected = (1200 * torch.log2(batch['f0'][pitched].float() / 440.)
                        - (batch['note_midi'][pitched].float() - 69.) * 100.)
            cents = prediction['pitch_cents'][pitched].float()
            if not bool(torch.isfinite(cents).all()):
                raise FloatingPointError('验证清浊门前音高含非有限值')
            self.target_voiced_pitch_error += float((cents - expected).abs().double().sum().item())
            self.target_voiced_pitch_frames += cents.numel()

    def result(self) -> dict[str, Any]:
        if self.mel_elements == 0:
            raise ValueError("验证集没有声学有效帧")
        note_frames = self.target_voiced + self.note_unvoiced
        return {"frames": self.frames, "aligned_frames": self.aligned_frames,
                "score_conflict_frames": self.score_conflict_frames,
                "mel_l1": self.mel_error / self.mel_elements,
                "voicing_error_rate": self.voicing_errors / self.frames if self.frames else None,
                "target_voiced_frames": self.target_voiced, "joint_voiced_frames": self.joint_voiced,
                "pitch_cents_mae_both_voiced": self.pitch_error / self.joint_voiced if self.joint_voiced else None,
                "voiced_false_negative_rate": self.false_negatives / self.target_voiced if self.target_voiced else None,
                "note_voicing_frames": note_frames, "note_unvoiced_frames": self.note_unvoiced,
                "voicing_error_rate_note": ((self.false_negatives + self.note_false_positives) / note_frames
                                            if note_frames else None),
                "voicing_false_positive_rate_note": (self.note_false_positives / self.note_unvoiced
                                                     if self.note_unvoiced else None),
                "voicing_false_negative_rate_note": (self.false_negatives / self.target_voiced
                                                     if self.target_voiced else None),
                "pitch_cents_mae_target_voiced": (self.target_voiced_pitch_error / self.target_voiced_pitch_frames
                                                 if self.target_voiced_pitch_frames else None)}


def _metric_values(total: torch.Tensor, metrics: dict[str, torch.Tensor], *, backward: bool) -> dict[str, float]:
    if not isinstance(total, torch.Tensor) or total.ndim != 0:
        raise FloatingPointError('NativeObjective.total 必须是有限的标量 Tensor')
    if backward and not total.requires_grad:
        raise RuntimeError("NativeObjective.total 没有反向计算图")
    if not isinstance(metrics, dict):
        raise TypeError("NativeObjective.metrics 必须是 dict")
    for name, value in metrics.items():
        if (not isinstance(name, str) or not isinstance(value, torch.Tensor) or value.ndim != 0
                or value.requires_grad or value.grad_fn is not None):
            raise TypeError(f"metrics.{name} 必须是 detach 后的标量 Tensor")
    # 一次取回标量向量，避免逐loss .item() 让CPU每项都等待CUDA。
    # float64可精确容纳原fp32/fp16/bf16和当前整数计数，不改变loss或梯度。
    names = [*metrics, 'runner_total']
    tensors = [*metrics.values(), total.detach()]
    values = torch.stack([value.detach().to(device=total.device, dtype=torch.float64)
                          for value in tensors]).cpu().tolist()
    result = dict(zip(names, values, strict=True))
    for name, number in result.items():
        if not math.isfinite(number):
            raise FloatingPointError(f'metrics.{name} 出现非有限值')
    return result


def _validate_optimizer_state(saved: dict[str, Any], optimizer: torch.optim.Optimizer,
                              parameters: list[tuple[str, nn.Parameter]], step: int) -> None:
    """恢复前按实际 Muon/AdamW 路由核验每个状态槽，保持调用者载荷不变。"""
    from training.optimizers import validate_optimizer_state
    validate_optimizer_state(saved, optimizer, parameters, step)


def _validate_scaler(saved: dict[str, Any], scaler: torch.amp.GradScaler) -> None:
    if not scaler.is_enabled():
        if saved != {}:
            raise CheckpointError("已禁用 GradScaler，却存在非空 scaler 状态")
    else:
        if not isinstance(saved, dict) or set(saved) != {"scale", "growth_factor", "backoff_factor", "growth_interval", "_growth_tracker"}:
            raise CheckpointError("GradScaler 状态字段无效")
        for field in ("scale", "growth_factor", "backoff_factor"):
            if not isinstance(saved[field], (int, float)) or not math.isfinite(saved[field]):
                raise CheckpointError(f"GradScaler.{field} 无效")
        if (saved["scale"] <= 0 or saved["growth_factor"] <= 1 or not 0 < saved["backoff_factor"] < 1
                or type(saved["growth_interval"]) is not int or saved["growth_interval"] < 1
                or type(saved["_growth_tracker"]) is not int
                or not 0 <= saved["_growth_tracker"] < saved["growth_interval"]):
            raise CheckpointError("GradScaler 数值不在合法范围内")
    scaler.load_state_dict(saved)

class TrainingRunner:
    """一个 runner 对应一个输出目录和一个模型；不做分布式或隐式数据加工。"""

    def __init__(self, config: Config, prepared: PreparedInventory,
                 distributed: DistributedContext | None = None, *, loader_workers: int | None = None,
                 waveform_samples: int | None = None):
        self.config, self.prepared = config, prepared
        # 取数并发和检查点训练配置彼此独立。只有固定数量才跨轮复用进程。
        self.loader_workers = loader_workers
        # 与主训练配置分开的显式辅助估计策略；None表示从断点恢复，旧断点为全量。
        # 默认关闭。只有用户同意且质量对照通过后的新启动才传入非零数量。
        self.waveform_sample_size = waveform_samples
        self.waveform_sampling_state = None
        self.waveform_sampling_history = []
        self._pending_waveform_sampling = None
        self._fixed_train_loader: DataLoader | None = None
        self.distributed = distributed or DistributedContext(config)
        # 分块 VJP 目前只验收单卡一阶反向；不能静默绕过 DDP 梯度同步。
        if (self.distributed.active and
                (config.loss.flow_endpoint_full > 0. or config.loss.flow_endpoint_low > 0.)):
            raise ValueError('Flow终点VJP尚未验收DDP；请使用单进程单卡训练')
        self.manager = CheckpointManager(config.training.output_dir, config.training.keep_checkpoints,
                                         config.training.permanent_ckpt_start,
                                         config.training.permanent_ckpt_interval,
                                         use_runtime_retention=True)
        self.logger: JsonlLogger | None = None
        self.lock: _RunLock | None = None
        self.datasets: dict[str, Any] = {}
        self.iterators: list[Any] = []
        self.progress = {"step": 0, "microstep": 0, "seen_microbatches": 0,
                         "log_sums": {}, "log_count": 0}
        self.last_validation: dict[str, Any] | None = None
        self.last_batch: Any = None
        self.last_output: Any = None
        self.batch_context: dict[str, Any] = {}
        self.started = False
        self.safe_to_save = False
        self.last_saved_position: tuple[int, int, int] | None = None
        # 终端显示状态不保存到 checkpoint，也不改变恢复的计数或 RNG。
        self.console_progress: Progress | None = None
        self.last_metrics: dict[str, float] = {}
        self.tensorboard = None
        self.preview_vocoder = None
        self.training_vocoder = None
        self.variance_teacher = None
        self.exposure = {'records': 0, 'frames': 0, 'microbatches': 0}
        if self.config.model.speaker_base_revision == 1:
            # 进入检查点的成功消费账本；旧版本仍精确保留原三个字段。
            self.exposure.update(speaker_base_records=0, speaker_interpolation_records=0)
        self.input_wait_seconds = self.compute_seconds = 0.0
        self.maximum_batch_bytes = 0
        self.resource_telemetry: dict[str, Any] = {}
        self.checkpoint_rank_states = None
        self.resume_execution = None
        self.async_validator = None
        self.async_validation_jobs: dict[tuple[int, int, int], dict[str, Any]] = {}
        self.completed_validations: dict[tuple[int, int, int], dict[str, Any]] = {}

    def _initialize(self, *, resume: bool = False) -> None:
        from modules.neural.objective import NativeObjective
        from training.data import PreparedDataset
        self.device = _device(self.config)
        _seed_everything(self.config.training.seed)
        self.model = _new_model(self.config, self.prepared.tables).to(self.device)
        from training.transfer import initialize_transfer
        value = self.config.training
        self.transfer_report = initialize_transfer(
            self.model, value.finetune_ckpt_path if value.finetune_enabled and not resume else None,
            tables=self.prepared.tables,
            ignored_params=value.finetune_ignored_params if value.finetune_enabled and not resume else (),
            strict_shapes=value.finetune_strict_shapes,
            use_ema=value.finetune_use_ema if value.finetune_enabled and not resume else False,
            frozen_params=value.frozen_params, freezing_enabled=value.freezing_enabled)
        if self.config.task == 'unified':
            self.objective = NativeObjective(self.config).to(self.device)
        else:
            from modules.neural.split_objective import SplitObjective
            self.objective = SplitObjective(self.config).to(self.device)
        if self.config.task == 'acoustic':
            self._initialize_acoustic_teacher()
            if self.config.loss.waveform > 0.:
                from modules.vocoders.pc_nsf import PCNSFHiFiGAN
                from utils.audio import AudioSpec
                self.training_vocoder = PCNSFHiFiGAN(contained_path(self.config.vocoder_checkpoint),
                    AudioSpec.from_config(self.config.audio), self.device)
        if any(parameter.requires_grad for parameter in self.objective.parameters()):
            raise ValueError("NativeObjective 不能含未加入优化器的可训练参数")
        self.optimizer = _new_optimizer(self.model, self.config)
        self.scheduler = WarmupCosine(self.optimizer, self.config)
        self.scaler = _scaler(self.config)
        self.ema = ModelEMA(self.model, self.config.training.ema_decay)
        self.sampler = FrameBatchSampler(self.prepared.lengths["train"], value.max_batch_frames,
                                         value.max_batch_size, value.seed)
        if self.distributed.active:
            self.sampler = RankBatchSampler(self.sampler, self.distributed.rank, self.distributed.world_size)
        for split in ("train", "valid"):
            manifest = Path(value.prepared_dir) / f"{split}.jsonl"
            if self.config.task == 'unified':
                dataset = PreparedDataset(manifest.as_posix())
            else:
                from training.split_data import SplitDataset
                dataset = SplitDataset(manifest.as_posix(), self.config)
            self.datasets[split] = dataset
            entries = getattr(dataset, "items", None)
            if not isinstance(entries, list):
                entries = getattr(dataset, "records", None)
            if (len(dataset) != len(self.prepared.records[split])
                    or (entries is not None and entries != self.prepared.records[split])):
                raise ValueError(f"{split} 的 PreparedDataset 记录与已校验 manifest 不一致")
            dataset_lengths = getattr(dataset, "frame_lengths", getattr(dataset, "lengths", None))
            if dataset_lengths is not None and list(dataset_lengths) != self.prepared.lengths[split]:
                raise ValueError(f"{split} 的 dataset 帧数与 NPZ 实际长度不一致")
            dataset_tables = getattr(dataset, "tables", None)
            if dataset_tables is not None and dataset_tables != self.prepared.tables:
                raise ValueError(f"{split} 的 dataset 固定映射表与配置 prepared_dir 不一致")
        self._initialize_resources()
        self.train_model = self.distributed.wrap(self.model, self.device)
        self.prepared.metadata["execution"] = {
            "device": self.device.type,
            "cuda_devices": torch.cuda.device_count() if self.device.type == "cuda" else 0,
            "cuda_name": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
            "cuda_capability": list(torch.cuda.get_device_capability(self.device)) if self.device.type == "cuda" else None,
            "scaler_enabled": self.scaler.is_enabled(),
            "world_size": self.distributed.world_size, "backend": self.distributed.backend,
            "batch_policy": 'per_rank_complete_microbatch',
        }
        self.safe_to_save = True

    def _initialize_acoustic_teacher(self):
        if self.config.training.acoustic_condition_mode in ('cached', 'embedded'):
            from training.acoustic_cache import create_cached_variance_conditions
            self.variance_teacher = create_cached_variance_conditions(self.config, self.prepared)
            return
        reference = self.config.training.variance_checkpoint
        if reference is None:
            return
        path = contained_path(reference)
        data = self.prepared.metadata['data']
        kind = 'index' if path.suffix.lower() == '.json' else 'weights'
        expected = data[f'variance_teacher_{kind}_sha256']
        if file_sha256(path) != expected:
            raise CheckpointError('冻结 Variance 的输入文件已变化')
        payload = read_checkpoint(reference)
        teacher = config_from_dict(payload['config'])
        if (teacher.task != 'variance' or teacher.audio != self.config.audio or payload['step'] < 1
                or teacher.model.registration_control_revision != self.config.model.registration_control_revision
                or payload['registry_hash'] != registry_hash(teacher.model.registration_control_revision)
                or any(payload[name] != values for name, values in self.prepared.tables.items())):
            raise CheckpointError('冻结 Variance 的任务、时基或映射表不匹配')
        teacher_data = payload['metadata']['data']
        if any(teacher_data['splits'][name]['manifest_sha256'] != data['splits'][name]['manifest_sha256']
               for name in ('train', 'valid')) or teacher_data.get('containers') != data.get('containers'):
            raise CheckpointError('冻结 Variance 与 Acoustic 的录音、标注或划分不一致')
        if 'analysis' in data:
            # 教师可能用过构音辅助；Acoustic 复用原观察的录音绑定，仅比较两者实际共用的部分。
            teacher_analysis = {key: value for key, value in (teacher_data.get('analysis') or {}).items()
                                if key != 'articulation'}
            if teacher_analysis != data['analysis']:
                raise CheckpointError('冻结 Variance 与 Acoustic 的原分析观察不同')
        validation = payload.get('validation') or {}
        if validation.get('status') == 'pending':
            from training.async_validation import validate_checkpoint_evidence
            validation = validate_checkpoint_evidence(payload)
        metrics = validation.get('variance', {})
        error = metrics.get('pitch_cents_mae_target_voiced')
        # 保证正在加载的 EMA/原模型用的正是同一步、同判定点的验证。
        # 同时检视清音精确率和有声召回，避免靠整句静音拿到高召回。
        if not (validation.get('step') == payload['step'] and validation.get('status') == 'passed'
                and validation.get('voicing_threshold', .5) == teacher.model.voicing_threshold
                and validation.get('weights') == ('ema' if payload['ema'] is not None else 'model')
                and (metrics.get('note_unvoiced_frames') or 0) > 0
                and (metrics.get('note_voiced_frames') or 0) > 0
                and (metrics.get('unvoiced_recall_note') or 0.) >= .1
                and (metrics.get('unvoiced_precision_note') or 0.) >= .3
                and (metrics.get('voiced_recall_note') or 0.) >= .8
                and error is not None and 0. <= error <= 65.):
            raise CheckpointError('冻结 Variance 未通过同一步的清音召回、精确率、有声召回及音高联合门槛')
        with preserve_rng_state():
            model = _new_model(teacher, self.prepared.tables)
        weights = payload['ema'] if payload['ema'] is not None else payload['model']
        _validate_weights(weights, model.state_dict(), 'Variance 教师')
        model.load_state_dict(weights, strict=True)
        if file_sha256(path) != expected:
            raise CheckpointError('冻结 Variance 在加载时变化')
        self.variance_teacher = model.requires_grad_(False).to(self.device).eval()

    def _initialize_resources(self) -> None:
        """按真实 CPU/RAM 预算设置执行起点；调节器从不接管逻辑训练参数。"""
        from training.resources import ResourceMonitor, ResourceController, ResourceSettings, ResourceLimits
        value = self.config.training
        self.resource_monitor = ResourceMonitor(self.device)
        snapshot = self.resource_monitor.sample()
        budget = max(1, min(snapshot.logical_cpus, snapshot.physical_cpus or snapshot.logical_cpus,
                            snapshot.cpu_budget or snapshot.logical_cpus) // self.distributed.world_size)
        workers = self.loader_workers
        if workers is None:
            workers = (max(value.min_workers, min(value.num_workers, value.max_workers))
                       if value.adaptive_resources else value.num_workers)
        if workers >= budget:
            if self.loader_workers is not None or not value.adaptive_resources:
                raise ValueError('固定读取进程必须为主线程保留至少一个实际 CPU 配额')
            workers = max(value.min_workers, budget - 1)
            if workers >= budget:
                raise ValueError('当前 CPU 配额不能满足 min_workers 和主线程资源下限')
        available_threads = budget - workers
        if value.cpu_threads and value.cpu_threads > available_threads:
            # 显式要求不能静默截短，也不能以宿主机核数绕过容器配额。
            raise ValueError(f'显式 cpu_threads={value.cpu_threads} 超过实际每 rank CPU 配额 '
                             f'{budget} 扣除 {workers} 个读取进程后的预算 {available_threads}')
        threads = value.cpu_threads or min(torch.get_num_threads(), available_threads)
        settings = ResourceSettings(cpu_threads=threads, num_workers=workers,
                                    prefetch_factor=value.prefetch_factor,
                                    pin_memory=value.pin_memory and self.device.type == 'cuda',
                                    cuda_prefetch=False)
        limits = ResourceLimits(max_cpu_threads=budget, min_workers=value.min_workers,
                                max_workers=max(value.max_workers, workers),
                                max_prefetch_factor=max(4, value.prefetch_factor),
                                max_inflight_batches=max(16, workers * value.prefetch_factor),
                                ram_reserve_fraction=1 - value.resource_memory_fraction,
                                gpu_reserve_bytes=value.gpu_memory_reserve_mb * 1024**2)
        self.resources = ResourceController(settings, limits=limits,
                                             world_size=self.distributed.world_size,
                                             cuda=self.device.type == 'cuda')
        if value.adaptive_resources and self.loader_workers is None:
            # 自动模式仍先按主进程 RSS、内存和算子线程核算初始读取进程。
            self.resources.observe(snapshot)
        self.resources.apply_pending(at_iterator_boundary=True)
        self.resource_telemetry = snapshot.to_dict()

    def _observe_resources(self) -> bool:
        """只提交建议；旧 DataLoader 和复制 stream 关闭后才应用 worker 变更。"""
        value = self.config.training
        if (self.loader_workers is not None or not value.adaptive_resources
                or self.progress['step'] % value.resource_interval):
            return False
        snapshot = self.resource_monitor.sample()
        elapsed = self.input_wait_seconds + self.compute_seconds
        decision = self.resources.observe(snapshot,
            data_wait_seconds=self.input_wait_seconds if elapsed > 0 else None,
            step_seconds=elapsed if elapsed > 0 else None,
            batch_bytes=self.maximum_batch_bytes or None)
        self.resource_telemetry = snapshot.to_dict()
        self.input_wait_seconds = self.compute_seconds = 0.0
        if self.logger is not None:
            self.logger.write('资源观测', step=self.progress['step'], observation=self.resource_telemetry,
                              decision=decision.to_dict())
        # 各 rank 同时结束当前 iterator；每个 rank 可以采用本机合法的不同资源设置。
        return any(self.distributed.gather(decision.changed))

    def _apply_resource_settings(self) -> None:
        from dataclasses import asdict
        before = self.resources.settings
        after = self.resources.apply_pending(at_iterator_boundary=True)
        changes = self.distributed.gather(
            {'rank': self.distributed.rank, 'before': asdict(before), 'after': asdict(after)}
            if before != after else None)
        if self.logger is not None and any(change is not None for change in changes):
            self.logger.write('资源调整已生效', step=self.progress['step'],
                              sampler_cursor=self.sampler.cursor,
                              changes=[change for change in changes if change is not None])

    def _parameters(self, model: nn.Module | None = None) -> list[tuple[str, nn.Parameter]]:
        return [(name, parameter) for name, parameter in (model or self.model).named_parameters() if parameter.requires_grad]

    def _validate_training_payload(self, payload: dict[str, Any]) -> None:
        """CPU 副本上加载全部组件，预检全程不执行优化器更新。"""
        # 逐行冻结由显式入口安装真实梯度hook，hook不会随state_dict序列化。
        # 普通续训必须拒绝这类候选，避免恢复后前十行被静默解冻；只读EMA
        # 导出和将整个prior冻结的下一阶段权重迁移不经过这个恢复入口。
        if (payload.get('migration', {}).get('requires_carrier_row_mask')
                and len(getattr(self, 'carrier_row_mask_handles', ())) != 2):
            raise CheckpointError('该候选需要显式重装载波逐行冻结hook，不能用普通训练入口直接续训')
        config = self.config
        progress = payload.get("progress")
        if not isinstance(progress, dict) or set(progress) != set(self.progress):
            raise CheckpointError("训练进度字段不完整")
        for name in ("step", "microstep", "seen_microbatches", "log_count"):
            if type(progress[name]) is not int or progress[name] < 0:
                raise CheckpointError(f"progress.{name} 无效")
        step, microstep = progress["step"], progress["microstep"]
        if (step != payload["step"] or step > config.training.max_steps
                or microstep >= config.training.accumulate_grad_batches
                or progress["seen_microbatches"] != step * config.training.accumulate_grad_batches + microstep):
            raise CheckpointError("训练步数、microstep 与已消费批次数不一致")
        # 辅助随机流仅依赖已提交计数；在CPU预检就拒绝损坏的覆盖账本，
        # 避免加载权重后才发现策略不能恢复。旧断点没有此字段仍为原全量。
        from types import SimpleNamespace
        from training.waveform_sampling import restore_policy
        try:
            restore_policy(SimpleNamespace(config=config, progress=progress,
                waveform_sample_size=self.waveform_sample_size), payload.get('waveform_sampling'))
        except (ValueError, KeyError, TypeError) as error:
            raise CheckpointError(f'波形抽样状态损坏：{error}') from error
        sums = progress["log_sums"]
        if (not isinstance(sums, dict) or any(not isinstance(key, str) or not isinstance(value, (int, float))
                                             or not math.isfinite(value) for key, value in sums.items())
                or (progress["log_count"] == 0 and sums)):
            raise CheckpointError("训练日志累积状态无效")
        validation = payload.get("validation")
        if (not isinstance(validation, dict)
                or validation.get("step") != step or validation.get("microstep") != microstep
                or validation.get("seen_microbatches") != progress["seen_microbatches"]):
            raise CheckpointError("此断点没有同一训练位置的验证状态")
        if validation.get('status') == 'pending' and config.training.async_validation:
            # 可恢复训练状态与质量验收分开：pending 从不作为成功验证或教师准入证据。
            job = validation.get('snapshot')
            if validation.get('mode') != 'async' or validation.get('reason') not in ('not_scheduled', 'queued'):
                raise CheckpointError('异步验证 pending 协议不完整')
            if job is not None:
                if (not isinstance(job, dict) or any(job.get(key) != progress[key]
                        for key in ('step', 'microstep', 'seen_microbatches'))
                        or not isinstance(job.get('snapshot_id'), str)
                        or not isinstance(job.get('snapshot_sha256'), str)
                        or len(job['snapshot_sha256']) != 64):
                    raise CheckpointError('异步验证快照身份与训练位置不匹配')
            elif validation['reason'] != 'not_scheduled':
                raise CheckpointError('排队中的异步验证缺少快照身份')
        elif validation.get('status') != 'passed':
            raise CheckpointError('此断点缺少成功验证，且未启用明确的异步 pending 协议')
        stable_hash(validation)
        with torch.device("cpu"):
            probe = _new_model(config, self.prepared.tables)
        from training.transfer import apply_freezing
        apply_freezing(probe, config.training.frozen_params, enabled=config.training.freezing_enabled)
        _validate_weights(payload.get("model"), probe.state_dict(), "model")
        probe.load_state_dict(payload["model"], strict=True)
        parameters = self._parameters(probe)
        if payload.get("optimizer_parameter_names") != [name for name, _ in parameters]:
            raise CheckpointError("优化器可训练参数名称/顺序不匹配")
        optimizer = _new_optimizer(probe, config)
        scheduler = WarmupCosine(optimizer, config)
        _validate_optimizer_state(payload.get("optimizer"), optimizer, parameters, step)
        scheduler.load_state_dict(payload.get("scheduler", {}))
        if scheduler.completed_steps != step:
            raise CheckpointError("调度器和训练步数不一致")
        _validate_scaler(payload.get("scaler"), _scaler(config))
        ema = ModelEMA(probe, config.training.ema_decay)
        ema.load(payload.get("ema"), payload.get("ema_state", {}), probe)
        if ema.updates != (step if ema.shadow is not None else 0):
            raise CheckpointError("EMA 更新次数和训练步数不一致")
        states = payload.get('distributed_state')
        if states is None:
            if self.distributed.active:
                raise CheckpointError('多进程恢复需要每个 rank 的独立状态，不能复制 rank0 的 RNG/游标')
            rank_states = [{'rank': 0, 'sampler': payload.get('sampler', {}),
                            'gradients': payload.get('gradients'), 'rng': payload.get('rng')}]
        else:
            if (not isinstance(states, dict) or set(states) != {'world_size', 'ranks'}
                    or states['world_size'] != self.distributed.world_size
                    or not isinstance(states['ranks'], list)
                    or len(states['ranks']) != self.distributed.world_size):
                raise CheckpointError('分布式恢复的拓扑/每rank状态数量不匹配')
            rank_states = states['ranks']
        for rank, local in enumerate(rank_states):
            if not isinstance(local, dict) or local.get('rank') != rank:
                raise CheckpointError('断点 rank 状态顺序/身份不匹配')
            sampler = FrameBatchSampler(self.prepared.lengths['train'], config.training.max_batch_frames,
                                        config.training.max_batch_size, config.training.seed)
            if self.distributed.active:
                sampler = RankBatchSampler(sampler, rank, self.distributed.world_size)
            sampler.load_state_dict(local.get('sampler', {}))
            if sampler.consumed_batches != progress['seen_microbatches']:
                raise CheckpointError('sampler 游标与 progress 已消费批次数不一致')
            self._validate_gradients(local.get('gradients'), parameters, microstep)
            # RNG 也在原状态保护区内真实试载；损坏的非主 rank 不得延后到首步才发现。
            with preserve_rng_state():
                restore_rng_state(local.get('rng'))
            if local.get('resources') is not None:
                self._resource_state_probe(local['resources'])
        exposure = payload.get('exposure')
        if exposure is not None and (not isinstance(exposure, dict) or set(exposure) != set(self.exposure)
                or any(type(number) is not int or number < 0 for number in exposure.values())):
            raise CheckpointError('样本/有效帧曝光账本无效')

    @staticmethod
    def _validate_gradients(gradients, parameters, microstep) -> None:
        """累积中间断点保留每个 rank 自己的未同步梯度。"""
        names = dict(parameters)
        if (not isinstance(gradients, dict) or set(gradients) - set(names)
                or (microstep == 0 and gradients) or (microstep > 0 and not gradients)):
            raise CheckpointError("累积梯度与 microstep 不一致")
        for name, gradient in gradients.items():
            parameter = names[name]
            if (not isinstance(gradient, torch.Tensor) or gradient.shape != parameter.shape
                    or gradient.dtype != parameter.dtype or gradient.layout != torch.strided
                    or not bool(torch.isfinite(gradient).all())):
                raise CheckpointError(f"累积梯度 {name} 无效")
            parameter.grad = gradient.clone()

    @staticmethod
    def _resource_state_probe(state):
        """按保存时的资源合同验证，不把硬件更换误当成坏优化器状态。"""
        from training.resources import ResourceController, ResourceSettings, ResourceLimits
        if not isinstance(state, dict):
            raise CheckpointError('资源状态必须为映射')
        try:
            probe = ResourceController(ResourceSettings(**state['current']),
                limits=ResourceLimits(**state['limits']), world_size=state['world_size'], cuda=state['cuda'])
            probe.load_state_dict(state)
            return probe
        except (ValueError, TypeError, KeyError) as error:
            raise CheckpointError(f'资源状态损坏：{error}') from error

    def _restore(self, path: str | Path) -> None:
        payload = self.manager.load(path, expected_metadata=self.prepared.metadata,
                                    validator=self._validate_training_payload)
        self.model.load_state_dict(payload["model"], strict=True)
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        self.scaler.load_state_dict(payload["scaler"])
        self.ema.load(payload["ema"], payload["ema_state"], self.model)
        states = payload.get('distributed_state')
        local = states['ranks'][self.distributed.rank] if states else payload
        self.sampler.load_state_dict(local['sampler'])
        self.progress = payload["progress"]
        from training.waveform_sampling import restore_policy
        restore_policy(self, payload.get('waveform_sampling'))
        self.waveform_sampling_history = list(payload.get('waveform_sampling_history', []))
        if self.waveform_sampling_previous is not None:
            self.waveform_sampling_history.append(self.waveform_sampling_previous)
        self.last_validation = payload["validation"]
        if self.config.training.async_validation:
            position = self._position()
            if self.last_validation.get('status') == 'passed':
                self.completed_validations[position] = self.last_validation
            elif self.last_validation.get('snapshot') is not None:
                self.async_validation_jobs[position] = self.last_validation['snapshot']
        self.optimizer.zero_grad(set_to_none=True)
        for name, parameter in self._parameters():
            if name in local['gradients']:
                parameter.grad = local['gradients'][name].to(device=parameter.device, dtype=parameter.dtype, copy=True)
        self.exposure = dict(payload.get('exposure', self.exposure))
        # 原始扩训收据随以后每个完整断点保存，不能在普通严格续训时丢失来源。
        self.training_extension = payload.get('training_extension')
        self.resume_execution = {'previous': payload['metadata'].get('execution'),
                                 'current': self.prepared.metadata.get('execution'),
                                 'resource_policy': 'restored'}
        if self.loader_workers is not None:
            # 显式执行参数只覆盖旧的资源建议，模型、优化器与采样状态仍完整恢复。
            self.resume_execution['resource_policy'] = 'fixed_loader_workers'
        elif local.get('resources') is not None:
            saved = local['resources']
            current = self.resources.state_dict()
            if all(saved[key] == current[key] for key in ('limits', 'world_size', 'cuda')):
                self.resources.load_state_dict(saved)
                self.resources.apply_pending(at_iterator_boundary=True)
            else:
                # 不修改模型、Adam/Muon、LR或样本位置；只按新设备重新建立执行资源。
                self.resume_execution['resource_policy'] = 'hardware_recalibrated'
        restore_rng_state(local['rng'])

    def _loader(self, split: str, sampler: FrameBatchSampler) -> DataLoader:
        persistent = split == 'train' and bool(self.loader_workers)
        if persistent and self._fixed_train_loader is not None:
            return self._fixed_train_loader
        from training.data import collate_batch
        value = self.config.training
        generator = torch.Generator(device="cpu").manual_seed((value.seed + sampler.epoch + (104729 if split == "valid" else 0)) % 2**63)
        if self.config.task != 'unified':
            from training.split_data import collate_split_batch as collator
        else:
            collator = collate_batch
        if split == 'train' and self.config.task in ('acoustic', 'variance'):
            # PyTorch对Mapping先递归pin，不能靠dict子类的pin_memory覆盖。
            # 包装只存在于CPU取数阶段；_to_device恢复普通dict交给原模型。
            from training.batch_transport import CollateTransport
            collator = CollateTransport(collator)
        options: dict[str, Any] = {"dataset": self.datasets[split], "batch_sampler": sampler,
                                   "collate_fn": collator,
                                   "worker_init_fn": _seed_worker, "generator": generator,
                                   **self.resources.settings.dataloader_kwargs()}
        # 验证只在rank0执行，避免为偶发验证再复制大清单至新worker。
        if split != 'train':
            options.update(num_workers=0)
            for key in ('prefetch_factor', 'multiprocessing_context'):
                options.pop(key, None)
        if persistent:
            options['persistent_workers'] = True
        loader = DataLoader(**options)
        if persistent:
            self._fixed_train_loader = loader
        return loader

    @contextmanager
    def _batches(self, split: str, sampler: FrameBatchSampler) -> Iterator[Any]:
        loader = self._loader(split, sampler)
        iterator = iter(loader)
        if iterator not in self.iterators:
            self.iterators.append(iterator)
        prefetch = None
        try:
            if (split == 'train' and self.config.training.gpu_prefetch
                    and self.resources.settings.cuda_prefetch and self.device.type == 'cuda'):
                from training.prefetch import DevicePrefetch
                prefetch = DevicePrefetch(iterator, self.device, _to_device)
            yield prefetch if prefetch is not None else iterator
        finally:
            active_error = sys.exc_info()[1]
            try:
                if prefetch is not None:
                    prefetch.close()
                # 下一轮迭代绑定当前 sampler 的已提交游标。异常或训练结束时回收进程。
                if not loader.persistent_workers or active_error is not None:
                    self._close_iterator(iterator)
            except BaseException as error:
                if active_error is None:
                    raise
                # 留在 iterators 中供外层 finally 再清理，不能掩盖最初的读取/训练错误。
                print(f"DataLoader 关闭失败，将再次清理：{error}", file=sys.stderr, flush=True)

    def _close_iterator(self, iterator: Any) -> None:
        # PyTorch 暂无公共 iterator.close；守卫内部清理入口，覆盖 Windows 预取中断。
        shutdown = getattr(iterator, "_shutdown_workers", None)
        if callable(shutdown):
            shutdown()
        self.iterators = [item for item in self.iterators if item is not iterator]
        if self._fixed_train_loader is not None and self._fixed_train_loader._iterator is iterator:
            self._fixed_train_loader = None

    def _position(self) -> tuple[int, int, int]:
        return (self.progress["step"], self.progress["microstep"], self.progress["seen_microbatches"])

    def _rank_state(self) -> dict[str, Any]:
        return {'rank': self.distributed.rank, 'sampler': self.sampler.state_dict(),
                'gradients': {name: parameter.grad for name, parameter in self._parameters()
                              if parameter.grad is not None},
                'rng': capture_rng_state(), 'resources': self.resources.state_dict()}

    def _payload(self) -> dict[str, Any]:
        from training.waveform_sampling import policy_snapshot
        tables = self.prepared.tables
        return {"format_version": FORMAT_VERSION, "kind": "training", "step": self.progress["step"],
                "model": self.model.state_dict(), "ema": self.ema.shadow, "ema_state": self.ema.metadata(),
                "config": self.config.to_dict(), "vocabulary": tables["vocabulary"],
                "speakers": tables["speakers"], "languages": tables["languages"], "registry_hash": registry_hash(self.config.model.registration_control_revision),
                "optimizer": self.optimizer.state_dict(),
                "optimizer_parameter_names": [name for name, _ in self._parameters()],
                "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict(),
                "progress": self.progress, "sampler": self.sampler.state_dict(),
                "gradients": {name: parameter.grad for name, parameter in self._parameters() if parameter.grad is not None},
                "rng": capture_rng_state(), "metadata": self.prepared.metadata,
                "validation": self._checkpoint_validation(), 'exposure': self.exposure,
                'waveform_sampling': policy_snapshot(self),
                'waveform_sampling_history': self.waveform_sampling_history,
                **({'training_extension': self.training_extension}
                   if getattr(self, 'training_extension', None) is not None else {}),
                'distributed_state': {'world_size': self.distributed.world_size,
                    'ranks': self.checkpoint_rank_states if self.checkpoint_rank_states is not None
                             else [self._rank_state()]}}

    def validate(self) -> dict[str, Any]:
        """所有 rank 同时进入，只由主 rank 验证和写事件，再广播结果。"""
        if self.config.training.async_validation:
            return self._submit_validation()
        packet = None
        if self.distributed.primary:
            try:
                packet = {'result': self._validate_primary()}
            except BaseException as error:
                packet = {'error': f'{type(error).__name__}: {error}'}
                if not self.distributed.active:
                    raise
        packet = self.distributed.broadcast(packet)
        if 'error' in packet:
            raise RuntimeError(f'主rank验证失败：{packet["error"]}')
        self.last_validation = packet['result']
        return self.last_validation

    def _checkpoint_validation(self) -> dict[str, Any] | None:
        """保存同位置的明确状态，历史验证不能冒充当前权重已经通过。"""
        if not self.config.training.async_validation:
            return self.last_validation
        position = self._position()
        if position in self.completed_validations:
            return self.completed_validations[position]
        job = self.async_validation_jobs.get(position)
        return {'status': 'pending', 'mode': 'async',
                **dict(zip(('step', 'microstep', 'seen_microbatches'), position, strict=True)),
                'reason': 'queued' if job is not None else 'not_scheduled', 'snapshot': job}

    def _submit_validation(self) -> dict[str, Any]:
        """只复制一个不可变 CPU 快照；磁盘任务队列和验证计算均不等待。

        快照复制和落盘仍有短暂停顿，明确不宣称零提交成本。没有保存 Adam
        等无关状态，避免每次评估复制整套训练检查点。
        """
        position = self._position()
        def submit():
            if position in self.completed_validations or position in self.async_validation_jobs:
                return self._checkpoint_validation()
            if self.async_validator is None:
                from training.async_validation import AsyncValidationManager
                settings = self.config.training
                self.async_validator = AsyncValidationManager(settings.output_dir,
                    device=settings.validation_device, cpu_threads=settings.validation_cpu_threads)
            job = self.async_validator.submit(cpu_tree({
                'model': self.model.state_dict(), 'ema': self.ema.shadow,
                'ema_state': self.ema.metadata(), 'config': self.config.to_dict(),
                'tables': self.prepared.tables, 'metadata': self.prepared.metadata,
                'progress': self.progress, 'exposure': self.exposure,
                # 旧训练进程只识别旧的媒体回执；由发送快照的一方声明支持图像回执。
                'preview_images': True,
                'media_due': bool(self.config.training.tensorboard
                    and position[1] == 0 and position[0] > 0
                    and position[0] % self.config.training.tensorboard_media_interval == 0)}))
            self.async_validation_jobs[position] = job
            if self.logger is not None:
                self.logger.write('独立验证已排队，训练继续', **job)
            return self._checkpoint_validation()
        status = self._primary_action(submit)
        if status.get('snapshot') is not None:
            self.async_validation_jobs[position] = status['snapshot']
        self.last_validation = status
        return status

    def _poll_validation(self) -> None:
        """结果按快照原始步号发布，绝不把晚到验证挂到当前训练步。"""
        if self.async_validator is None or not self.distributed.primary:
            return
        from training.async_validation import publish_result
        for result in self.async_validator.poll():
            historical = result.get('historical_failure_preserved', False)
            if self.logger is not None:
                event = ('历史验证失败已留存，未作为本次验证通过' if historical else
                         '独立验证完成' if result['status'] == 'passed' else '独立验证失败')
                self.logger.write(event,
                                  **{key: val for key, val in result.items() if key != 'media'})
            if result['status'] != 'passed':
                if historical:
                    continue
                raise RuntimeError(f'独立验证失败：{result.get("error")}')
            validation = result['validation']
            position = tuple(validation[key] for key in ('step', 'microstep', 'seen_microbatches'))
            self.completed_validations[position] = validation
            publish_result(result, self.tensorboard)

    def _validate_primary(self) -> dict[str, Any]:
        """后验均值重建、先验 coarse、真正无音频 infer 分开统计，隔离验证 RNG。"""
        if self.config.task != 'unified':
            from training.split_validation import validate_split
            return validate_split(self)
        posterior, prior_coarse, prior = _RouteMetrics(), _RouteMetrics(), _RouteMetrics()
        objective_sums: dict[str, float] = {}
        batches = 0
        preview_index = 0
        media_due = (self.tensorboard is not None and self.tensorboard.media_due(self.progress['step'])
                     and self.progress['microstep'] == 0)
        value = self.config.training
        # step 是已完成的更新数；等于 start 时，上一轮 forward 仍未训练 flow。
        use_flow = self.config.loss.flow > 0 and self.progress["step"] > self.config.loss.flow_start_step
        sampler = FrameBatchSampler(self.prepared.lengths["valid"], value.max_batch_frames,
                                    value.max_batch_size, value.seed, shuffle=False)
        was_training = self.model.training
        context_before = self.batch_context
        training_batch, training_output = self.last_batch, self.last_output
        try:
            with preserve_rng_state(), self.ema.apply(self.model), torch.inference_mode():
                _seed_everything(value.seed)
                self.model.eval()
                with self._batches("valid", sampler) as iterator, Progress(
                        total=len(sampler), desc=f'验证 step={self.progress["step"]}',
                        unit='批', position=1) as validation_progress:
                    for cpu_batch in iterator:
                        batch = _to_device(cpu_batch, self.device)
                        self.last_batch = batch
                        self.batch_context = {"phase": "验证", "batch": batches,
                                              "uids": [self.prepared.records["valid"][index]["uid"]
                                                       for index in sampler.batches[sampler.cursor]]}
                        compute_flow = self.config.loss.flow > 0 and self.progress["step"] >= self.config.loss.flow_start_step
                        with _autocast(self.config, self.device):
                            output = self.model(batch, sample_posterior=False, compute_flow=compute_flow,
                                                step=self.progress['step'])
                            self.last_output = output
                            total, metrics = self.objective(output, batch, self.progress["step"])
                            values = _metric_values(total, metrics, backward=False)
                            inference_input = {key: item for key, item in batch.items() if key in PRIOR_INPUT_KEYS}
                            generated = self.model.infer(inference_input, overrides=None,
                                                         steps=self.config.model.flow_steps,
                                                         seed=(value.seed + batches) % 2**63,
                                                         use_flow=use_flow)
                        posterior.add(output["posterior"], batch)
                        prior_coarse.add(output["prior"], batch)
                        prior.add(generated, batch)
                        if media_due:
                            preview_index = self._preview(batch, generated, preview_index)
                        for key, number in values.items():
                            objective_sums[key] = objective_sums.get(key, 0.0) + number
                        batches += 1
                        sampler.commit()
                        self.last_output = None
                        validation_progress.advance(loss=f'{values["total"]:.4g}')
            result = {"status": "passed", "step": self.progress["step"], "microstep": self.progress["microstep"],
                      "seen_microbatches": self.progress["seen_microbatches"], "batches": batches,
                      "weights": "ema" if self.ema.shadow is not None else "model",
                      "posterior": posterior.result(), "prior_coarse": prior_coarse.result(), "prior": prior.result(),
                      "posterior_reads_target_audio": True, "prior_reads_target_audio": False,
                      "use_flow": use_flow,
                      "inference_flow_steps": self.config.model.flow_steps if use_flow else 0,
                      "flow_training_active": use_flow,
                      "objective_batch_means": {key: number / batches for key, number in objective_sums.items()}}
            stable_hash(result)
            self.last_validation = result
            if self.logger is not None:
                self.logger.write("验证完成", **result)
            if self.tensorboard is not None:
                self.tensorboard.log_validation(result['objective_batch_means'], self.progress['step'],
                    routes={name: result[name] for name in ('posterior', 'prior_coarse', 'prior')})
                self.tensorboard.flush()
            self.last_batch, self.last_output = training_batch, training_output
            self.batch_context = context_before
            return result
        finally:
            self.model.train(was_training)

    def _preview(self, batch: dict[str, Any], generated: dict[str, torch.Tensor], index: int) -> int:
        """仅在固定验证顺序上生成前N条试听；不向先验透传参考音频。"""
        value = self.config.training
        for local in range(len(batch['mel'])):
            if index >= value.num_valid_plots:
                break
            # 帧数来自实录长度；掩码可能有未覆盖位置，不能把 true 的数量当作截断点。
            frames = (int(batch['frame_lengths'][local]) if self.config.task == 'acoustic'
                      else int(batch['frame_mask'][local].sum().item()))
            reference_mel = batch['mel'][local, :frames].detach().float().cpu()
            generated_mel = generated['mel'][local, :frames].detach().float().cpu()
            tag = f'sample_{index:02d}'
            if value.val_with_vocoder:
                if self.preview_vocoder is None:
                    from modules.vocoders.pc_nsf import PCNSFHiFiGAN
                    from utils.audio import AudioSpec
                    self.preview_vocoder = PCNSFHiFiGAN(
                        contained_path(self.config.vocoder_checkpoint),
                        AudioSpec.from_config(self.config.audio), device='cpu')
                # 真值和生成用同一冻结声码器；此处试听不参与模型或声码器训练。
                reference_audio = self.preview_vocoder(reference_mel[None],
                    batch['f0'][local:local + 1, :frames].detach().float().cpu())[0]
                if self.config.task == 'acoustic':
                    # 与训练和导出共用接线。CPU 试听直接读小型只读缓冲区，
                    # 不复制整套 Acoustic，也不另加一条独立相位的周期输出。
                    from modules.neural.acoustic_waveform import render_acoustic_waveform
                    from modules.neural.source_filter import SourceFilter
                    preview_source = SourceFilter(self.config.audio['sample_rate'], self.config.audio['hop_size'],
                        revision=self.config.model.source_filter_revision)
                    generated_audio = render_acoustic_waveform(self.preview_vocoder, preview_source,
                        generated['source_filter'][local:local + 1, :frames].detach().float().cpu(),
                        generated_mel[None], generated['f0'][local:local + 1, :frames].detach().float().cpu(),
                        generated['voiced'][local:local + 1, :frames].detach().cpu(),
                        batch['frame_mask'][local:local + 1, :frames].detach().cpu())[0]
                    if 'waveform' in batch:
                        reference_audio = batch['waveform'][local, :frames * self.config.audio['hop_size']].cpu()
                else:
                    generated_audio = self.preview_vocoder(generated_mel[None],
                        generated['f0'][local:local + 1, :frames].detach().float().cpu())[0]
                self.tensorboard.log_preview(tag, self.progress['step'], reference_mel=reference_mel,
                    generated_mel=generated_mel, reference_audio=reference_audio,
                    generated_audio=generated_audio, sample_rate=self.config.audio['sample_rate'])
            else:
                self.tensorboard.log_spectrogram_pair(f'preview/{tag}/mel', reference_mel,
                                                     generated_mel, self.progress['step'])
            if self.config.task == 'acoustic' and getattr(self.tensorboard, 'image_previews_enabled', True):
                from training.validation_previews import mel_error_image, vocal_state_previews
                valid = batch['frame_mask'][local, :frames].detach().cpu()
                self.tensorboard.log_image(f'preview/{tag}/mel_absolute_error_0_to_30_db',
                                           mel_error_image(reference_mel, generated_mel, valid), self.progress['step'])
                # Acoustic 接收实际用于该条试听的状态；录音条件诊断也按原样显示。
                state = generated['state'][local, :frames].detach().float().cpu().numpy()
                seconds_per_frame = self.config.audio['hop_size'] / self.config.audio['sample_rate']
                vocal_state_previews(self.tensorboard, f'preview/{tag}', self.progress['step'],
                                     state, valid.numpy(), seconds_per_frame, source='ACO applied state')
            index += 1
        return index

    def save(self) -> dict[str, Any]:
        """只在完整 backward 或 optimizer 更新完成的位置调用，可保存非零 microstep。"""
        if not self.safe_to_save:
            raise RuntimeError("当前操作尚未完成，不能把半次 backward/optimizer 更新当作可恢复断点")
        position = self._position()
        if (not self.config.training.async_validation and (self.last_validation is None
                or (self.last_validation["step"], self.last_validation["microstep"],
                    self.last_validation["seen_microbatches"]) != position)):
            self.validate()
        if self.config.training.async_validation and self.progress['step'] >= self.config.training.max_steps:
            # 最终权重必须留下评估任务，但提交后立即继续保存，不等待 CPU 验证。
            self.validate()
        self.checkpoint_rank_states = self.distributed.gather(cpu_tree(self._rank_state()))
        packet = None
        if self.distributed.primary:
            try:
                packet = {'result': self.manager.save(self._payload(), expected_metadata=self.prepared.metadata,
                                                       validator=self._validate_training_payload)}
            except BaseException as error:
                packet = {'error': f'{type(error).__name__}: {error}'}
                if not self.distributed.active:
                    raise
        packet = self.distributed.broadcast(packet)
        self.checkpoint_rank_states = None
        if 'error' in packet:
            raise CheckpointError(f'主rank检查点提交失败：{packet["error"]}')
        result = packet['result']
        self.last_saved_position = position
        if self.logger is not None:
            self.logger.write("断点已提交", **result)
        return result
    def _check_gradients(self) -> None:
        gradients = [(name, parameter.grad) for name, parameter in self._parameters()
                     if parameter.grad is not None]
        if not gradients:
            raise RuntimeError("反向结束但没有任何参数梯度")
        if any(gradient.layout != torch.strided for _, gradient in gradients):
            raise FloatingPointError('梯度必须为优化器支持的dense Tensor')
        self._check_finite_tensors(gradients, '梯度')

    @staticmethod
    def _check_finite_tensors(tensors, label: str) -> None:
        """成功路径只做一次设备同步；失败时仍定位具体张量，不减弱检查。"""
        from training.finite_checks import finite_tensor_flags
        checks = torch.stack(finite_tensor_flags([tensor for _, tensor in tensors]))
        if not bool(checks.all()):
            for (name, _), finite in zip(tensors, checks.cpu().tolist(), strict=True):
                if not finite:
                    raise FloatingPointError(f'{label} {name} 出现非有限值')

    def _sequential_source_waveform(self) -> bool:
        """单设备独立声门头可顺序反传；其它任务/完整梯度/DDP保留原联合路径。

        source_only 明确切断到hidden/Mel的梯度，声门头不属于Mel/Flow目标。
        先完成主目标反向即可释放大部分激活，再计算同批全部波形目标；两者
        仍在同一次unscale、裁剪和optimizer.step前累积完成，更新/曝光不变。
        """
        from modules.neural.split_objective import SplitObjective
        return (getattr(self, 'sequential_waveform', True)
                and self.config.task == 'acoustic'
                and getattr(self.config.loss, 'waveform_gradient_mode', 'full') == 'source_only'
                and self.config.loss.waveform > 0 and self.training_vocoder is not None
                and isinstance(self.objective, SplitObjective) and not self.distributed.active)

    def _consume(self, batch: dict[str, Any]) -> bool:
        self.safe_to_save = False
        self._pending_waveform_sampling = None
        self.last_batch = batch
        value = self.config.training
        self.last_learning_rate = self.optimizer.param_groups[0]['lr']
        active = self.sampler.active if self.distributed.active else True
        active_ranks = self.sampler.active_ranks if self.distributed.active else 1
        final = self.progress['microstep'] + 1 == value.accumulate_grad_batches
        sequential_waveform = self._sequential_source_waveform()
        # no_sync 必须包围前向和反向，不能只包 backward。
        with self.distributed.accumulation_context(self.train_model, final):
            with _autocast(self.config, self.device):
                compute_flow = self.config.loss.flow > 0 and self.progress["step"] >= self.config.loss.flow_start_step
                step = self.progress['step']
                if self.config.model.speaker_base_revision == 1:
                    # 两个任务共用同一条整句条件采样路径。只变身份条件，
                    # 录音、音素、时间轴和全部监督目标仍使用原批次。
                    from training.speaker_base import prepare_speaker_strength
                    batch = prepare_speaker_strength(
                        batch, base_probability=value.speaker_base_probability,
                        interpolation_probability=value.speaker_interpolation_probability,
                        seed=value.seed, rank=self.distributed.rank,
                        seen_microbatches=self.progress['seen_microbatches'])
                    self.last_batch = batch
                if self.config.task == 'acoustic':
                    from training.split_validation import attach_conditions, add_waveform_loss
                    batch, teacher_ratio = attach_conditions(self, batch, step)
                    # 只在训练附加完整条件后扰动同一个batch；主loss/terminal/
                    # waveform随后都消费它，不写回缓存，也不改变曝光或主RNG。
                    from training.identity_state_dropout import apply_identity_state_dropout
                    batch = apply_identity_state_dropout(
                        batch, probability=value.acoustic_identity_state_dropout, seed=value.seed,
                        rank=self.distributed.rank, seen_microbatches=self.progress['seen_microbatches'],
                        registration_control_revision=self.config.model.registration_control_revision)
                    if value.acoustic_identity_language_augmentation > 0.:
                        # 只在训练扰动冗余整句语言ID；各语种音素token仍保存真实
                        # 发音内容。独立计数随机流不改变原Flow/Dropout随机序列。
                        from training.identity_language_augmentation import apply_identity_language_augmentation
                        batch = apply_identity_language_augmentation(
                            batch, probability=value.acoustic_identity_language_augmentation,
                            languages=sorted(self.prepared.tables['languages'].values()),
                            seed=value.seed, rank=self.distributed.rank,
                            seen_microbatches=self.progress['seen_microbatches'])
                    if value.acoustic_identity_timing_augmentation > 0.:
                        # 完整条件附加后，同步移动目标Mel和全部帧条件。独立计数种子
                        # 不消耗原Flow/Dropout随机流；验证与推理没有该训练调用。
                        from training.identity_timing_augmentation import augment_identity_timing
                        timing_seed = (value.seed + 104729 * self.progress['seen_microbatches']
                                       + 1000003 * self.distributed.rank) % (2**63 - 1)
                        batch, timing_stats = augment_identity_timing(
                            batch, probability=value.acoustic_identity_timing_augmentation,
                            seed=timing_seed)
                    # 异常现场必须保存真正进入模型的条件和目标，不能仍指向增强前批次。
                    self.last_batch = batch
                output = self.train_model(batch, sample_posterior=True, compute_flow=compute_flow, step=step)
                if self.config.task == 'acoustic' and not sequential_waveform:
                    add_waveform_loss(self, output, batch, step)
                self.last_output = output
                total, metrics = self.objective(output, batch, step)
                if self.config.task == 'acoustic':
                    # 在主目标之后求独立终点VJP：不消耗主dropout/velocity随机流，
                    # 不写.grad；后面的标准scaled_loss.backward统一累积全部目标。
                    endpoint = self.objective.flow_endpoint_term(
                        self.model, batch, step,
                        seed=(value.seed + 104729 * step) % (2**63 - 1))
                    if endpoint is not None:
                        endpoint_loss, endpoint_metrics = endpoint
                        total = total + endpoint_loss
                        metrics.update({name: tensor.detach() for name, tensor in endpoint_metrics.items()})
                        metrics['total'] = total.detach()
                    metrics['teacher_ratio'] = total.new_tensor(teacher_ratio)
                    if value.acoustic_identity_language_augmentation > 0.:
                        # 实际采中句数只作训练监测，不加入loss或重复记录曝光。
                        from training.identity_language_augmentation import AUGMENTED_COUNT_KEY
                        metrics['identity_language_augmented_sentences'] = total.new_tensor(
                            batch[AUGMENTED_COUNT_KEY])
                    if value.acoustic_identity_state_dropout > 0.:
                        # 只监控实际Bernoulli句数，不加入total或曝光账本；p0无新增指标。
                        from training.identity_state_dropout import DROPOUT_COUNT_KEY
                        metrics['identity_state_dropout_sentences'] = total.new_tensor(batch[DROPOUT_COUNT_KEY])
                    if value.acoustic_identity_timing_augmentation > 0.:
                        metrics['identity_timing_augmented_sentences'] = total.new_tensor(
                            timing_stats['augmented_sentences'])
                        metrics['identity_timing_selected_sentences'] = total.new_tensor(
                            timing_stats['selected_sentences'])
                        metrics['identity_timing_skipped_sentences'] = total.new_tensor(
                            timing_stats['selected_sentences'] - timing_stats['augmented_sentences'])
                from training.step_statistics import TrainingStepStatistics
                if not sequential_waveform:
                    statistics = TrainingStepStatistics(total, metrics, self._parameters(), device=self.device,
                        distributed=self.distributed, active=active, active_ranks=active_ranks)
                # DDP 对所有rank求平均；尾部占位贡献0，真实rank补足分母。
                scale = self.distributed.world_size / active_ranks if active else 0.0
                scaled_loss = total * scale / value.accumulate_grad_batches
            self.scaler.scale(scaled_loss).backward()
            if sequential_waveform:
                if (self.device.type == 'cuda' and
                        getattr(self, 'release_waveform_cache', False)):
                    # 仅隔离验证显式开启：释放主干已不用的缓存段，为cuDNN
                    # 选择足够工作区。它不释放活张量、不改数据/梯度或随机流。
                    torch.cuda.empty_cache()
                # 此处没有optimizer更新；权重、原始hidden/Mel值和RNG仍与联合
                # 路径相同。释放主干保存激活后，给冻结声码器留下足够工作区。
                with _autocast(self.config, self.device):
                    add_waveform_loss(self, output, batch, step)
                    if 'waveform_loss' in output:
                        waveform_part, waveform_metrics = self.objective.waveform_term(output, step, reference=total)
                        total = total + waveform_part
                        metrics.update({name: tensor.detach() for name, tensor in waveform_metrics.items()})
                        metrics['total'] = total.detach()
                        scaled_waveform = waveform_part * scale / value.accumulate_grad_batches
                    else:
                        scaled_waveform = None
                if scaled_waveform is not None and scaled_waveform.requires_grad:
                    self.scaler.scale(scaled_waveform).backward()
                statistics = TrainingStepStatistics(total, metrics, self._parameters(), device=self.device,
                    distributed=self.distributed, active=active, active_ranks=active_ranks)
        if final:
            self.scaler.unscale_(self.optimizer)
        # 反向之后一次取回 loss／指标、梯度有限性和曝光量；更新前失败关闭。
        # 实际 DataLoader 路径已在 CPU 生成计数；直接调用 _consume 的旧工具允许回退。
        frames = batch.get('_cpu_frame_count')
        if frames is None:
            frames = int(batch['frame_mask'].sum())
        extra_statistics = {}
        if self.config.model.speaker_base_revision == 1:
            # CPU采样计数直接并入已有的单次统计归约，不逐项同步GPU。
            extra_statistics['extra_counts'] = {
                'speaker_base_records': batch.get('_speaker_base_records', 0),
                'speaker_interpolation_records': batch.get('_speaker_interpolation_records', 0)}
        numbers, exposure = statistics.collect(counts=[len(batch['mel']), frames, 1], **extra_statistics)
        from training.waveform_sampling import commit_plan
        commit_plan(self)
        self.last_metrics = numbers
        for key, count in exposure.items():
            self.exposure[key] += count
        self.progress["microstep"] += 1
        self.progress["seen_microbatches"] += 1
        self.progress["log_count"] += 1
        for key, number in numbers.items():
            self.progress["log_sums"][key] = self.progress["log_sums"].get(key, 0.0) + number
        self.sampler.commit()
        updated = self.progress["microstep"] == value.accumulate_grad_batches
        if updated:
            norm = torch.nn.utils.clip_grad_norm_([parameter for _, parameter in self._parameters()],
                                                 value.grad_clip, error_if_nonfinite=True)
            previous_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scaler.get_scale() < previous_scale:
                raise FloatingPointError("GradScaler 检测溢出并跳过更新，训练已停止并保留现场")
            self._check_finite_tensors(self._parameters(), '优化器更新后的参数')
            self.ema.update(self.model)
            self.scheduler.step()
            self.progress["step"] += 1
            self.progress["microstep"] = 0
            self.optimizer.zero_grad(set_to_none=True)
            self.last_gradient_norm = float(norm.detach().item())
        self.last_output = None
        self.safe_to_save = True
        return updated

    def _log_training(self) -> None:
        count = self.progress["log_count"]
        if count == 0:
            return
        if self.logger is not None:
            self.logger.write("训练进度", step=self.progress["step"], microstep=self.progress["microstep"],
                              epoch=self.sampler.epoch, batch_in_epoch=self.sampler.cursor,
                              learning_rate_next=self.optimizer.param_groups[0]["lr"],
                              gradient_norm=getattr(self, "last_gradient_norm", None),
                              scaler_scale=self.scaler.get_scale(), microbatches=count,
                              exposure=dict(self.exposure), resources=self.resource_telemetry,
                              waveform_auxiliary=getattr(self, 'waveform_sampling_state', None),
                              objective_microbatch_means={key: value / count for key, value in self.progress["log_sums"].items()})
        if self.tensorboard is not None:
            self.tensorboard.log_training(
                {key: value / count for key, value in self.progress['log_sums'].items()}, self.progress['step'],
                learning_rate=getattr(self, 'last_learning_rate', None),
                learning_rate_next=self.optimizer.param_groups[0]['lr'],
                learning_rates=[group['lr'] for group in self.optimizer.param_groups],
                extra={'gradient_norm': getattr(self, 'last_gradient_norm', None),
                       'epoch': self.sampler.epoch + 1, 'exposure': self.exposure,
                       'resources': {key: item for key, item in self.resource_telemetry.items()
                                     if item is None or type(item) in (int, float)}})
        self.progress["log_sums"] = {}
        self.progress["log_count"] = 0

    def _diagnose(self, error: BaseException) -> None:
        """保存坏 batch、参数、优化器、累积梯度、RNG 和 traceback，诊断不作正常断点。"""
        if not self.started or not self.distributed.primary:
            return
        message = str(error)
        try:
            snapshot = self._payload()
            snapshot.update(batch=self.last_batch, output=self.last_output, batch_context=self.batch_context,
                            exception_type=type(error).__name__, exception_message=message,
                            traceback=traceback.format_exc(), safe_training_position=self.safe_to_save)
            path = self.manager.save_diagnostic(snapshot)
            if self.logger is not None:
                self.logger.write("训练失败并已保留现场", step=self.progress["step"],
                                  microstep=self.progress["microstep"], error=message, diagnostic=path,
                                  batch_context=self.batch_context)
        except BaseException as diagnostic_error:
            print(f"训练错误：{type(error).__name__}: {message}\n诊断保存失败：{diagnostic_error}", file=sys.stderr, flush=True)

    def _primary_action(self, action):
        """主rank文件操作失败也通知其它rank退出，避免等不到广播的悬挂。"""
        packet = None
        if self.distributed.primary:
            try:
                packet = {'result': action()}
            except BaseException as error:
                if not self.distributed.active:
                    raise
                packet = {'error': f'{type(error).__name__}: {error}'}
        packet = self.distributed.broadcast(packet)
        if 'error' in packet:
            raise RuntimeError(packet['error'])
        return packet['result']

    def run(self, resume: str | Path | None = None, *, restart: bool = False) -> dict[str, Any]:
        restart_transaction = None
        try:
            def prepare_output():
                nonlocal restart_transaction
                self.lock = _RunLock(self.manager.output_dir)
                if restart:
                    from training.restart import RestartTransaction
                    restart_transaction = RestartTransaction(self.config.training.output_dir, self.lock)
                    restart_transaction.__enter__()
                elif resume is None and (self.manager.output_dir / 'latest.json').exists():
                    raise FileExistsError('输出目录已有 latest.json；请使用继续训练或显式 --reset 从零重训')
            self._primary_action(prepare_output)
            with Progress(total=None, desc='训练初始化：模型、数据加载器与优化器', unit='阶段'):
                self._initialize(resume=resume is not None)
            if resume is not None:
                with Progress(total=None, desc='训练恢复：校验模型/优化器/RNG/采样位置', unit='阶段'):
                    self._restore(resume)
            elif self.distributed.active:
                # 初始权重由DDP统一，各rank后续使用独立、可恢复的随机流。
                _seed_everything(self.config.training.seed + self.distributed.rank)
            # 配置快照是 --exp_name 恢复入口；仅在持锁且
            # 数据/断点预检全部成功后发布，避免 CLI 预先写坏活跃实验。
            def publish_start():
                from scripts.experiments import save_experiment_config
                from training.tensorboard import TensorBoardMonitor
                save_experiment_config(self.config)
                self.logger = JsonlLogger(self.manager.output_dir)
                if self.config.training.async_validation:
                    from training.async_validation import AsyncValidationManager
                    self.async_validator = AsyncValidationManager(self.config.training.output_dir,
                        device=self.config.training.validation_device,
                        cpu_threads=self.config.training.validation_cpu_threads)
                    # 先声明新 writer 的所有权和恢复边界，再打开可发出 purge 的 TB writer。
                    # 这也放在主 rank 的统一事务内，初始化失败会广播给其它 rank。
                    if resume is not None:
                        superseded = self.async_validator.resume_cutoff(self._position())
                        historical = getattr(self.async_validator, 'historical_failures', [])
                        if historical:
                            self.logger.write('历史验证失败已留存，未作为本次验证通过',
                                failures=historical, restored_position=list(self._position()))
                        if superseded:
                            self.logger.write('旧未来验证已保留为失效证据',
                                snapshot_ids=[job['snapshot_id'] for job in superseded],
                                restored_position=list(self._position()))
                self.tensorboard = TensorBoardMonitor(self.manager.output_dir / 'tensorboard',
                    enabled=self.config.training.tensorboard,
                    purge_step=self.progress['step'] + 1 if resume is not None else None,
                    media_every=self.config.training.tensorboard_media_interval, task=self.config.task)
                if self.config.task == 'acoustic' and self.config.training.tensorboard:
                    from training.gt_audio import publish_ground_truth
                    gt_audio = publish_ground_truth(self.tensorboard, self.prepared.records['valid'],
                                                    self.config.training.num_valid_plots)
                    self.logger.write('固定验证原录音已发布', **gt_audio)
                if restart_transaction is not None:
                    return restart_transaction.commit()
                return None
            restart_report = self._primary_action(publish_start)
            self.started = True
            self.model.train()
            if self.logger is not None:
                self.logger.write("训练已启动", pid=os.getpid(), step=self.progress["step"], microstep=self.progress["microstep"],
                              resume=str(resume) if resume is not None else None,
                              device=str(self.device), precision=self.config.training.precision,
                              num_workers=self.resources.settings.num_workers,
                              fixed_loader_workers=self.loader_workers,
                              optimizer=self.config.training.optimizer_cls,
                              world_size=self.distributed.world_size, backend=self.distributed.backend,
                              batch_policy='per_rank_complete_microbatch',
                              effective_max_batch_size=(self.config.training.max_batch_size *
                                  self.config.training.accumulate_grad_batches * self.distributed.world_size),
                              restart=restart_report, transfer=self.transfer_report,
                              resume_execution=self.resume_execution,
                              waveform_samples=self.waveform_sample_size or 0,
                              data_fingerprint=self.prepared.metadata["data"]["fingerprint"],
                              registry_hash=registry_hash(self.config.model.registration_control_revision), log=_relative(self.logger.path),
                              supervision_coverage={split: self.prepared.metadata["data"]["splits"][split]["supervision_coverage"]
                                              for split in ("train", "valid")})
            value = self.config.training
            if self.distributed.primary:
                self.console_progress = Progress(total=value.max_steps, initial=self.progress['step'],
                                                 desc='训练优化更新', unit='步')
            while self.progress["step"] < value.max_steps:
                if self.sampler.cursor == len(self.sampler.batches):
                    self.sampler.next_epoch()
                with self._batches("train", self.sampler) as iterator:
                    while True:
                        waiting = time.perf_counter()
                        try:
                            cpu_batch = next(iterator)
                        except StopIteration:
                            break
                        self.input_wait_seconds += time.perf_counter() - waiting
                        indices = self.sampler.batches[self.sampler.cursor]
                        self.batch_context = {"phase": "训练", "epoch": self.sampler.epoch,
                                              "batch_in_epoch": self.sampler.cursor,
                                              "uids": [self.prepared.records["train"][index]["uid"] for index in indices]}
                        batch = _to_device(cpu_batch, self.device)
                        from training.prefetch import tensor_bytes
                        self.maximum_batch_bytes = max(self.maximum_batch_bytes, tensor_bytes(batch))
                        computing = time.perf_counter()
                        updated = self._consume(batch)
                        self.compute_seconds += time.perf_counter() - computing
                        if self.console_progress is not None:
                            self.console_progress.set_postfix(
                            epoch=self.sampler.epoch + 1,
                            batch=f'{self.sampler.cursor}/{len(self.sampler.batches)}',
                            micro=f'{self.progress["microstep"]}/{value.accumulate_grad_batches}',
                            loss=f'{self.last_metrics["total"]:.4g}',
                            lr=f'{getattr(self, "last_learning_rate", self.optimizer.param_groups[0]["lr"]):.4g}')
                        if not updated:
                            continue
                        if self.console_progress is not None:
                            self.console_progress.advance()
                        step = self.progress["step"]
                        if step % value.log_every == 0:
                            self._log_training()
                            self._poll_validation()
                        if (step % value.validate_every == 0 or
                                (value.tensorboard and step % value.tensorboard_media_interval == 0)):
                            if self.console_progress is not None:
                                self.console_progress.set_description(
                                    '训练：提交验证快照' if value.async_validation else '训练：验证中')
                            self.validate()
                            if self.console_progress is not None:
                                self.console_progress.set_description('训练优化更新')
                        if step % value.save_every == 0:
                            if self.console_progress is not None:
                                self.console_progress.set_description('训练：提交检查点')
                            self.save()
                            if self.console_progress is not None:
                                self.console_progress.set_description('训练优化更新')
                        if step >= value.max_steps:
                            break
                        if self._observe_resources():
                            break
                # 关闭旧worker和CUDA复制流后再应用；下一次从已commit的游标继续。
                self._apply_resource_settings()
            self._log_training()
            self._poll_validation()
            if self.last_saved_position != self._position():
                if self.console_progress is not None:
                    self.console_progress.set_description('训练：提交最终检查点')
                self.save()
            result = {"step": self.progress["step"], "output_dir": self.config.training.output_dir,
                      "latest": _relative(self.manager.output_dir / "latest.json"),
                      'world_size': self.distributed.world_size, 'exposure': dict(self.exposure)}
            if self.async_validator is not None:
                result['async_validation'] = self.async_validator.state
            if self.logger is not None:
                self.logger.write("训练结束", **result)
            if self.console_progress is not None:
                self.console_progress.close('完成')
            return result
        except BaseException as error:
            if self.console_progress is not None:
                self.console_progress.close('已中断' if isinstance(error, KeyboardInterrupt) else '失败')
            self._diagnose(error)
            raise
        finally:
            # 单个 close 失败也不能阻止其它 worker、文件与输出锁被释放。
            closing_errors = []
            if self.console_progress is not None:
                self.console_progress.close()
            for iterator in list(self.iterators):
                try:
                    self._close_iterator(iterator)
                except BaseException as error:
                    closing_errors.append(f"DataLoader：{error}")
            for dataset in self.datasets.values():
                close = getattr(dataset, "close", None)
                if callable(close):
                    try:
                        close()
                    except BaseException as error:
                        closing_errors.append(f"Dataset：{error}")
            if self.tensorboard is not None:
                try:
                    self.tensorboard.close()
                except BaseException as error:
                    closing_errors.append(f'TensorBoard：{error}')
            if self.async_validator is not None:
                try:
                    # 验证消费者排空持久队列后自行退出；本训练线程不 join。
                    self.async_validator.writer_released()
                    self.async_validator.close(wait=False)
                except BaseException as error:
                    closing_errors.append(f'独立验证队列：{error}')
            if self.logger is not None:
                if closing_errors:
                    try:
                        self.logger.write("资源关闭异常", errors=list(closing_errors))
                    except BaseException as error:
                        closing_errors.append(f"记录资源关闭异常：{error}")
                try:
                    self.logger.close()
                except BaseException as error:
                    closing_errors.append(f"日志文件：{error}")
            if restart_transaction is not None and not restart_transaction.committed:
                try:
                    restart_transaction.rollback()
                except BaseException as error:
                    closing_errors.append(f'重新训练回滚：{error}')
            if self.lock is not None:
                try:
                    self.lock.close()
                except BaseException as error:
                    closing_errors.append(f"输出文件锁：{error}")
            self.last_batch, self.last_output = None, None
            for error in closing_errors:
                print(f"资源关闭异常：{error}", file=sys.stderr, flush=True)
            if closing_errors and sys.exc_info()[0] is None:
                raise RuntimeError('训练资源未完整关闭：' + '；'.join(closing_errors))


def _dry_run(config: Config, resume: str | Path | None) -> dict[str, Any]:
    """无数据可查参数；缺失身份表仅此处占位，不写 checkpoint 或更新参数。"""
    paths = _mapping_paths(config)
    base = contained_path(config.training.prepared_dir)
    placeholders = {"vocabulary": {"<pad>": 0, "<dry_run_phone>": 1},
                    "speakers": {"<dry_run_singer>": 0}, "languages": {"<dry_run_language>": 0}}
    checkpoint = read_checkpoint(resume) if resume is not None else None
    if checkpoint is not None:
        if (config_from_dict(checkpoint["config"]).to_dict() != config.to_dict()
                or checkpoint["registry_hash"] != registry_hash(config.model.registration_control_revision)):
            raise CheckpointError("dry-run 恢复文件的配置或 registry 与当前工程不一致")
    tables, provisional = {}, []
    for name, path in paths.items():
        if path.is_file():
            tables[name] = _read_table(path, name)
            if checkpoint is not None and tables[name] != checkpoint[name]:
                raise CheckpointError(f"dry-run 的 {name} 与 checkpoint 不一致")
        elif checkpoint is not None:
            tables[name] = checkpoint[name]
        else:
            tables[name] = placeholders[name]
            provisional.append(name)
    with preserve_rng_state(), torch.device("cpu"):
        _seed_everything(config.training.seed)
        model = _new_model(config, tables)
        if checkpoint is not None:
            _validate_weights(checkpoint["model"], model.state_dict(), "model")
            model.load_state_dict(checkpoint["model"], strict=True)
            if checkpoint["ema"] is not None:
                _validate_weights(checkpoint["ema"], model.state_dict(), "EMA")
                model.load_state_dict(checkpoint["ema"], strict=True)
        from training.transfer import initialize_transfer
        value = config.training
        if provisional and value.finetune_enabled and checkpoint is None:
            raise ValueError('微调dry-run需要真实音素/歌手/语言映射表，不能按占位身份迁移')
        transfer = initialize_transfer(model,
            value.finetune_ckpt_path if value.finetune_enabled and checkpoint is None else None,
            tables=tables, ignored_params=value.finetune_ignored_params
                if value.finetune_enabled and checkpoint is None else (),
            strict_shapes=value.finetune_strict_shapes,
            use_ema=value.finetune_use_ema if value.finetune_enabled and checkpoint is None else False,
            frozen_params=value.frozen_params, freezing_enabled=value.freezing_enabled, dry_run=True)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        trainable = transfer['freezing']['trainable_numel']
    files = [*paths.values(), base / "train.jsonl", base / "valid.jsonl"]
    if config.task == 'variance' or (config.task == 'acoustic' and config.loss.waveform > 0.
                                     and value.acoustic_condition_mode != 'embedded'):
        files.append(base / config.analysis.filename)
    if config.task == 'acoustic' and value.acoustic_condition_mode == 'embedded':
        files.append(base / 'features.data')
    if config.training.variance_checkpoint is not None:
        files.append(contained_path(config.training.variance_checkpoint))
    return {"event": "dry-run 完成", "task": config.task, "dry_run": True, "optimizer_created": False,
            "optimizer_steps": 0, "parameters": parameters, "trainable_parameters": trainable,
            "model_device": "cpu", "configured_device": config.training.device,
            "configured_precision": config.training.precision,
            "control_semantics": CONTROL_SEMANTICS,
            'transfer': transfer,
            "identity_table_sizes": {name: len(table) for name, table in tables.items()},
            "provisional_tables": provisional, "parameter_count_is_provisional": bool(provisional),
            "data_files_present": {_relative(path): path.is_file() for path in files},
            "resume_weights_checked": checkpoint is not None,
            "training_state_and_data_fingerprint_checked": False,
            "note": "仅检查配置、文件存在和模型参数；占位表不代表真实词表，未运行前向、预处理或训练"}


def run_training(config: Config, resume: str | Path | None = None, *, dry_run: bool = False,
                 restart: bool = False, loader_workers: int | None = None,
                 waveform_samples: int | None = None) -> dict[str, Any]:
    """统一入口：dry_run 没有 optimizer、输出目录创建或数据加工副作用。"""
    _validate_config(config)
    # 新训练明确读取YAML的已采用辅助抽样，不依赖一次性的研究启动参数。
    # 严格恢复仍交由restore_policy消费checkpoint内的原策略；旧缺省继续全量。
    from training.waveform_sampling import resolve_sample_size
    waveform_samples = resolve_sample_size(config, resume=resume, explicit=waveform_samples)
    if loader_workers is not None and (type(loader_workers) is not int
            or not config.training.min_workers <= loader_workers <= config.training.max_workers):
        raise ValueError('--loader_workers 必须介于 training.min_workers 和 training.max_workers')
    from training.restart import validate_start_modes, restart_plan
    validate_start_modes(restart=restart, resume=resume, finetune_enabled=config.training.finetune_enabled)
    if resume is not None:
        contained_path(resume)
    if dry_run:
        report = _dry_run(config, resume)
        if restart:
            report['restart_plan'] = restart_plan(config.training.output_dir)
        return report
    from training.distributed import launch, requested_processes
    if int(os.environ.get('WORLD_SIZE', '1')) == 1 and requested_processes(config) > 1:
        if waveform_samples:
            raise ValueError('当前波形抽样候选尚未验收DDP，拒绝自动启用')
        return launch(config, resume, restart, loader_workers=loader_workers)
    distributed = DistributedContext(config)
    try:
        # 数据只做完整性验收，不会重新提取Mel或RMVPE；各rank自行核固定清单。
        with Progress(total=None, desc='训练启动：预处理数据完整性检查', unit='阶段'):
            prepared = inspect_prepared_data(config)
        runner = TrainingRunner(config, prepared, distributed, loader_workers=loader_workers,
                                waveform_samples=waveform_samples)
        return runner.run(resume, restart=restart)
    finally:
        distributed.close()
