"""训练状态的安全序列化、同目录原子提交与严格恢复辅助函数。

这里只保存普通容器、基本类型和 Tensor；加载始终显式使用 weights_only=True。
checkpoint 的业务兼容性和实际可加载性由 runner 提供的 validator 再检查。
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Iterator
import hashlib
import json
import math
import os
import random
import re
import uuid

import numpy as np
import torch

from basics.config import PROJECT_ROOT, project_path

FORMAT_VERSION = 1
_CHECKPOINT_NAME = re.compile(r"^step_(\d{9,})_([0-9a-f]{32})\.pt$")
Validator = Callable[[dict[str, Any]], None]


class CheckpointError(RuntimeError):
    """状态损坏、契约不一致或提交失败，调用者不得降级为宽松加载。"""


def stable_hash(value: Any) -> str:
    """JSON 规范化摘要；不依赖字典插入顺序，不允许 NaN/Infinity。"""
    data = json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    """流式读取，不把大型 checkpoint 或特征文件一次放进内存。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def contained_path(value: str | Path) -> Path:
    """所有训练产物和恢复入口必须是项目内相对路径，含 Windows drive 检查。"""
    text = str(value)
    windows = PureWindowsPath(text)
    if not text or windows.drive or windows.root or windows.is_absolute() or Path(text).is_absolute():
        raise ValueError(f"训练路径必须是项目内相对路径：{text!r}")
    result = project_path(text, output=True)
    if result == PROJECT_ROOT:
        raise ValueError("训练产物不能直接使用项目根目录")
    return result


def cpu_tree(value: Any) -> Any:
    """断开计算图并建立 CPU 快照，拒绝意外混入可执行的 Python 对象。"""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True)
    if value is None or type(value) in (str, bool, int, float, bytes):
        return value
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if type(key) not in (str, int):
                raise TypeError(f"checkpoint 字典键必须是字符串或整数：{type(key).__name__}")
            result[key] = cpu_tree(item)
        # state_dict 的版本元数据也是基本容器，不能在快照时丢失。
        if hasattr(value, "_metadata"):
            from collections import OrderedDict
            ordered = OrderedDict(result)
            ordered._metadata = cpu_tree(value._metadata)
            return ordered
        return result
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    raise TypeError(f"checkpoint 不接受 {type(value).__name__}；请显式转换为基本类型或 Tensor")


def capture_rng_state() -> dict[str, Any]:
    """NumPy MT19937 的 uint32 ndarray 转成 int64 Tensor，避免 pickle 白名单。"""
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {"algorithm": str(algorithm),
                  "keys": torch.from_numpy(keys.astype(np.int64, copy=True)),
                  "position": int(position), "has_gauss": int(has_gauss),
                  "cached_gaussian": float(cached_gaussian)},
        "torch": torch.get_rng_state().clone(),
        "cuda": ([state.cpu().clone() for state in torch.cuda.get_rng_state_all()]
                 if torch.cuda.is_initialized() else []),
    }


def validate_rng_state(state: dict[str, Any], *, check_cuda: bool = True) -> None:
    """使用独立 RNG 验证状态，不消耗正在训练的随机流。"""
    if not isinstance(state, dict) or set(state) != {"python", "numpy", "torch", "cuda"}:
        raise CheckpointError("随机状态字段不完整")
    try:
        random.Random().setstate(state["python"])
        value = state["numpy"]
        keys = value["keys"]
        if (not isinstance(keys, torch.Tensor) or keys.dtype != torch.int64
                or tuple(keys.shape) != (624,) or bool((keys < 0).any())
                or bool((keys > 2**32 - 1).any()) or value["algorithm"] != "MT19937"
                or type(value["position"]) is not int or not 0 <= value["position"] <= 624
                or type(value["has_gauss"]) is not int or value["has_gauss"] not in (0, 1)
                or not math.isfinite(value["cached_gaussian"])):
            raise ValueError("NumPy MT19937 状态无效")
        np.random.RandomState().set_state((value["algorithm"], keys.cpu().numpy().astype(np.uint32),
                                          value["position"], value["has_gauss"], value["cached_gaussian"]))
        cpu = state["torch"]
        if not isinstance(cpu, torch.Tensor) or cpu.dtype != torch.uint8 or cpu.ndim != 1:
            raise ValueError("Torch CPU RNG 状态无效")
        torch.Generator(device="cpu").set_state(cpu.cpu())
        cuda = state["cuda"]
        if not isinstance(cuda, list):
            raise ValueError("CUDA RNG 状态必须是列表")
        for item in cuda:
            if not isinstance(item, torch.Tensor) or item.dtype != torch.uint8 or item.ndim != 1:
                raise ValueError("CUDA RNG 状态无效")
        if check_cuda and cuda:
            if not torch.cuda.is_available() or len(cuda) != torch.cuda.device_count():
                raise ValueError("恢复要求 CUDA 可用且可见设备数量与保存时一致")
            for index, item in enumerate(cuda):
                torch.Generator(device=f"cuda:{index}").set_state(item.cpu())
    except (TypeError, ValueError, KeyError, RuntimeError) as error:
        raise CheckpointError(f"随机状态不能恢复：{error}") from error


def restore_rng_state(state: dict[str, Any]) -> None:
    """调用前先完成组件加载；最后恢复 RNG，抵消模型重建和预检消耗。"""
    validate_rng_state(state)
    value = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((value["algorithm"], value["keys"].cpu().numpy().astype(np.uint32),
                         value["position"], value["has_gauss"], value["cached_gaussian"]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


@contextmanager
def preserve_rng_state() -> Iterator[None]:
    """验证、构建 CPU 预检副本等操作不能改变训练随机轨迹。"""
    state = capture_rng_state()
    try:
        yield
    finally:
        restore_rng_state(state)


def _check_metadata(metadata: dict[str, Any], expected: dict[str, Any]) -> None:
    """同时检查内部摘要和当前工程契约，不能以新配置覆盖旧模型静默继续。"""
    try:
        for key in ("config", "registry"):
            if stable_hash(metadata[key]) != metadata[f"{key}_hash"]:
                raise CheckpointError(f"checkpoint 的 {key} 摘要不一致")
        tables = metadata["vocabularies"]
        if set(tables) != {"vocabulary", "speakers", "languages"}:
            raise CheckpointError("checkpoint 缺少完整词表/身份表")
        if {name: stable_hash(table) for name, table in tables.items()} != metadata["vocabulary_hashes"]:
            raise CheckpointError("checkpoint 词表摘要不一致")
        data = dict(metadata["data"])
        fingerprint = data.pop("fingerprint")
        if stable_hash(data) != fingerprint:
            raise CheckpointError("checkpoint 数据指纹不一致")
        # GPU型号、实时资源和rank0所在设备属于执行观测，不是模型/数据契约。
        # 允许在相同拓扑及训练配置下换显卡；调用方必须记录两次执行画像。
        differences = [key for key in sorted(set(metadata) | set(expected)) if key != 'execution'
                       if stable_hash(metadata.get(key)) != stable_hash(expected.get(key))]
        if 'config' in differences and {'config', 'config_hash'} <= set(differences):
            # 新增字段若补上旧行为的默认值，快照仍可恢复。先核对旧摘要，
            # 再要求归一配置整体相同；阈值、声源方程或实际训练目标改变均拒绝继续。
            from basics.config import config_from_dict
            old = config_from_dict(metadata['config'])
            new = config_from_dict(expected['config'])
            if (old.to_dict() == new.to_dict()
                    and stable_hash(expected['config']) == expected['config_hash']):
                differences = [key for key in differences if key not in ('config', 'config_hash')]
        if differences:
            raise CheckpointError("恢复契约不匹配：" + ", ".join(differences)
                                  + "。请使用完全一致的数据、模型、音频、registry、词表和训练配置")
    except (KeyError, TypeError, ValueError) as error:
        raise CheckpointError(f"checkpoint 元信息无效：{error}") from error


def _check_payload(payload: Any, expected: dict[str, Any], validator: Validator) -> None:
    if not isinstance(payload, dict) or payload.get("format_version") != FORMAT_VERSION:
        raise CheckpointError("不支持此 checkpoint 格式")
    if payload.get("kind") != "training":
        raise CheckpointError("诊断快照不可作为训练断点恢复")
    if type(payload.get("step")) is not int or payload["step"] < 0:
        raise CheckpointError("checkpoint 步数无效")
    _check_public_payload(payload)
    _check_metadata(payload.get("metadata", {}), expected)
    validate_rng_state(payload.get("rng", {}))
    # validator 必须实际 strict 加载 CPU 模型、优化器、EMA、scaler 和调度器。
    with preserve_rng_state():
        validator(payload)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    """同目录唯一临时文件，flush + fsync 后再替换索引。"""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        with temporary.open(encoding="utf-8") as handle:
            if json.load(handle) != value:
                raise CheckpointError("临时 JSON 回读不一致")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _check_public_payload(payload: Any) -> None:
    """推理和训练共享的稳定根键；EMA 权重必须是扁平的完整 state_dict。"""
    if not isinstance(payload, dict) or payload.get("format_version") != FORMAT_VERSION:
        raise CheckpointError("不支持此 checkpoint 格式")
    if payload.get("kind") != "training":
        raise CheckpointError("诊断快照不可用于推理或训练恢复")
    required = {"model", "ema", "config", "vocabulary", "speakers", "languages", "registry_hash", "step", "metadata"}
    if required - set(payload):
        raise CheckpointError(f"checkpoint 缺少公共根键：{sorted(required - set(payload))}")
    if type(payload["step"]) is not int or payload["step"] < 0:
        raise CheckpointError("checkpoint 步数无效")
    from basics.controls import registry, registry_hash, require_registration_compatible
    model_config = payload.get('config', {}).get('model', {})
    if (type(model_config.get('registration_control_revision')) is not int
            or model_config['registration_control_revision'] != 2 or payload.get('registry_hash') != registry_hash()):
        raise CheckpointError('新正式程序只接受显式registration_control_revision=2的checkpoint；旧声库请使用2.3.5')
    metadata = payload["metadata"]
    if isinstance(metadata, dict) and metadata.get('registry') != registry():
        raise CheckpointError('checkpoint声区注册表不是新正式revision2合同')
    if not isinstance(metadata, dict):
        raise CheckpointError("checkpoint metadata 必须是映射")
    require_registration_compatible(metadata.get('registration_control'))
    from modules.neural.registration_contract import validate_registration_weights
    for key in ('model', 'ema'):
        if payload.get(key) is not None:
            validate_registration_weights(payload[key])
    _check_metadata(metadata, metadata)
    for key in ("config", "registry_hash"):
        if stable_hash(payload[key]) != stable_hash(metadata[key]):
            raise CheckpointError(f"公共根键 {key} 与 metadata 不一致")
    for key in ("vocabulary", "speakers", "languages"):
        table = payload[key]
        if (not isinstance(table, dict) or len(table) < (2 if key == "vocabulary" else 1)
                or any(not isinstance(symbol, str) or not symbol or type(index) is not int
                       for symbol, index in table.items())
                or sorted(table.values()) != list(range(len(table)))
                or stable_hash(table) != stable_hash(metadata["vocabularies"][key])):
            raise CheckpointError(f"公共根键 {key} 与身份契约不一致")
    model = payload["model"]
    if not isinstance(model, dict) or not model:
        raise CheckpointError("model 必须是非空 state_dict")
    for name, value in model.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise CheckpointError("model 必须是 {参数名:Tensor}")
        if (torch.is_floating_point(value) or torch.is_complex(value)) and not bool(torch.isfinite(value).all()):
            raise CheckpointError(f"model.{name} 含非有限值")
    ema = payload["ema"]
    if ema is not None:
        if not isinstance(ema, dict) or set(ema) != set(model):
            raise CheckpointError("ema 必须为完整扁平 state_dict 或 None")
        for name, value in ema.items():
            if (not isinstance(value, torch.Tensor) or value.shape != model[name].shape
                    or value.dtype != model[name].dtype or value.layout != model[name].layout
                    or ((torch.is_floating_point(value) or torch.is_complex(value))
                        and not bool(torch.isfinite(value).all()))):
                raise CheckpointError(f"ema.{name} 的形状/类型/数值无效")


def read_checkpoint(path: str | Path) -> dict[str, Any]:
    """只读推理入口，接受项目内相对 .pt/latest.json；所有 Tensor 映射到 CPU。

    校验格式、索引摘要、公共根键和元信息内部一致性，不恢复 RNG/优化器。
    推理调用方仍须用 Config 重建模型并 strict=True 加载 ema 或 model。
    真正续训必须调用 CheckpointManager.load，完成当前数据与全部组件预检。
    """
    source = contained_path(path)
    expected_hash = None
    expected_step = None
    if source.suffix.lower() == ".json":
        with source.open(encoding="utf-8") as handle:
            index = json.load(handle)
        if not isinstance(index, dict):
            raise CheckpointError("latest.json 必须是 JSON 映射")
        name = index.get("checkpoint", "")
        if (index.get("format_version") != FORMAT_VERSION or not isinstance(name, str)
                or not _CHECKPOINT_NAME.fullmatch(name) or Path(name).name != name):
            raise CheckpointError("latest.json 的 checkpoint 文件名或版本无效")
        candidate = (source.parent / name).resolve()
        if candidate.parent != source.parent.resolve() or not candidate.is_relative_to(PROJECT_ROOT):
            raise CheckpointError("latest.json 指向项目外或其它目录")
        source = candidate
        expected_hash = index.get("sha256")
        expected_step = index.get("step")
        if (not isinstance(expected_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_hash)
                or type(expected_step) is not int or expected_step < 0):
            raise CheckpointError("latest.json 缺少有效摘要或步数")
    if source.suffix.lower() != ".pt" or not source.is_file():
        raise CheckpointError(f"checkpoint 文件不存在或不是 .pt：{source.relative_to(PROJECT_ROOT)}")
    # 从同一打开的句柄计算摘要与加载，避免索引校验后路径被原子替换。
    with source.open("rb") as handle:
        if expected_hash is not None:
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
            if digest.hexdigest() != expected_hash:
                raise CheckpointError("checkpoint 文件 SHA256 与 latest.json 不一致")
            handle.seek(0)
        payload = torch.load(handle, map_location="cpu", weights_only=True)
    _check_public_payload(payload)
    if expected_step is not None and payload["step"] != expected_step:
        raise CheckpointError("latest.json 步数与 checkpoint 不一致")
    return payload


def validate_retention_policy(policy: Any) -> tuple[int, int, int]:
    """只接受明确的保留字段；拒绝布尔值、负数、缺键及未知键。"""
    keys = {'schema', 'keep_checkpoints', 'permanent_ckpt_start', 'permanent_ckpt_interval'}
    if (not isinstance(policy, dict) or set(policy) != keys
            or policy['schema'] != 'chaosinger.checkpoint_retention.v1'):
        raise CheckpointError('检查点保留策略格式无效')
    keep, start, interval = (policy[key] for key in
                             ('keep_checkpoints', 'permanent_ckpt_start', 'permanent_ckpt_interval'))
    if (any(type(value) is not int for value in (keep, start, interval))
            or keep < 1 or start < 0 or interval < 0):
        raise CheckpointError('保留数量必须是正整数，永久起点/间隔必须是非负整数')
    return keep, start, interval


class CheckpointManager:
    """只管理自身命名的 checkpoint；load 只读，save 完整提交后才清理。"""

    def __init__(self, output_dir: str | Path, keep_checkpoints: int = 5,
                 permanent_ckpt_start: int = 10000, permanent_ckpt_interval: int = 10000,
                 *, use_runtime_retention: bool = False):
        self.output_dir = contained_path(output_dir)
        if type(keep_checkpoints) is not int or keep_checkpoints < 1:
            raise ValueError("keep_checkpoints 必须是正整数")
        self.keep_checkpoints = keep_checkpoints
        if (type(permanent_ckpt_start) is not int or permanent_ckpt_start < 0
                or type(permanent_ckpt_interval) is not int or permanent_ckpt_interval < 0):
            raise ValueError('永久检查点起点/间隔必须是非负整数；间隔 0 表示关闭')
        self.permanent_ckpt_start = permanent_ckpt_start
        self.permanent_ckpt_interval = permanent_ckpt_interval
        # 仅正式训练的管理器读取运维覆盖。扩训/迁移事务会显式提高保留数
        # 来保证失败可回滚，不能让 retention.json 越过它们的禁删边界。
        if type(use_runtime_retention) is not bool:
            raise ValueError('use_runtime_retention 必须是布尔值')
        self.use_runtime_retention = use_runtime_retention

    def _retention_policy(self) -> tuple[int, int, int]:
        """保存数量是运维策略，独立于模型/优化器/RNG 的严格恢复契约。

        已有实验可显式写 retention.json 更换策略；每次新断点完整提交后
        再读取，因此下次清理即可生效，无需改写任何已保存 PT 或配置摘要。
        文件缺失时仍使用该实验原先的配置，不静默升级历史实验的规则。
        """
        path = self.output_dir / 'retention.json'
        if path.is_symlink():
            raise CheckpointError('retention.json 不能是符号链接')
        try:
            with path.open(encoding='utf-8') as handle:
                def unique(pairs):
                    result = {}
                    for key, value in pairs:
                        if key in result:
                            raise CheckpointError('retention.json 含重复字段')
                        result[key] = value
                    return result
                policy = json.load(handle, object_pairs_hook=unique)
        except FileNotFoundError:
            return self.keep_checkpoints, self.permanent_ckpt_start, self.permanent_ckpt_interval
        return validate_retention_policy(policy)

    def set_retention(self, keep_checkpoints: int, permanent_ckpt_start: int,
                      permanent_ckpt_interval: int) -> dict[str, Any]:
        """只原子发布保留策略；不立即删除文件，不改变 latest 或任何训练状态。"""
        policy = {'schema': 'chaosinger.checkpoint_retention.v1',
                  'keep_checkpoints': keep_checkpoints,
                  'permanent_ckpt_start': permanent_ckpt_start,
                  'permanent_ckpt_interval': permanent_ckpt_interval}
        validate_retention_policy(policy)
        if not self.output_dir.is_dir():
            raise FileNotFoundError('保留策略只能写入已存在的实验目录')
        path = self.output_dir / 'retention.json'
        if path.is_symlink():
            raise CheckpointError('retention.json 不能是符号链接')
        _atomic_json(path, policy)
        return policy

    def load(self, path: str | Path, *, expected_metadata: dict[str, Any],
             validator: Validator) -> dict[str, Any]:
        """训练入口：先安全读取，再严格比较契约并实际预检全部组件。"""
        payload = read_checkpoint(path)
        _check_payload(payload, expected_metadata, validator)
        return payload

    def save(self, payload: dict[str, Any], *, expected_metadata: dict[str, Any],
             validator: Validator) -> dict[str, Any]:
        """新产物验证失败时保留旧 latest/旧断点，不执行任何保留数量清理。"""
        # 在创建文件之前确认当前状态本身合法，快照不保留 GPU 引用或计算图。
        snapshot = cpu_tree(payload)
        _check_public_payload(snapshot)
        _check_metadata(snapshot["metadata"], expected_metadata)
        saved_step = snapshot["step"]
        self.output_dir.mkdir(parents=True, exist_ok=True)
        target = self.output_dir / f"step_{snapshot['step']:09d}_{uuid.uuid4().hex}.pt"
        temporary = target.with_name(f".{target.name}.tmp")
        try:
            with temporary.open("xb") as handle:
                torch.save(snapshot, handle)
                handle.flush()
                os.fsync(handle.fileno())
            del snapshot
            with temporary.open("rb") as handle:
                reread = torch.load(handle, map_location="cpu", weights_only=True)
            _check_payload(reread, expected_metadata, validator)
            del reread
            digest = file_sha256(temporary)
            os.replace(temporary, target)
            index = {"format_version": FORMAT_VERSION, "checkpoint": target.name,
                     "sha256": digest, "step": saved_step}
            _atomic_json(self.output_dir / "latest.json", index)
        finally:
            temporary.unlink(missing_ok=True)
        # 索引替换是提交点；此前的任何异常都不会触发旧产物删除。
        cleanup_errors = self._prune(target)
        return {"path": target.relative_to(PROJECT_ROOT).as_posix(), "sha256": digest,
                "step": saved_step, "cleanup_errors": cleanup_errors}

    def _prune(self, committed: Path) -> list[str]:
        try:
            keep, permanent_start, permanent_interval = (
                self._retention_policy() if self.use_runtime_retention else
                (self.keep_checkpoints, self.permanent_ckpt_start, self.permanent_ckpt_interval))
        except (OSError, ValueError, CheckpointError) as error:
            # 新 PT/索引已经通过原子提交。运维文件损坏时宁可不删，不能让
            # 错误类型、半写文件或重复键触发过度清理，也不能把训练判为失败。
            return [f'新断点已提交，保留策略无效，本次不清理：{error}']
        try:
            candidates = [path for path in self.output_dir.iterdir()
                          if _CHECKPOINT_NAME.fullmatch(path.name) and path.is_file() and not path.is_symlink()]
            candidates.sort(key=lambda path: (path.stat().st_mtime_ns, path.name), reverse=True)
        except OSError as error:
            return [f"新断点已提交，枚举旧断点失败：{error}"]
        retained = {committed}
        # 始终优先保留当前 latest，恢复旧步数再保存时也不能误删它。
        for path in candidates:
            if len(retained) >= keep:
                break
            retained.add(path)
        # 永久里程碑不占用最近 N 份的额度；先提交并验证新断点才会进入这里。
        if permanent_interval:
            for path in candidates:
                step = int(_CHECKPOINT_NAME.fullmatch(path.name)[1])
                if step > 0 and step >= permanent_start and step % permanent_interval == 0:
                    retained.add(path)
        errors = []
        for path in candidates:
            if path not in retained:
                try:
                    if path.resolve().parent != self.output_dir:
                        raise CheckpointError("清理候选逃离输出目录")
                    path.unlink()
                except (OSError, CheckpointError) as error:
                    errors.append(f"清理 {path.name} 失败：{error}")
        return errors

    def save_diagnostic(self, payload: dict[str, Any]) -> str:
        """失败现场单独保存，允许非有限 Tensor，不覆盖 latest，也不参与保留清理。"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        target = self.output_dir / f"diagnostic_{uuid.uuid4().hex}.pt"
        temporary = target.with_name(f".{target.name}.tmp")
        snapshot = cpu_tree({**payload, "format_version": FORMAT_VERSION,
                             "kind": "diagnostic", "resumable": False})
        try:
            with temporary.open("xb") as handle:
                torch.save(snapshot, handle)
                handle.flush()
                os.fsync(handle.fileno())
            with temporary.open("rb") as handle:
                checked = torch.load(handle, map_location="cpu", weights_only=True)
            if checked.get("kind") != "diagnostic" or checked.get("resumable") is not False:
                raise CheckpointError("诊断快照回读失败")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return target.relative_to(PROJECT_ROOT).as_posix()
