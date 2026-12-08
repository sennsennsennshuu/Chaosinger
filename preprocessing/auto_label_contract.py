"""Vocal2Midi 自动标注的严格来源、原子提交与时轴合同。

只在显式 artifacts 输出目录发布结果；原录音和本地模型一律只读。
SHA 是内部复现证据，不作为训练标签，也不宣称识别准确率。
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
import hashlib
import json
import os
import uuid

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 3
UPSTREAM_COMMIT = "a83789da0f79e1a5998cca87d13e0a35de69fb0a"
STAGES = ("slicer", "asr", "tifa", "game", "word_note_alignment")


def canonical(value):
    """拒绝 NaN/Infinity，使相同合同在断点前后产生完全相同的摘要。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha256_file(path):
    """流式读取大于 4GB 的 GGUF，避免一次性复制到内存。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def relative_path(value, *, output=False):
    """所有公开路径相对当前项目；写入不允许越过真实 artifacts 边界。

    输入允许调用者显式指定只读 ../v2 原录音以完成门禁；不存在任何自动回退。
    真实路径检查同时阻止 ..、软链接或目录联接把产物带入旧版目录。
    """
    # 与 basics.config 同源固定项目根；外部 cwd 调用明确失败，不猜写入位置。
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise RuntimeError("请从 v3 项目根调用；禁止依赖其他 cwd 写出 artifacts")
    raw = str(value)
    windows = PureWindowsPath(raw)
    p = Path(raw.replace("\\", "/"))
    if "\x00" in raw or p.is_absolute() or p.drive or windows.drive or windows.root:
        raise ValueError(f"必须提供项目相对路径: {value}")
    if output and not p.resolve().is_relative_to((PROJECT_ROOT / "artifacts").resolve()):
        raise ValueError(f"产物仅允许写入 artifacts: {value}")
    return p


def atomic_bytes(path, data):
    """同目录临时文件、flush/fsync 和 replace；读者只看见完整旧版或新版。"""
    p = relative_path(path, output=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_json(path, value):
    atomic_bytes(path, canonical(value) + b"\n")


@contextmanager
def exclusive_run(path):
    """独占同一输出目录；不擅自接管他人进程或删除无法核实的旧锁。"""
    p = relative_path(path, output=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError as exc:
        raise RuntimeError(f"自动标注输出已被占用；请检查锁记录: {p}") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"pid": os.getpid()}, f)
        yield
    finally:
        p.unlink()


def save_stage(path, binding, data, files=()):
    """只有推理与输出均已完成，才原子发布可复用的阶段提交。"""
    payload = {"schema_version": 3, "binding": binding, "data": data,
               "files": {Path(p).as_posix(): sha256_file(p) for p in files}}
    payload["payload_sha256"] = digest(payload)
    atomic_json(path, payload)
    return data


def load_stage(path, binding):
    """内容与所有依赖逐字节核对；不信任单独的成功标志或文件存在性。"""
    p = relative_path(path, output=True)
    if not p.is_file():
        return None
    try:
        receipt = json.loads(p.read_text(encoding="utf-8"))
        if (not isinstance(receipt, dict) or type(receipt.get("schema_version")) is not int
                or not isinstance(receipt.get("files"), dict) or not isinstance(receipt.get("data"), dict)):
            return None
        checksum = receipt.pop("payload_sha256")
        if checksum != digest(receipt) or receipt["binding"] != binding or receipt["schema_version"] != 3:
            return None
        for name, expected in receipt["files"].items():
            f = relative_path(name, output=True)
            if not f.is_file() or sha256_file(f) != expected:
                return None
        return receipt["data"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def validate_events(events, duration, *, kind, require_closed=True):
    """音素和离散音符各自严格单调闭合，不允许 NaN、重叠或补造零时长。"""
    import math
    if not events or not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"{kind}: 空时轴或无效时长")
    cursor = 0.0
    for e in events:
        start, end = float(e["start"]), float(e["end"])
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValueError(f"{kind}: 事件必须是有限正时长")
        if start < cursor - 1e-7 or end > duration + 1e-7:
            raise ValueError(f"{kind}: 越界或重叠")
        if require_closed and abs(start - cursor) > 1e-7:
            raise ValueError(f"{kind}: 未闭合的时间缺口")
        if abs(float(e.get("duration", end - start)) - (end - start)) > 1e-7:
            raise ValueError(f"{kind}: 起止与时长不一致")
        cursor = end
    if require_closed and abs(cursor - duration) > 1e-7:
        raise ValueError(f"{kind}: 尾部未闭合")
