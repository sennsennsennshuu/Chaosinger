"""v3 共用三条原录音 test_only 夹具；仅准备文件，绝不加载模型。

所有真实门禁统一调用本模块，不能各自新增 WAV、副本或读取 v2 缓存。固定来源为
中文 opencpop、日文 Amaboshi 与 Myun 双声道各一条。原 WAV 逐字节复制，配套
CSV 仅提取对应原行；自动标注仍仅接收 WAV，不能用该行替代真实 ASR。
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from uuid import uuid4

from filelock import FileLock
import soundfile as sf

from basics.config import PROJECT_ROOT

FIXTURE_ROOT = Path('artifacts/v3/test_only/original_recordings')
SOURCE_ROOT = Path('data/full_label')
# 密封历史回执与原行CSV逐字节固定；frozen只改变外部源检查策略，不能改这些基线。
ORIGIN_SHA256 = "23326c557747ba21c0943afe086bb17a6b46b6f91912f7904671ec43a2bc1a03"
SEALED_CSV_SHA256 = {
    "asr_zh": "ba1688527cd6602fb3615e0c45a5f1289a10a53d02589d50be3c5bf21b351593",
    "asr_ja": "0428819abaee4fc357ddd3e62b698fba4999caec60226a1aad05d56666a0967f",
    "myun_stereo": "28cda2fb37445735158191928dac0bae1637e1b5643b65336f080d87e42e23bf",
}
FIXTURE_MODE_ENV = "CHAOSINGER_V3_ORIGINAL_FIXTURE_MODE"


def fixture_mode():
    """只允许显式strict/frozen；省略时严格要求实时源目录仍等于历史快照。"""
    value = os.environ.get(FIXTURE_MODE_ENV, "strict")
    if value not in ("strict", "frozen"):
        raise ValueError(FIXTURE_MODE_ENV + "只接受strict或frozen")
    return value


# 固定白名单是全套门禁共享的总预算；禁止运行时自动挑选或回退到其它语料。
ORIGINALS = (
    {'role': 'asr_zh', 'dataset_name': 'opencpop', 'speaker': 'opencpop', 'language': 'zh',
     'name': '2009000340', 'track': 'no_label', 'channels': 1, 'channel_policy': 'reject'},
    {'role': 'asr_ja', 'dataset_name': 'Amaboshi_CipherDB2', 'speaker': 'Amaboshi_CipherDB2',
     'language': 'ja', 'name': 'carnation_no_kawarini_0005', 'track': 'full_label',
     'channels': 1, 'channel_policy': 'reject'},
    {'role': 'myun_stereo', 'dataset_name': 'Myun_soft', 'speaker': 'Myun_soft', 'language': 'ja',
     'name': '5GIRAFFE BLUES_33', 'track': 'full_label', 'channels': 2, 'channel_policy': 'mean'},
)


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _file_identity(path):
    stat = Path(path).stat()
    return {'sha256': _sha(path), 'size_bytes': stat.st_size,
            'mtime_ns': stat.st_mtime_ns, 'ctime_ns': stat.st_ctime_ns}


def _write(path, payload):
    """只写项目 artifacts 内的普通文件；内容一致时保留现有副本，支持安全重跑。"""
    path = Path(path)
    if path.is_absolute() or not path.is_relative_to(FIXTURE_ROOT) or '..' in path.parts:
        raise ValueError('夹具输出只能是统一 test_only 根内的相对路径')
    current = Path('.')
    for part in path.parts:
        current /= part
        if current.is_symlink() or current.is_junction():
            raise ValueError('夹具输出路径不允许目录链接或符号链接')
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f'已有原音夹具内容变化，拒绝覆盖：{path.as_posix()}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + '.' + uuid4().hex + '.partial')
    try:
        with temporary.open('xb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_receipt():
    path = FIXTURE_ROOT / 'origin.json'
    if _sha(path) != ORIGIN_SHA256:
        raise ValueError("密封origin SHA变化，禁止重签、覆盖或降低验证")
    receipt = json.loads(path.read_text(encoding='utf-8'))
    if (receipt.get("schema_version") != 3 or receipt.get("fixture_root") != FIXTURE_ROOT.as_posix()
            or receipt.get("unique_original_wav_count") != 3
            or receipt.get('test_only') is not True or len(receipt.get('items', [])) != len(ORIGINALS)):
        raise ValueError('统一原音夹具回执无效或数量超限')
    for item, original in zip(receipt['items'], ORIGINALS):
        if any(item.get(key) != value for key, value in original.items()):
            raise ValueError('原音夹具身份偏离固定白名单')
        expected = SOURCE_ROOT / original['dataset_name'] / 'raw/wavs' / (original['name'] + '.wav')
        copied = FIXTURE_ROOT / original['track'] / original['dataset_name'] / 'raw/wavs' / expected.name
        if item['source_audio'] != expected.as_posix() or item['copied_audio'] != copied.as_posix():
            raise ValueError('原音夹具回执包含白名单之外的来源或副本路径')
        expected_csv = SOURCE_ROOT / original['dataset_name'] / 'raw/transcriptions.csv'
        if item['source_csv'] != expected_csv.as_posix():
            raise ValueError('原标注路径偏离白名单')
    return receipt


def verify_original_fixtures():
    """始终校验密封origin、三条WAV与CSV；frozen单列外部源更新，不回写基线。

    strict是默认模式，外部源SHA/size/mtime/ctime任一变化仍失败。
    frozen只验收不可变测试副本，不能据此宣称当前正式数据目录未变化。
    返回值中的mode/scope/external_source_updates只在内存构造，不写origin。
    """
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise RuntimeError("请从当前项目根调用统一原音夹具")
    mode = fixture_mode()
    receipt = _load_receipt()
    expected_copies, expected_csvs, updates = set(), set(), []
    for item in receipt["items"]:
        copied = Path(item["copied_audio"])
        current = Path(".")
        for part in copied.parts:
            current /= part
            if current.is_symlink() or current.is_junction():
                raise ValueError("密封副本路径不能包含链接")
        if _sha(copied) != item["source_identity"]["sha256"]:
            raise AssertionError("原WAV副本SHA不一致：" + copied.as_posix())
        copied_csv = copied.parent.parent / "transcriptions.csv"
        if _sha(copied_csv) != SEALED_CSV_SHA256[item["role"]]:
            raise AssertionError("密封CSV副本SHA不一致：" + copied_csv.as_posix())
        with copied_csv.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            if (not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames))
                    or len(rows) != 1 or rows[0] != item["selected_row"]):
                raise AssertionError("密封CSV不再对应唯一原始标注行")
        info = sf.info(copied)
        if (info.frames != item["frames"] or info.samplerate != item["sample_rate"]
                or info.channels != item["channels"] or info.subtype != item["subtype"]):
            raise AssertionError("密封WAV格式偏离历史回执")
        expected_copies.add(copied.as_posix())
        expected_csvs.add(copied_csv.as_posix())
        for kind, field, identity_key in (("wav", "source_audio", "source_identity"),
                                           ("csv", "source_csv", "csv_identity")):
            try:
                actual = _file_identity(item[field])
                error = None
            except OSError as exc:
                actual, error = None, type(exc).__name__ + ": " + str(exc)
            if actual != item[identity_key]:
                change = {"role": item["role"], "kind": kind, "path": item[field],
                          "expected": deepcopy(item[identity_key]), "actual": actual}
                if error:
                    change["read_error"] = error
                updates.append(change)
    if {path.as_posix() for path in FIXTURE_ROOT.rglob("*.wav")} != expected_copies or len(expected_copies) != 3:
        raise AssertionError("统一夹具只能含固定三份原WAV")
    # 只约束原行CSV，不把测试生成的datasets.yaml等配置误当作原始标注。
    if {path.as_posix() for path in FIXTURE_ROOT.rglob("transcriptions.csv")} != expected_csvs:
        raise AssertionError("统一夹具CSV数量或路径偏离白名单")
    if mode == "strict" and updates:
        raise AssertionError("外部原始录音/CSV身份变化；strict禁止继续：" + updates[0]["path"])
    return {**deepcopy(receipt), "fixture_mode": mode,
            "scope": "immutable_test_copies_not_live_dataset" if mode == "frozen" else "live_sources_and_immutable_test_copies",
            "origin_sha256": ORIGIN_SHA256, "external_source_updates": updates,
            "copied_audio_verified": True, "copied_csv_verified": True}


def prepare_original_fixtures():
    """一次性准备三条完整原音和对应原 CSV 行；不运行 ASR/RMVPE/ORT/训练。"""
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise RuntimeError('请从 v3 工作根调用统一原音夹具')
    # 根目录也不能是外部 junction，避免相对路径写操作被重定向到旧工程。
    current = Path('.')
    for part in FIXTURE_ROOT.parts:
        current /= part
        if current.is_symlink() or current.is_junction():
            raise ValueError('统一夹具根不能包含目录链接')
    FIXTURE_ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(FIXTURE_ROOT / '.prepare.lock'), timeout=30):
        if (FIXTURE_ROOT / 'origin.json').exists():
            return verify_original_fixtures()
        # 首次准备只能从flash已封存的副本导入，禁止重新读取正在更新的原WAV/CSV。
        historical = Path("../v3-flash/artifacts/v3_flash/test_only/original_recordings")
        origin = historical / "origin.json"
        if _sha(origin) != "483a58451bddd50361e6ef86c5eec4207a1842bd67d83a63b535372dc5d7d65a":
            raise ValueError("flash历史origin不符，拒绝取用实时数据替代")
        document = json.loads(origin.read_text(encoding="utf-8"))
        by_role = {item["role"]: item for item in document["items"]}
        adapted = []
        for original in ORIGINALS:
            item = deepcopy(by_role[original["role"]])
            source_copy = Path("../v3-flash") / item["copied_audio"]
            source_csv = source_copy.parent.parent / "transcriptions.csv"
            if (_sha(source_copy) != item["source_identity"]["sha256"]
                    or _sha(source_csv) != SEALED_CSV_SHA256[item["role"]]):
                raise ValueError("flash历史WAV/CSV副本不符，拒绝导入")
            copied = FIXTURE_ROOT / original["track"] / original["dataset_name"] / "raw/wavs" / source_copy.name
            _write(copied, source_copy.read_bytes())
            _write(copied.parent.parent / "transcriptions.csv", source_csv.read_bytes())
            item.update(original)
            item["source_audio"] = (SOURCE_ROOT / original["dataset_name"] / "raw/wavs" / source_copy.name).as_posix()
            item["source_csv"] = (SOURCE_ROOT / original["dataset_name"] / "raw/transcriptions.csv").as_posix()
            item["copied_audio"] = copied.as_posix()
            adapted.append(item)
        document.update(fixture_root=FIXTURE_ROOT.as_posix(), items=adapted)
        payload = (json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
        if hashlib.sha256(payload).hexdigest() != ORIGIN_SHA256:
            raise ValueError("历史源根适配改变了密封来源内容")
        _write(FIXTURE_ROOT / "origin.json", payload)
        return verify_original_fixtures()


def original_item(role):
    """返回唯一指定角色的原音副本路径及可审计来源；禁止默认替换来源。"""
    items = prepare_original_fixtures()['items']
    selected = [item for item in items if item['role'] == role]
    if len(selected) != 1:
        raise ValueError('未知原录音门禁角色：' + str(role))
    return selected[0]


@contextmanager
def original_fixture_guard():
    """即使门禁中途报错，也按当前显式模式核验密封副本；不回写源文件或origin。"""
    receipt = prepare_original_fixtures()
    try:
        yield receipt
    finally:
        verify_original_fixtures()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args(argv)
    result = verify_original_fixtures() if args.verify_only else prepare_original_fixtures()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    main()
