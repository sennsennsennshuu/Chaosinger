"""自动标注公开入口、逐图预检与版本绑定；包导入不会加载任何模型。

auto_label_dataset(dataset, auto_labeling, output_dir, *, stage='all') 返回普通字典。
stage可为pretrain/finetune（检查来源许可并跑全链）或五个推理阶段/all。
生成标准CSV、详细JSONL、内部SHA报告；Maxwell可使用返回的prepared_dataset接线。
"""
from __future__ import annotations

from basics.phonemes import (DEFAULT_GLOBAL_PHONEMES, normalize_phoneme_policy,
    validate_vocabulary, resolve_phoneme_key, normalize_phoneme_key)
from collections.abc import Mapping
from pathlib import Path
import csv
import importlib.metadata
import io
import json
import os
import re
import subprocess
import sys
import time

from preprocessing.auto_label_contract import (PROJECT_ROOT, STAGES, UPSTREAM_COMMIT,
    atomic_bytes, atomic_json, canonical, digest, exclusive_run, relative_path, sha256_file,
    load_stage, save_stage)
from preprocessing.dataset_config import (
    AUTO_LABELING_DEFAULTS as DEFAULTS, AUTO_LABELING_BUNDLES as BUNDLES,
    AUTO_LABELING_EXTRA as EXTRA, effective_auto_labeling)
from preprocessing.loudness import LOUDNESS_DEFAULTS, LOUDNESS_FIELDS


def normalize_options(auto_labeling, local_auto_labeling=None):
    """全局/条目完整合并；检查实际推理必需的运行库与统一词典契约。"""
    o = effective_auto_labeling(auto_labeling, local_auto_labeling)
    root = relative_path(o["checkpoint_root"])
    if not root.resolve().is_relative_to(PROJECT_ROOT / "checkpoints" / "vocal2midi2"):
        raise ValueError("Vocal2Midi模型仅允许本项目checkpoints/vocal2midi2")
    for key, suffix in BUNDLES.items():
        o.setdefault(key, (root / suffix).as_posix())
        p = relative_path(o[key])
        if not p.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"模型目录越出显式 checkpoint_root: {key}")
        o[key] = p.as_posix()
    if o["asr_engine"] == "qwen3" and not o.get("llama_runtime_dir"):
        # 明确选择实例上的独立 CUDA 库，路径随生效配置进入断点身份；
        # 不把这台机器编译的架构写入两端共享的 dataset.yaml。
        cuda_dir = os.environ.get("CHAOSINGER_QWEN_CUDA_RUNTIME") if o["device"] in ("gpu", "cuda") else None
        o["llama_runtime_dir"] = cuda_dir or (root / "llama_runtime").as_posix()
    if o.get("llama_runtime_dir"):
        o["llama_runtime_dir"] = relative_path(o["llama_runtime_dir"]).as_posix()
    policy = normalize_phoneme_policy(o)
    # 独立自动标注入口与 registry 采用同一显式 G2P 扩展集合，英文 _r 等真实
    # 音素不能靠丢标签或别名凑数；扩展内容本身也会进入 source_files SHA。
    external = {'zh': 'ds-zh-pinyin-lite.txt', 'ja': 'japanese_dict_full.txt', 'en': 'ds_cmudict-07b.txt'}
    for lang, name in external.items():
        if lang in policy['dictionaries']:
            file = (Path(o['tifa_model_dir']) / 'dictionaries' / name).as_posix()
            if file not in policy['dictionaries'][lang]:
                policy['dictionaries'][lang].append(file)
    policy = normalize_phoneme_policy(policy)
    for key in ('dictionaries', 'global_phonemes', 'merged_phoneme_groups'):
        o[key] = policy[key]
    canonical(o)
    return o


def _runtime_versions():
    """记录实际安装的发行包。ORT 的 CPU、CUDA 和 DirectML 包共用同一个导入名。"""
    versions = {}
    for package in ("numpy", "scipy", "soundfile", "librosa", "numba", "llvmlite", "PyYAML", "mido"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            raise RuntimeError(f"真实推理缺少依赖{package}；请在项目真实env按setup文档安装") from None
    # 仅识别实际安装的发行包，不把包名当成设备可用的证据；
    # 请求的后端仍由 model_preflight 检查 provider，推理时再实际创建会话。
    installed = {}
    for package in ("onnxruntime", "onnxruntime-gpu", "onnxruntime-directml"):
        try:
            installed[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    if not installed:
        raise RuntimeError("真实推理缺少依赖onnxruntime；请安装与目标设备匹配的发行包")
    return {**versions, **installed}


def model_preflight(auto_labeling, *, language="zh"):
    """逐图存在性、词表、原生库身份及全部实际资源SHA；不下载模型或运行推理。"""
    o = normalize_options(auto_labeling)
    import onnxruntime as ort
    if language not in ("zh", "ja", "en", "yue"):
        raise ValueError("必须显式声明zh/ja/en/yue语言")
    if o["device"] == "dml" and "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("显式请求DML但当前ORT没有DML provider，不静默改用CPU")
    if o["device"] in ("gpu", "cuda"):
        providers = ort.get_available_providers()
        if not any(p in providers for p in ("CUDAExecutionProvider", "DmlExecutionProvider")):
            raise RuntimeError("显式请求GPU但当前ORT没有CUDA/DML provider，不静默改用CPU")
    bundles = ["tifa_model_dir", "game_model_dir"]
    if language == "ja":
        bundles.append("kashi_model_dir")
    required = {
        "tifa_model_dir": [n + ".onnx" for n in ("spectrogram", "prepare", "score", "select", "model")] + ["config.json", "vocabulary.json"],
        "game_model_dir": [n + ".onnx" for n in ("encoder", "segmenter", "estimator", "dur2bd", "bd2dur")] + ["config.json"],
        "kashi_model_dir": ["model.onnx", "resources/lexicon.txz"],
    }
    if o["asr_engine"] == "qwen3":
        bundles.append("qwen_model_dir")
        required["qwen_model_dir"] = ["qwen3_asr_encoder_frontend.fp16.onnx", "qwen3_asr_encoder_backend.fp16.onnx", "qwen3_asr_llm.f16.gguf"]
    else:
        key = "pinyin_model_dir" if o["asr_engine"] == "pinyinASR" else "romaji_model_dir"
        bundles.append(key)
        required[key] = ["model.onnx", "pinyin_vocab.json" if key == "pinyin_model_dir" else "phoneme_vocab.json"]
    files = {}
    for key in bundles:
        folder = Path(o[key])
        for name in required[key]:
            p = folder / name
            if not p.is_file() or p.stat().st_size == 0:
                raise FileNotFoundError(f"缺少真实模型/图/词表: {p}")
        for p in sorted(folder.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".py"):
                if p.is_symlink() or not p.resolve().is_relative_to(Path(o["checkpoint_root"]).resolve()):
                    raise ValueError(f"模型资源不能通过链接逃逸: {p}")
                files[p.as_posix()] = sha256_file(p)
    # 默认G2P链构造需要中文/日文/英文资源，即使本句没有调用英文LSTM图。
    tifa = Path(o["tifa_model_dir"])
    for rel in ("dictionaries/ds-zh-pinyin-lite.txt", "dictionaries/japanese_dict_full.txt", "dictionaries/ds_cmudict-07b.txt",
                "assets/LstmG2p-Eng/config.json", "assets/LstmG2p-Eng/char.json", "assets/LstmG2p-Eng/phonemes.json"):
        if not (tifa / rel).is_file():
            raise FileNotFoundError(tifa / rel)
    runtime = None
    if o["asr_engine"] == "qwen3":
        root = relative_path(o["llama_runtime_dir"])
        manifest = root / "runtime_manifest.json"
        runtime = json.loads(manifest.read_text(encoding="utf-8"))
        if runtime.get("schema_version") != 3 or runtime.get("llama_cpp_tag") != "b9453" or runtime.get("platform") != sys.platform:
            raise ValueError("运行库不是本平台b9453，不能携带Windows DLL到Linux")
        backend = runtime.get("backend")
        if runtime.get("upstream_vocal2midi_commit") != UPSTREAM_COMMIT or backend not in ("cpu", "cuda"):
            raise ValueError("运行库来源/后端合同不匹配")
        mandatory = ("llama.dll", "ggml.dll", "ggml-base.dll") if sys.platform == "win32" else ("libllama.so", "libggml.so", "libggml-base.so")
        if backend == "cuda":
            from preprocessing.vocal2midi_setup import CUDA_COMMIT
            if (sys.platform != "linux" or runtime.get("source", {}).get("commit") != CUDA_COMMIT
                    or o["device"] not in ("cuda", "gpu") or "CUDAExecutionProvider" not in ort.get_available_providers()):
                raise RuntimeError("Qwen CUDA 解码需要固定 b9453 Linux 构建及 CUDA 推理设备")
            mandatory += ("libggml-cuda.so", "libggml-cpu.so")
        elif (o["device"] in ("gpu", "cuda") and os.environ.get("CHAOSINGER_QWEN_CUDA_RUNTIME")
              and root == Path(os.environ["CHAOSINGER_QWEN_CUDA_RUNTIME"])):
            raise RuntimeError("指定的 CUDA 解码目录实际为 CPU 运行库")
        for name in mandatory:
            if name not in runtime.get("library_files", {}):
                raise ValueError(f"runtime_manifest缺少{name}")
        for name, expected in runtime["library_files"].items():
            if Path(name).name != name or not isinstance(expected, str):
                raise ValueError("非法原生运行库清单")
            p = root / name
            if sha256_file(p) != expected:
                raise ValueError(f"运行库SHA不符: {p}")
            files[p.as_posix()] = expected
        files[manifest.as_posix()] = sha256_file(manifest)
    if o.get("vocabulary_path"):
        # 文件身份已经进入模型SHA；传给worker的是已解析词表，避免同时携带
        # vocabulary_path/vocabulary 导致再次校验时被误认为用户双重指定。
        p = relative_path(o.pop("vocabulary_path"))
        files[p.as_posix()] = sha256_file(p)
        if "vocabulary" in o:
            raise ValueError("vocabulary和vocabulary_path不能同时指定")
        o["vocabulary"] = json.loads(p.read_text(encoding="utf-8"))
    if "vocabulary" in o and not isinstance(o["vocabulary"], (dict, list)):
        raise ValueError("vocabulary必须为language:phone到ID的映射或符号列表")
    policy = normalize_phoneme_policy(o)
    if 'vocabulary' in o:
        validate_target_vocabulary(o['vocabulary'], policy)
    source_files = dict(policy['dictionary_sha256'])
    candidates = [*Path("preprocessing").glob("auto_label*.py"), *Path("preprocessing").glob("vocal2midi*.py")]
    candidates += [Path("preprocessing/adapters.py"), Path("basics/config.py"),
                   Path("basics/phonemes.py"), Path("preprocessing/dataset_config.py"),
                   Path("preprocessing/dataset_registry.py"), Path("preprocessing/loudness.py")]
    candidates += [p for p in Path("preprocessing/vocal2midi_primary").rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".nbc", ".nbi")]
    for p in sorted(set(candidates)):
        source_files[p.as_posix()] = sha256_file(p)
    versions = _runtime_versions()
    return {"schema_version": 3, "options": o, "source_files": source_files, "model_files": files,
            "source_sha256": digest(source_files), "model_sha256": digest(files),
            "runtime": runtime, "environment": {"python": sys.version, "platform": sys.platform,
                "packages": versions, "onnx_providers": ort.get_available_providers()},
            "upstream_commit": UPSTREAM_COMMIT, "preflight_only": True}


def validate_target_vocabulary(vocabulary, policy):
    """TiFA 目标集合必须满足统一规范与字典合法性；列表仅表示显式合法键集合。

    dict 形式是生产完整 ID 表，执行共享行与 Padding 硬门禁。list 不生成 ID，
    仍禁止旧 lang:SP 和不存在的字典音素，不能把键列表当成已冻结 Embedding。
    """
    if isinstance(vocabulary, dict):
        validate_vocabulary(vocabulary, policy['global_phonemes'], policy['merged_phoneme_groups'])
    elif (not isinstance(vocabulary, list) or not vocabulary
            or any(not isinstance(k, str) for k in vocabulary) or len(set(vocabulary)) != len(vocabulary)):
        raise ValueError('vocabulary 必须为完整 ID 映射或无重复规范键列表')
    for key in vocabulary:
        if key == '<pad>' or key in policy['global_phonemes']:
            continue
        normalized = normalize_phoneme_key(key)
        lang, phone = normalized.split(':')
        if (normalized != key or phone in policy['global_phonemes']
                or phone not in policy['phonemes_by_language'].get(lang, ())):
            raise ValueError('自动标注目标音素不在统一真实词典中: ' + key)
    return vocabulary


def validate_target_phone_events(phone_events, language, options):
    """自动标签产物必须经统一解析回查，包含 AP/SP，也检查零时长标签的拼写。"""
    _validate_phones(phone_events, language, options, normalize_phoneme_policy(options))


def _validate_phones(phone_events, language, options, policy):
    legal = set(policy['phonemes_by_language'].get(language, ())) | set(policy['global_phonemes'])
    if language not in policy['phonemes_by_language']:
        raise ValueError('自动标注语种缺少统一词典: ' + language)
    unknown = []
    for event in phone_events:
        key = resolve_phoneme_key(language, event['label'], policy['global_phonemes'])
        if event['label'] not in legal or ('vocabulary' in options and key not in options['vocabulary']):
            unknown.append(key)
    if unknown:
        raise ValueError('target_vocabulary_oov: ' + repr(sorted(set(unknown))))


def _sources(dataset):
    if not isinstance(dataset, Mapping):
        raise TypeError("dataset必须为已注册的显式来源映射")
    if dataset.get("label_mode") != "auto_vocal2midi2":
        raise ValueError("只接受显式auto_vocal2midi2来源")
    if not dataset.get("dataset_name", dataset.get("name")) or "speaker" not in dataset or "language" not in dataset:
        raise ValueError("dataset必须声明名称、speaker和language；不从目录猜身份")
    if "audio_files" in dataset:
        values = dataset["audio_files"]
        if not isinstance(values, list):
            raise ValueError("audio_files必须为相对路径列表")
        paths = [relative_path(x) for x in values]
    else:
        root_value = dataset.get("root", dataset.get("raw_data_dir"))
        if root_value is None:
            raise ValueError("dataset必须给注册后root或显式raw_data_dir")
        root = relative_path(root_value)
        if "root" in dataset and "raw_data_dir" in dataset and root.resolve() != relative_path(dataset["raw_data_dir"]).resolve():
            raise ValueError("注册后root与raw_data_dir冲突")
        child = relative_path(dataset.get("audio_dir", "."))
        if ".." in child.parts:
            raise ValueError("audio_dir不能越出raw_data_dir")
        paths = sorted(p for p in (root / child).rglob("*") if p.is_file() and p.suffix.lower() in (".wav", ".flac", ".ogg", ".mp3", ".aiff"))
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("audio_files重复")
    include = re.compile(dataset["include_regex"]) if dataset.get("include_regex") else None
    exclude = re.compile(dataset["exclude_regex"]) if dataset.get("exclude_regex") else None
    result = []
    from preprocessing.adapters import _resolve_identity, _resolve_group
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(p)
        if (include and not include.search(p.stem)) or (exclude and exclude.search(p.stem)):
            continue
        speaker, sd = _resolve_identity(dataset["speaker"], p.stem, "speaker")
        language, ld = _resolve_identity(dataset["language"], p.stem, "language")
        # 输出文件名是内容索引，歌曲分组必须在原文件名上先解析，防止分割泄漏。
        group_spec = dataset.get("group", {"namespace": dataset.get("dataset_name", dataset.get("name")),
                                          "mode": "source", "verified_song_identity": False})
        group, gd = _resolve_group(group_spec, p.stem, dataset.get("_song_aliases", {}))
        result.append({"path": p.as_posix(), "sha256": sha256_file(p), "speaker": speaker, "language": language,
                       "speaker_resolution": sd, "language_resolution": ld, "group": group, "group_resolution": gd})
    return result


def auto_label_dataset(dataset, auto_labeling, output_dir, *, stage="all"):
    """真实模型批标注；同一输出独占，按来源/模型/源码/配置SHA原子断点续跑。

    返回值始终包含标准路径与状态；推理失败写报告并passed=False，不制造标签。
    pretrain/finetune是来源许可检查；stop_after可用于有据可查的分阶段诊断。
    """
    out = relative_path(output_dir, output=True)
    out.mkdir(parents=True, exist_ok=True)
    local = dataset.get("auto_labeling", {})
    if local is None:
        raise TypeError("datasets.auto_labeling 必须为显式配置映射")
    options = normalize_options(auto_labeling, local)
    if stage in ("pretrain", "finetune"):
        if stage not in dataset.get("stages", []):
            raise ValueError("来源未许可此训练阶段")
        if stage == "finetune":
            raise ValueError("auto_vocal2midi2 禁止进入 finetune 阶段")
        stop = options.get("stop_after", "all")
    elif stage in (*STAGES, "all"):
        stop = stage
    else:
        raise ValueError("stage必须为pretrain/finetune或明确推理阶段")
    with exclusive_run(out / ".auto_label.lock"):
        started = time.time()
        try:
            sources = _sources(dataset)
            if not sources:
                raise ValueError("empty_dataset: 没有命中实际原录音")
            preflights = {language: model_preflight(options, language=language) for language in sorted({s["language"] for s in sources})}
            source_files = next(iter(preflights.values()))["source_files"]
            model_files = {k: v for f in preflights.values() for k, v in f["model_files"].items()}
            contract = {"schema_version": 3, "dataset": dict(dataset), "options": options, "source_files": source_files,
                        "model_files": model_files, "environment": {k: p["environment"] for k, p in preflights.items()}}
            contract_sha = digest(contract)
            work = out / "runs" / contract_sha[:24]
            work.mkdir(parents=True, exist_ok=True)
            request, worker_result = work / "request.json", work / "worker_result.json"
            atomic_json(request, {"contract": contract, "binding": contract_sha, "sources": sources,
                "options": {lang: f["options"] for lang, f in preflights.items()}, "stage": stop,
                "work_dir": work.as_posix(), "output_dir": out.as_posix()})
            log = work / "worker.log"
            with log.open("w", encoding="utf-8") as f:
                completed = subprocess.run([sys.executable, "-B", "-m", "preprocessing.auto_label",
                    "--worker-request", request.as_posix(), "--worker-result", worker_result.as_posix()], cwd=PROJECT_ROOT,
                    stdout=f, stderr=subprocess.STDOUT, timeout=options["worker_timeout_seconds"], check=False)
            if not worker_result.is_file():
                raise RuntimeError(f"真实worker未产生完整报告，exit={completed.returncode}；见{log.as_posix()}")
            result = json.loads(worker_result.read_text(encoding="utf-8"))
            if result.get("binding") != contract_sha:
                raise ValueError("worker结果绑定不符")
            if completed.returncode and not result.get("errors"):
                raise RuntimeError(f"worker异常退出{completed.returncode}")
            # 响度审计来自完整原录音的slicer收据；原始source SHA保持不变。
            measured = {item["path"]: item for item in result.get("raw_recordings", [])}
            raw_recordings = [{**source, **measured.get(source["path"], {})} for source in sources]
            report = {**result, "schema_version": 3, "source_files": source_files, "model_files": model_files,
                "upstream_commit": UPSTREAM_COMMIT, "config_sha256": digest({"dataset": dict(dataset), "options": options}),
                "raw_recordings": raw_recordings, "environment": {k: p["environment"] for k, p in preflights.items()},
                "request_path": request.as_posix(), "log_path": log.as_posix(), "seconds": time.time() - started,
                "continuous_f0": "external_RMVPE_not_GAME", "listening_acceptance": "not_performed"}
            # 把索引作为原子快照发布；报告最后写，消费者据其SHA读取完整匹配版本。
            rows = result.pop("rows", [])
            # 每轮发布按语种重读并比对预检 SHA；同一轮所有行共享该快照。
            # 逐片解析整本多语种词典会让验收耗时随片数和词典大小相乘。
            policies = {}
            for row in rows:
                lang = row["language"]
                opts = preflights[lang]["options"]
                if lang not in policies:
                    policy = normalize_phoneme_policy(opts)
                    if any(source_files.get(p) != sha for p, sha in policy["dictionary_sha256"].items()):
                        raise ValueError("自动标注期间词典已改变，拒绝发布不一致的音素")
                    policies[lang] = policy
                _validate_phones(row["phone_events"], lang, opts, policies[lang])
            jsonl_path, csv_path = work / "transcriptions.jsonl", work / "transcriptions.csv"
            atomic_bytes(jsonl_path, b"".join(canonical(r) + b"\n" for r in rows))
            text = io.StringIO(newline="")
            fields = ["name", "text", "ph_seq", "ph_dur", "ph_num", "note_seq", "note_dur", "note_slur", "speaker", "language", "source_audio", "source_group", "source_start_s", "source_end_s", "prev_uid"]
            writer = csv.DictWriter(text, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(row["csv"])
            atomic_bytes(csv_path, text.getvalue().encode("utf-8"))
            report.pop("rows", None)
            report.update(csv_path=csv_path.as_posix(), jsonl_path=jsonl_path.as_posix(), csv_rows=len(rows), jsonl_rows=len(rows),
                output_files={csv_path.as_posix(): sha256_file(csv_path), jsonl_path.as_posix(): sha256_file(jsonl_path),
                              **result.get("output_files", {})})
            # prepared_dataset使用原有CSV解析器支持的字段；不更改pipeline或注册表。
            report["prepared_dataset"] = {**{k: v for k, v in dict(dataset).items() if k not in ("audio_files", "include_regex", "exclude_regex")},
                "root": out.as_posix(), "raw_data_dir": out.as_posix(),
                "transcriptions": csv_path.relative_to(out).as_posix(), "audio_dir": "wavs",
                "speaker": {"mode": "column", "column": "speaker"}, "language": {"mode": "column", "column": "language"},
                "group": {"mode": "column", "column": "source_group",
                    "namespace": dataset.get("group", {}).get("namespace", dataset.get("dataset_name", dataset.get("name"))),
                    "verified_song_identity": bool(dataset.get("group", {}).get("verified_song_identity", False)),
                    "assumption": "retain_original_recording_group_before_content_index_renaming"}}
        except Exception as exc:
            report = {"schema_version": 3, "passed": False, "real_model_inference": False,
                "accepted_count": 0, "rejected_count": 0, "stages": {s: {"executed": False} for s in STAGES},
                "source_files": {}, "model_files": {}, "raw_recordings": [], "csv_rows": 0, "jsonl_rows": 0,
                "errors": [{"type": type(exc).__name__, "reason": str(exc)}], "seconds": time.time() - started}
        report_path = out / "report.json"
        report["report_path"] = report_path.as_posix()
        atomic_json(report_path, report)
        return report



class _ASRRuntimeFailure(RuntimeError):
    """模型加载、设备和原生执行失败不能计为单条音频质量问题。"""


def run_worker_request(request):
    """五阶段原子SHA断点管线；整曲响度仅在slicer提交前计算一次。

    沿用既有stage_call/load_stage/save_stage及五阶段依赖语义；原文件SHA、
    完整有效选项与源码合同绑定不变。slicer收据额外记录整曲测量与FLOAT切片
    SHA；恢复时直接复用收据，不再重算响度或改写已经提交的音频。
    """
    import traceback
    from preprocessing.vocal2midi_worker import _row
    from preprocessing.loudness import normalize_recording
    import numpy as np
    import soundfile as sf
    from preprocessing.vocal2midi_runtime import RealModels, slice_recording, align_word_notes, slice_metadata, SLICE_OPTION_KEYS
    os.environ["NUMBA_CACHE_DIR"] = str((PROJECT_ROOT / "work/vocal2midi_runtime/numba").resolve())
    work = relative_path(request["work_dir"], output=True)
    out = relative_path(request["output_dir"], output=True)
    binding = request["binding"]
    limit = len(STAGES) - 1 if request["stage"] == "all" else STAGES.index(request["stage"])
    stages = {name: {"executed": False, "executed_this_run": False, "successful_items": 0, "reused_items": 0} for name in STAGES}
    rows, errors, rejected, output_files, details = [], [], [], {}, []
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    count_lock = Lock()
    models, raw_recordings = {}, []

    def stage_call(name, folder, depends, function, options, files=()):
        receipt = folder / (name + ".json")
        stage_binding = digest({"contract": binding, "depends": depends, "stage": name})
        data = load_stage(receipt, stage_binding) if options["resume"] else None
        reused = data is not None
        if not reused:
            data = function()
            payload_files = data.get("artifact_files", list(files))
            save_stage(receipt, stage_binding, data, payload_files)
        with count_lock:
            status = stages[name]
            status["executed"] = True
            status["executed_this_run"] |= not reused
            status["successful_items"] += 1
            status["reused_items"] += int(reused)
        return data

    def prepare_source(source, options, folder, key, raw_record):
        """每首的波形、响度和闭包均为线程私有，只把小型切片收据交还主线程。"""
        # 读取前后都校验原音，避免扫描和推理之间来源被其他进程替换。
        if sha256_file(source["path"]) != source["sha256"]:
            raise ValueError("source_changed: 原音SHA在推理前改变")
        wave, sr = sf.read(source["path"], dtype="float32", always_2d=True)
        if wave.shape[1] != 1:
            if request["contract"]["dataset"].get("channel_policy") not in ("mean_mono", "mean"):
                raise ValueError("多声道必须显式声明mean_mono，不能暗中混音")
        wave = wave.mean(axis=1)
        if sha256_file(source["path"]) != source["sha256"] or not np.isfinite(wave).all():
            raise ValueError("source_changed_or_nonfinite: 原录音不稳定或无效")

        def slicing():
            # 测量完整单声道原曲，只施加一次正标量，再切片；不对单片重测增益。
            normalized, loudness = normalize_recording(
                wave, sr, {key: options[key] for key in LOUDNESS_DEFAULTS})
            raw_record.update(loudness)
            ranges = slice_recording(normalized, sr, options=options)
            chunks = []
            for i, (a, b) in enumerate(ranges):
                audio = out / "wavs" / f"{key}_{i:04d}.wav"
                buffer = io.BytesIO()
                sf.write(buffer, normalized[a:b], sr, subtype="FLOAT", format="WAV")
                atomic_bytes(audio, buffer.getvalue())
                chunks.append({"audio": audio.as_posix(), "start_sample": a, "end_sample": b,
                    "sample_rate": int(sr), "num_samples": b - a,
                    "audio_sha256": sha256_file(audio),
                    **{field: loudness[field] for field in LOUDNESS_FIELDS}})
            chunks = slice_metadata(source["path"], chunks,
                neighbor_max_gap_seconds=request["contract"]["dataset"].get(
                    "preprocessing", {}).get("neighbor_max_gap_seconds", 3.))
            return {"chunks": chunks, "loudness": loudness,
                    "source_audio_sha256": source["sha256"],
                    "slicing_options": {key: options[key] for key in SLICE_OPTION_KEYS},
                    "original_samples": len(wave), "retained_samples": sum(b - a for a, b in ranges),
                    "coverage": 1., "primary_slicer_executed": True,
                    "silence_threshold_dbfs": options["silence_threshold_db"], "cut_silence_context_s": .1,
                    "artifact_files": [c["audio"] for c in chunks]}

        sliced = stage_call("slicer", folder, source, slicing, options)
        return sliced, sr

    def scheduled_sources(pool):
        # 只提交有限窗口，避免长录音和异常堆栈滞留在队列中；按原录音顺序消费，
        # 完成时序不能影响上下句关系、CSV 行序或阶段摘要。
        pending = deque()
        for source in request["sources"]:
            options = effective_auto_labeling(request["options"][source["language"]])
            raw_record = {**source, **dict.fromkeys(LOUDNESS_FIELDS)}
            key = digest({"source": source, "binding": binding})[:24]
            folder = work / "items" / key
            folder.mkdir(parents=True, exist_ok=True)
            args = (source, options, folder, key, raw_record)
            pending.append((args, pool.submit(prepare_source, *args) if pool else None))
            if len(pending) >= max(1, workers * 2):
                yield pending.popleft()
        yield from pending

    # 显式开启后，CPU 并行做整曲测量和切片，GPU 推理仍只使用一套模型。
    workers = int(os.environ.get("CHAOSINGER_SLICE_WORKERS", "0"))
    if not 0 <= workers <= 8:
        raise ValueError("CHAOSINGER_SLICE_WORKERS 必须在 0 到 8 之间")
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="slicer") if workers else None
    try:
        for args, future in scheduled_sources(pool):
            source, options, folder, _, raw_record = args
            raw_recordings.append(raw_record)
            try:
                sliced, sr = future.result() if future else prepare_source(*args)
                raw_record.update(sliced["loudness"])
                details.append({"source": source["path"], "slicer": {k: v for k, v in sliced.items() if k != "artifact_files"}})
                if limit == 0:
                    continue
                language = source["language"]
                if language not in models:
                    models[language] = RealModels(options)
                model = models[language]
                for chunk in sliced["chunks"]:
                    current = "asr"
                    try:
                        item = folder / Path(chunk["audio"]).stem
                        item.mkdir(parents=True, exist_ok=True)
                        y, _ = sf.read(chunk["audio"], dtype="float32")
                        cbind = {"chunk": chunk, "audio_sha256": sha256_file(chunk["audio"])}
                        asr = stage_call("asr", item, cbind, lambda: model.asr(y, sr, language), options)
                        if limit == 1:
                            continue
                        current = "tifa"
                        tifa = stage_call("tifa", item, {**cbind, "asr": asr}, lambda: model.tifa(y, sr, asr["text"], language), options)
                        vocabulary = options.get("vocabulary")
                        if vocabulary is not None:
                            allowed = set(vocabulary)
                            unknown = [p["label"] for p in tifa["phone_events"] if resolve_phoneme_key(language, p["label"], options["global_phonemes"]) not in allowed]
                            if unknown:
                                raise ValueError(f"target_vocabulary_oov: {sorted(set(unknown))}")
                        if limit == 2:
                            continue
                        current = "game"
                        game = stage_call("game", item, {**cbind, "tifa": tifa}, lambda: model.game(y, sr, tifa), options)
                        if limit == 3:
                            continue
                        current = "word_note_alignment"
                        aligned = stage_call("word_note_alignment", item, {"tifa": tifa, "game": game},
                            lambda: align_word_notes(tifa, game, len(y) / sr, onset_tolerance=options["onset_tolerance"]), options)
                        row = _row(source, chunk, aligned, asr, tifa, game, binding,
                            {**request["contract"]["dataset"], "_target_vocabulary": vocabulary is not None})
                        meta = {key: chunk[key] for key in (
                            "source_audio", "source_start_s", "source_end_s", "prev_uid", *LOUDNESS_FIELDS)}
                        row.update(meta)
                        row["csv"].update({key: meta[key] for key in ("source_start_s", "source_end_s", "prev_uid")})
                        # 单条输入绑定显式包含原SHA、增益后片SHA与完整局部标注参数。
                        row["item_input_sha256"] = digest({
                            "source_audio_sha256": source["sha256"], "slice_audio_sha256": row["audio_sha256"],
                            "source_start_s": meta["source_start_s"], "source_end_s": meta["source_end_s"],
                            "channel_policy": request["contract"]["dataset"].get("channel_policy", "reject"),
                            "auto_labeling": options})
                        rows.append(row)
                        output_files[chunk["audio"]] = sha256_file(chunk["audio"])
                    except Exception as exc:
                        # 原生库/设备初始化失败不是坏音频，不能重试一千首再返回空报告。
                        if current == "asr" and isinstance(exc, (RuntimeError, OSError, ImportError)):
                            raise _ASRRuntimeFailure(f"识别运行库异常: {exc}") from exc
                        rejection = {"source": source["path"], "chunk": chunk["audio"], "stage": current,
                                     "type": type(exc).__name__, "reason": str(exc)}
                        rejected.append(rejection)
                        # 过滤属于真实不通过样本，保留完整堆栈便于修复；不制作假标签。
                        (item / "rejection_trace.txt").write_text(traceback.format_exc(), encoding="utf-8")
            except _ASRRuntimeFailure:
                raise
            except Exception as exc:
                rejected.append({"source": source["path"], "stage": "slicer", "type": type(exc).__name__, "reason": str(exc)})
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
        for model in models.values():
            model.close()
    # 过滤失败片后只保留仍存在的紧邻前句，不跨过滤片跳接更早上下文。
    accepted = {row["uid"] for row in rows}
    for row in rows:
        if row["prev_uid"] not in accepted:
            row["prev_uid"] = None
            row["csv"]["prev_uid"] = None
    completed = limit == len(STAGES) - 1
    return {"schema_version": 3, "binding": binding, "passed": completed and bool(rows) and not errors and not rejected,
            "real_model_inference": any(stages[s]["executed"] for s in ("asr", "tifa", "game")),
            "stages": stages, "accepted_count": len(rows), "rejected_count": len(rejected), "errors": errors,
            "rejections": rejected, "raw_recordings": raw_recordings, "recording_details": details, "output_files": output_files, "rows": rows,
            "completed_through": STAGES[limit], "partial_run": not completed}


def _worker_main():
    """独立进程适配入口；仅从已SHA绑定的相对路径请求读取，不加载其它项目。"""
    import argparse
    import traceback
    parser = argparse.ArgumentParser(description="v3 完整标注选项与同源切片元数据适配")
    parser.add_argument("--worker-request", required=True)
    parser.add_argument("--worker-result", required=True)
    args = parser.parse_args()
    request = json.loads(relative_path(args.worker_request, output=True).read_text(encoding="utf-8"))
    try:
        result = run_worker_request(request)
    except Exception as exc:
        result = {"schema_version": 3, "binding": request.get("binding"), "passed": False,
                  "real_model_inference": False, "accepted_count": 0, "rejected_count": 0,
                  "stages": {stage: {"executed": False} for stage in STAGES}, "rows": [],
                  "errors": [{"type": type(exc).__name__, "reason": str(exc),
                              "traceback": traceback.format_exc()}]}
    atomic_json(args.worker_result, result)
    return 0 if not result.get("errors") else 1


if __name__ == "__main__":
    raise SystemExit(_worker_main())
