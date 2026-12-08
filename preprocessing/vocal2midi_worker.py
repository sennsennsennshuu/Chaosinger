"""Vocal2Midi真实模型worker；使用独立包名，不改sys.path或顶层inference。

每个阶段的成功收据都包含源码/模型/配置/原音绑定。仅真实模型执行完成后
才发布结果；缓存损坏、输入变化或合同变化均会重新运行相应阶段。
"""
from __future__ import annotations

from basics.phonemes import resolve_phoneme_key

from pathlib import Path
import argparse
import io
import json
import os
import traceback

from preprocessing.auto_label_contract import (PROJECT_ROOT, STAGES, atomic_bytes, atomic_json,
    digest, load_stage, relative_path, save_stage, sha256_file, validate_events)


def _row(source, chunk, alignment, asr, tifa, game, binding, dataset):
    """CSV保留独立词音素分组和真实slur；JSONL携带完整单调关联证据。"""
    phones, notes = alignment["phone_events"], alignment["note_events"]
    duration = chunk["num_samples"] / chunk["sample_rate"]
    validate_events(phones, duration, kind="phone")
    validate_events(notes, duration, kind="note")
    counts, previous = [], object()
    for ph in phones:
        wi = ph["word_index"]
        if wi != previous:
            counts.append(0)
        counts[-1] += 1
        previous = wi
    csv_row = {"name": Path(chunk["audio"]).stem, "text": asr["text"],
        "ph_seq": " ".join(p["label"] for p in phones),
        "ph_dur": " ".join(format(p["duration"], ".12g") for p in phones),
        "ph_num": " ".join(map(str, counts)), "note_seq": " ".join(n["label"] for n in notes),
        "note_dur": " ".join(format(n["duration"], ".12g") for n in notes),
        "note_slur": " ".join(str(n["slur"]) for n in notes), "speaker": source["speaker"],
        "language": source["language"], "source_audio": source["path"],
        "source_group": source["group_resolution"]["resolved_song"]}
    return {"schema_version": 3, "uid": csv_row["name"], "audio": chunk["audio"], "audio_sha256": sha256_file(chunk["audio"]),
        "dataset_name": dataset.get("dataset_name", dataset.get("name")), "label_mode": "auto_vocal2midi2",
        "quality_tier": dataset.get("quality_tier"), "stages": dataset.get("stages", []),
        "singer": source["speaker"], "language": source["language"], "text": asr["text"],
        "group": source["group"], "source_group_resolution": source["group_resolution"],
        "source_audio": source["path"], "source_audio_sha256": source["sha256"],
        "source_start_sample": chunk["start_sample"], "source_end_sample": chunk["end_sample"],
        "source_offset_s": chunk["start_sample"] / chunk["sample_rate"], "duration": duration,
        "phone_events": phones, "note_events": notes, "words": alignment["words"], "units": alignment["units"],
        "csv": csv_row, "binding": binding, "confidence": {"asr": asr["confidence"], "tifa": tifa["confidence"]},
        "game_score_semantics": game["score_semantics"], "vowel_onset_errors_s": alignment["vowel_onset_errors_s"],
        "vocabulary_scope": "tifa_and_explicit_target" if dataset.get("_target_vocabulary") else "tifa_model_vocabulary",
        "continuous_f0": "external_RMVPE_not_GAME"}


def run(request):
    import numpy as np
    import soundfile as sf
    from preprocessing.vocal2midi_runtime import RealModels, slice_recording, align_word_notes
    os.environ["NUMBA_CACHE_DIR"] = str((PROJECT_ROOT / "artifacts/vocal2midi_runtime/numba").resolve())
    work = relative_path(request["work_dir"], output=True)
    out = relative_path(request["output_dir"], output=True)
    binding = request["binding"]
    limit = len(STAGES) - 1 if request["stage"] == "all" else STAGES.index(request["stage"])
    stages = {name: {"executed": False, "executed_this_run": False, "successful_items": 0, "reused_items": 0} for name in STAGES}
    rows, errors, rejected, output_files, details = [], [], [], {}, []
    models = {}

    def stage_call(name, folder, depends, function, options, files=()):
        receipt = folder / (name + ".json")
        stage_binding = digest({"contract": binding, "depends": depends, "stage": name})
        data = load_stage(receipt, stage_binding) if options["resume"] else None
        reused = data is not None
        if not reused:
            data = function()
            payload_files = data.get("artifact_files", list(files))
            save_stage(receipt, stage_binding, data, payload_files)
        status = stages[name]
        status["executed"] = True
        status["executed_this_run"] |= not reused
        status["successful_items"] += 1
        status["reused_items"] += int(reused)
        return data

    try:
        for source in request["sources"]:
            options = request["options"][source["language"]]
            key = digest({"source": source, "binding": binding})[:24]
            folder = work / "items" / key
            folder.mkdir(parents=True, exist_ok=True)
            try:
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
                    ranges = slice_recording(wave, sr, minimum=options["minimum_seconds"], maximum=options["maximum_seconds"],
                                             threshold_db=options["silence_threshold_db"])
                    chunks = []
                    for i, (a, b) in enumerate(ranges):
                        audio = out / "wavs" / f"{key}_{i:04d}.wav"
                        buffer = io.BytesIO()
                        sf.write(buffer, wave[a:b], sr, subtype="FLOAT", format="WAV")
                        atomic_bytes(audio, buffer.getvalue())
                        chunks.append({"audio": audio.as_posix(), "start_sample": a, "end_sample": b,
                            "sample_rate": int(sr), "num_samples": b - a})
                    return {"chunks": chunks, "original_samples": len(wave), "retained_samples": sum(b - a for a, b in ranges),
                            "coverage": 1., "primary_slicer_executed": True,
                            "silence_threshold_dbfs": options["silence_threshold_db"], "cut_silence_context_s": .1,
                            "artifact_files": [c["audio"] for c in chunks]}

                sliced = stage_call("slicer", folder, source, slicing, options)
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
                        rows.append(row)
                        output_files[chunk["audio"]] = sha256_file(chunk["audio"])
                    except Exception as exc:
                        rejection = {"source": source["path"], "chunk": chunk["audio"], "stage": current,
                                     "type": type(exc).__name__, "reason": str(exc)}
                        rejected.append(rejection)
                        # 过滤属于真实不通过样本，保留完整堆栈便于修复；不制作假标签。
                        (item / "rejection_trace.txt").write_text(traceback.format_exc(), encoding="utf-8")
            except Exception as exc:
                rejected.append({"source": source["path"], "stage": "slicer", "type": type(exc).__name__, "reason": str(exc)})
    finally:
        for model in models.values():
            model.close()
    completed = limit == len(STAGES) - 1
    return {"schema_version": 3, "binding": binding, "passed": completed and bool(rows) and not errors and not rejected,
            "real_model_inference": any(stages[s]["executed"] for s in ("asr", "tifa", "game")),
            "stages": stages, "accepted_count": len(rows), "rejected_count": len(rejected), "errors": errors,
            "rejections": rejected, "recording_details": details, "output_files": output_files, "rows": rows,
            "completed_through": STAGES[limit], "partial_run": not completed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--result", required=True)
    args = parser.parse_args()
    request = json.loads(relative_path(args.request, output=True).read_text(encoding="utf-8"))
    try:
        result = run(request)
    except Exception as exc:
        result = {"schema_version": 3, "binding": request.get("binding"), "passed": False,
            "real_model_inference": False, "accepted_count": 0, "rejected_count": 0,
            "stages": {s: {"executed": False} for s in STAGES}, "rows": [],
            "errors": [{"type": type(exc).__name__, "reason": str(exc), "traceback": traceback.format_exc()}]}
    atomic_json(args.result, result)
    return 0 if not result.get("errors") else 1


if __name__ == "__main__":
    raise SystemExit(main())
