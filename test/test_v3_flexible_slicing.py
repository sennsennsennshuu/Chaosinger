"""G.1/G.3 灵活切片与标注配置的短 CPU 回归。

合成波形仅检查采样边界；替身仅检查ASR调用、五阶段依赖与SHA断点，
不加载模型、不启动GPU、不据此声称真实识别或听感已验收。
"""
from __future__ import annotations

from copy import deepcopy
import csv
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import yaml

from preprocessing.auto_label import auto_label_dataset, normalize_options, run_worker_request
from preprocessing.auto_label_contract import (
    PROJECT_ROOT, STAGES, atomic_json, digest, sha256_file)
from preprocessing.dataset_config import (
    AUTO_LABELING_DEFAULTS, _normalize, effective_auto_labeling, load_sources)
from preprocessing.vocal2midi_runtime import (
    RealModels, _qwen_chunked_asr, slice_metadata, slice_recording, slicing_options)


def tone(seconds, sr=1000, amplitude=.2):
    """123Hz正弦只有切片测试用途；不将其冒充棚录音频或模型输入验收。"""
    t = np.arange(round(seconds * sr), dtype=np.float32) / sr
    return amplitude * np.sin(2 * np.pi * 123 * t)


class TestV3FlexibleSlicing(unittest.TestCase):
    def assert_coverage(self, wave, ranges, sr=1000, maximum=36.):
        """切片不得丢弃、重复、补造采样；落刀必须在完整低能静音谷内。"""
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], len(wave))
        self.assertTrue(all(.25 * sr <= b - a <= maximum * sr for a, b in ranges))
        self.assertTrue(all(a[1] == b[0] for a, b in zip(ranges, ranges[1:])))
        np.testing.assert_array_equal(np.concatenate([wave[a:b] for a, b in ranges]), wave)

    def test_continuous_thirteen_seconds_is_accepted(self):
        wave = tone(13.5)
        self.assertEqual(slice_recording(wave, 1000), [(0, len(wave))])

    def test_exact_thirty_six_seconds_is_accepted(self):
        wave = tone(36)
        self.assertEqual(slice_recording(wave, 1000), [(0, len(wave))])

    def test_continuous_vowel_over_thirty_six_is_reported(self):
        with self.assertRaisesRegex(ValueError, "oversized_unsegmentable"):
            slice_recording(tone(36.5), 1000)

    def test_short_phrases_merge_across_small_breath(self):
        wave = np.concatenate((tone(5), np.zeros(500, np.float32), tone(5)))
        self.assertEqual(slice_recording(wave, 1000), [(0, len(wave))])

    def test_exact_long_silence_separates_short_phrases(self):
        wave = np.concatenate((tone(4), np.zeros(1200, np.float32), tone(4)))
        ranges = slice_recording(wave, 1000)
        self.assertEqual(len(ranges), 2)
        self.assertLess(ranges[0][1], 5200)
        self.assert_coverage(wave, ranges)

    def test_below_long_silence_threshold_still_merges(self):
        wave = np.concatenate((tone(4), np.zeros(1100, np.float32), tone(4)))
        self.assertEqual(slice_recording(wave, 1000), [(0, len(wave))])

    def test_multiple_phrases_have_twelve_to_thirty_six_second_targets(self):
        pieces = []
        for i in range(5):
            if i:
                pieces.append(np.zeros(400, np.float32))
            pieces.append(tone(8))
        wave = np.concatenate(pieces)
        ranges = slice_recording(wave, 1000)
        self.assertGreater(len(ranges), 1)
        self.assertTrue(all(b - a >= 12000 for a, b in ranges[:-1]))
        self.assert_coverage(wave, ranges)
        for _, cut in ranges[:-1]:
            self.assertTrue(np.all(wave[cut - 100:cut + 100] == 0))

    def test_breath_is_complete_in_next_slice(self):
        # 真实吸气用可检测低幅宽带噪声模拟，静音谷落刀必须在整段吸气之前。
        rng = np.random.default_rng(23)
        breath = rng.uniform(-.025, .025, 300).astype(np.float32)
        wave = np.concatenate((tone(15), np.zeros(600, np.float32), breath, tone(4)))
        ranges = slice_recording(wave, 1000)
        self.assertEqual(len(ranges), 2)
        cut = ranges[0][1]
        self.assertLessEqual(cut, 15600 - 120)
        self.assertGreaterEqual(cut, 15000 + 100)
        np.testing.assert_array_equal(wave[ranges[1][0]:ranges[1][1]][15600 - cut:15900 - cut], breath)
        self.assert_coverage(wave, ranges)

    def test_deepest_legal_gap_is_preferred(self):
        wave = np.concatenate((tone(13), np.full(500, .001, np.float32),
                               tone(3), np.full(500, .0001, np.float32), tone(3)))
        ranges = slice_recording(wave, 1000)
        self.assertEqual(len(ranges), 2)
        self.assertTrue(16500 < ranges[0][1] < 17000)
        self.assert_coverage(wave, ranges)

    def test_leading_and_trailing_silence_do_not_create_empty_phrases(self):
        wave = np.concatenate((np.zeros(600, np.float32), tone(16), np.zeros(1800, np.float32)))
        self.assertEqual(slice_recording(wave, 1000), [(0, len(wave))])

    def test_only_early_legal_gap_keeps_valid_short_phrase(self):
        wave = np.concatenate((tone(5), np.zeros(600, np.float32), tone(35)))
        ranges = slice_recording(wave, 1000)
        self.assertEqual(len(ranges), 2)
        self.assertLess(ranges[0][1], 12000)
        self.assert_coverage(wave, ranges)

    def test_custom_long_silence_and_retained_side_window_take_effect(self):
        wave = np.concatenate((tone(4), np.zeros(900, np.float32), tone(4)))
        first = slice_recording(wave, 1000, long_silence_seconds=.8, max_sil_kept_ms=150.)
        second = slice_recording(wave, 1000, long_silence_seconds=.8, max_sil_kept_ms=400.)
        self.assertEqual(len(first), 2)
        self.assertEqual(len(second), 2)
        self.assertNotEqual(first[0][1], second[0][1])
        self.assert_coverage(wave, first)
        self.assert_coverage(wave, second)

    def test_context_scope_routes_new_parameters_and_restores_after_failure(self):
        wave = np.concatenate((tone(4), np.zeros(500, np.float32), tone(4)))
        self.assertEqual(len(slice_recording(wave, 1000)), 1)
        with self.assertRaisesRegex(RuntimeError, "fixture"):
            with slicing_options({"target_min_seconds": 1.}):
                self.assertEqual(len(slice_recording(wave, 1000)), 2)
                raise RuntimeError("fixture")
        self.assertEqual(len(slice_recording(wave, 1000)), 1)

    def test_legacy_keywords_and_full_options_are_equivalent(self):
        wave = np.concatenate((tone(8), np.zeros(600, np.float32), tone(8)))
        expected = slice_recording(wave, 1000, minimum=.25, maximum=20.,
                                   threshold_db=-48., target_min_seconds=5.)
        actual = slice_recording(wave, 1000, options={
            "minimum_seconds": .25, "maximum_seconds": 20.,
            "silence_threshold_db": -48., "target_min_seconds": 5.})
        self.assertEqual(actual, expected)

    def test_short_recording_and_invalid_wave_or_rate_are_rejected(self):
        for wave, sr in ((tone(.2), 1000), (np.array([np.nan] * 1000), 1000),
                         (np.zeros((2, 1000)), 1000), (tone(1), True),
                         (tone(1), 0), (tone(1), 1000.5)):
            with self.subTest(sr=sr), self.assertRaises(ValueError):
                slice_recording(wave, sr)


class TestV3AutoLabelingOptions(unittest.TestCase):
    def test_complete_defaults_and_no_input_mutation(self):
        original = {"game_steps": [0., .5], "asr_context": "歌手专名"}
        saved = deepcopy(original)
        result = effective_auto_labeling(original, {"max_decode_tokens": 700})
        self.assertEqual(original, saved)
        self.assertEqual(result["maximum_seconds"], 36.)
        self.assertEqual(result["target_min_seconds"], 12.)
        self.assertEqual(result["long_silence_seconds"], 1.2)
        self.assertEqual(result["breath_lead_seconds"], .12)
        self.assertEqual(result["asr_chunk_seconds"], 12.)
        self.assertEqual(result["asr_memory_chunks"], 2)
        self.assertEqual(result["max_decode_tokens"], 700)
        result["game_steps"].append(.75)
        self.assertEqual(original, saved)
        self.assertEqual(AUTO_LABELING_DEFAULTS["game_steps"], [0., .25, .5, .75])

    def test_every_g3_parameter_can_be_overridden_locally(self):
        local = {
            "minimum_seconds": .5, "target_min_seconds": 10., "maximum_seconds": 28.,
            "long_silence_seconds": 1.8, "breath_lead_seconds": .16,
            "silence_threshold_db": -45., "min_silence_hop_ms": 5., "max_sil_kept_ms": 250.,
            "asr_chunk_seconds": 8., "asr_memory_chunks": 3, "max_decode_tokens": 768,
            "min_asr_probability": .1, "min_tifa_similarity": -.3, "onset_tolerance": .04,
            "game_boundary_threshold": .4, "game_boundary_radius": 0,
            "game_estimator_threshold": .3, "game_steps": [0., .1, .8],
        }
        result = effective_auto_labeling({}, local)
        for key, expected in local.items():
            self.assertEqual(result[key], expected, key)

    def test_model_runtime_options_also_merge(self):
        result = effective_auto_labeling({"device": "cpu", "asr_context": "旧提示"}, {
            "device": "dml", "asr_context": "新提示", "resume": False,
            "worker_timeout_seconds": 3600, "stop_after": "tifa",
            "llama_runtime_dir": "checkpoints/vocal2midi2/llama_runtime",
            "rmvpe_model": "checkpoints/rmvpe/model.pt"})
        self.assertEqual(result["device"], "dml")
        self.assertEqual(result["asr_context"], "新提示")
        self.assertFalse(result["resume"])
        self.assertEqual(result["stop_after"], "tifa")

    def test_wrong_types_nan_infinity_boolean_and_unknown_are_rejected(self):
        for key in ("minimum_seconds", "target_min_seconds", "maximum_seconds", "long_silence_seconds",
                    "breath_lead_seconds", "silence_threshold_db", "min_silence_hop_ms",
                    "max_sil_kept_ms", "asr_chunk_seconds", "min_asr_probability",
                    "min_tifa_similarity", "onset_tolerance", "game_boundary_threshold",
                    "game_estimator_threshold"):
            for value in (True, None, "12", float("nan"), float("inf")):
                with self.subTest(key=key, value=value), self.assertRaises((TypeError, ValueError)):
                    effective_auto_labeling({key: value})
        for key in ("asr_memory_chunks", "game_boundary_radius", "max_decode_tokens", "worker_timeout_seconds"):
            for value in (True, None, 2.5, -1):
                with self.subTest(key=key, value=value), self.assertRaises((TypeError, ValueError)):
                    effective_auto_labeling({}, {key: value})
        for value in ({"misspelled": 1}, {1: 2}):
            with self.assertRaises((TypeError, ValueError)):
                effective_auto_labeling(value)
        for value in (None, [], 0, False):
            with self.assertRaises((TypeError, ValueError)):
                effective_auto_labeling(value)

    def test_invalid_global_fields_cannot_be_hidden_by_local_override(self):
        for global_config, local in (({"max_decode_tokens": True}, {"max_decode_tokens": 512}),
                                     ({"maximum_seconds": 37}, {"maximum_seconds": 36})):
            with self.assertRaises(ValueError):
                effective_auto_labeling(global_config, local)

    def test_cross_field_invalid_settings_are_rejected(self):
        for value in ({"minimum_seconds": .2}, {"maximum_seconds": 37.},
                      {"minimum_seconds": 13.}, {"target_min_seconds": 37.},
                      {"target_min_seconds": 20., "maximum_seconds": 18.},
                      {"long_silence_seconds": 0.}, {"breath_lead_seconds": 1.2},
                      {"min_silence_hop_ms": 110.}, {"max_sil_kept_ms": 5.},
                      {"asr_chunk_seconds": 0.}, {"asr_chunk_seconds": 37.},
                      {"max_decode_tokens": 0}, {"silence_threshold_db": 0.},
                      {"min_asr_probability": -1.}, {"min_asr_probability": 1.1},
                      {"onset_tolerance": -.1}, {"resume": 1},
                      {"game_steps": []}, {"game_steps": [0., .5, .5]},
                      {"game_steps": [0., .9, .8]}, {"game_steps": [False, .5]},
                      {"asr_engine": "auto"}, {"device": "vulkan"}, {"stop_after": "guessed"},
                      {"vocabulary": [], "vocabulary_path": "work/vocab.json"}):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                effective_auto_labeling(value)

    def test_paths_and_nested_policy_shape_are_strict(self):
        for key in ("checkpoint_root", "qwen_model_dir", "llama_runtime_dir",
                    "vocabulary_path", "rmvpe_model"):
            for value in ("/tmp/x", "C:/tmp/x", "../v2/checkpoints/x", None, ""):
                with self.subTest(key=key, value=value), self.assertRaises((TypeError, ValueError)):
                    effective_auto_labeling({key: value})
        for value in ({"checkpoint_root": "checkpoints/foreign"},
                      {"qwen_model_dir": "checkpoints/foreign"},
                      {"dictionaries": {}}, {"dictionaries": {"zh": []}},
                      {"dictionaries": {"zh": "../v2/dict.txt"}},
                      {"global_phonemes": ["SP"]},
                      {"merged_phoneme_groups": [["SP", "en:a"]]},
                      {"vocabulary": {"en:a": True}}):
            with self.subTest(value=value), self.assertRaises((TypeError, ValueError)):
                effective_auto_labeling(value)

    def test_qwen_runtime_requirement_stays_at_execution_boundary(self):
        self.assertEqual(effective_auto_labeling({})["asr_engine"], "qwen3")
        # 参数归一化补齐新的冻结运行库默认目录，实际文件仍在执行预检中验签。
        options = normalize_options({})
        self.assertEqual(Path(options["llama_runtime_dir"]).resolve(),
                         Path("checkpoints/vocal2midi2/llama_runtime").resolve())

    def test_normalized_full_config_is_idempotent(self):
        first = effective_auto_labeling({"max_decode_tokens": 768})
        self.assertEqual(effective_auto_labeling(first), first)

    def test_generic_source_normalization_accepts_local_options(self):
        result = _normalize({"raw_data_dir": "data/no_label/unit",
                             "speaker": "unit", "language": "zh",
                             "auto_labeling": {"max_decode_tokens": 700}})
        self.assertEqual(result["auto_labeling"]["max_decode_tokens"], 700)


class TestV3SliceMetadata(unittest.TestCase):
    @staticmethod
    def chunks():
        return [{"audio": f"work/unit/chunk_{i}.wav", "start_sample": a,
                 "end_sample": b, "sample_rate": 1000, "num_samples": b - a}
                for i, (a, b) in enumerate(((0, 1000), (1000, 2500), (6001, 7001)))]

    def test_source_times_prev_uid_and_long_gap(self):
        original = self.chunks()
        saved = deepcopy(original)
        result = slice_metadata("data/no_label/unit/song.wav", original)
        self.assertEqual(result[0]["source_start_s"], 0.)
        self.assertEqual(result[1]["source_end_s"], 2.5)
        self.assertEqual(result[1]["prev_uid"], "chunk_0")
        self.assertIsNone(result[0]["prev_uid"])
        self.assertIsNone(result[2]["prev_uid"])
        self.assertEqual(original, saved)

    def test_custom_neighbor_gap_is_respected(self):
        result = slice_metadata("data/no_label/unit/song.wav", self.chunks(),
                                neighbor_max_gap_seconds=4.)
        self.assertEqual(result[2]["prev_uid"], "chunk_1")

    def test_invalid_metadata_does_not_silently_reorder_or_clamp(self):
        for field, value in (("start_sample", -1), ("end_sample", 0),
                             ("sample_rate", True), ("num_samples", 999)):
            chunks = self.chunks()
            chunks[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                slice_metadata("data/no_label/unit/song.wav", chunks)
        chunks = self.chunks()
        chunks[1]["start_sample"] = 999
        chunks[1]["num_samples"] = chunks[1]["end_sample"] - 999
        with self.assertRaises(ValueError):
            slice_metadata("data/no_label/unit/song.wav", chunks)


class TestV3ChunkedAsr(unittest.TestCase):
    @staticmethod
    def engine():
        calls = []
        def infer(wave, **kwargs):
            calls.append((wave.copy(), kwargs))
            return SimpleNamespace(text=f"<asr_text>词{len(calls)}<|im_end|>")
        return SimpleNamespace(asr=infer), calls

    def test_twelve_second_chunks_memory_two_and_short_tail(self):
        engine, calls = self.engine()
        wave = np.arange(37 * 16000, dtype=np.float32)
        options = effective_auto_labeling({"asr_context": "提示", "asr_memory_chunks": 2})
        parts = _qwen_chunked_asr(engine, wave, "Chinese", options)
        self.assertEqual(len(parts), 4)
        self.assertEqual([len(x[0]) for x in calls], [192000, 192000, 192000, 16000])
        self.assertEqual(calls[-1][1]["context"], "提示\n词2\n词3")
        self.assertEqual(calls[-1][1]["memory_chunks"], 2)
        self.assertLess(calls[-1][1]["chunk_size_sec"], 1.02)
        np.testing.assert_array_equal(np.concatenate([x[0] for x in calls]), wave)

    def test_memory_zero_disables_generated_context(self):
        engine, calls = self.engine()
        _qwen_chunked_asr(engine, np.zeros(13 * 16000, np.float32), "Chinese",
                          effective_auto_labeling({"asr_memory_chunks": 0}))
        self.assertTrue(all(call[1]["context"] is None for call in calls))

    def test_realmodels_adapter_passes_limits_and_rejects_earlier_unclosed_chunk(self):
        # mock只替代原生模型与logits指针，实际RealModels.asr参数和闭合校验照常执行。
        from preprocessing.vocal2midi_primary.inference.qwen3asr_dml import runtime, llama
        logits = (ctypes.c_float * 4)(0., 0., 0., 0.)
        original_sample = llama.LlamaSampler.sample
        for fail_first in (False, True):
            with self.subTest(fail_first=fail_first):
                calls, created = [], {}
                next_token = [3]
                def sample(_sampler, _ctx, _idx=-1, **_kwargs):
                    return next_token[0]
                engine = SimpleNamespace(model=SimpleNamespace(vocab=object(), eos_token=3), ID_IM_END=2)
                def decode(*_args, **_kwargs):
                    llama.LlamaSampler.sample(object(), object())
                    return SimpleNamespace(is_aborted=False, stable_tokens=[1])
                engine._decode = decode
                def infer(wave, **kwargs):
                    next_token[0] = 1 if fail_first and not calls else 3
                    calls.append((len(wave), kwargs))
                    engine._decode()
                    return SimpleNamespace(text=f"<asr_text>句{len(calls)}<|im_end|>")
                engine.asr = infer
                model = SimpleNamespace(_engine=engine, encoder_frontend_providers=["CPUExecutionProvider"],
                                        encoder_backend_providers=["CPUExecutionProvider"], decoder_backend="cpu")
                def create(*_args, **kwargs):
                    created.update(kwargs)
                    return model
                with patch.object(runtime.Qwen3ASRDmlModel, "from_model_path", side_effect=create), \
                     patch.object(llama.LlamaSampler, "sample", sample), \
                     patch.object(llama, "llama_vocab_n_tokens", return_value=4), \
                     patch.object(llama, "llama_get_logits_ith", return_value=logits), \
                     patch.dict("os.environ", {}, clear=False):
                    adapter = RealModels({"llama_runtime_dir": "checkpoints/vocal2midi2/llama_runtime"})
                    if fail_first:
                        with self.assertRaisesRegex(ValueError, "asr_not_closed"):
                            adapter.asr(np.zeros(25 * 16000, np.float32), 16000, "zh")
                    else:
                        result = adapter.asr(np.zeros(25 * 16000, np.float32), 16000, "zh")
                        self.assertEqual(result["text"], "句1句2句3")
                        self.assertEqual(result["asr_memory_kind"], "recognized_text_context")
                        self.assertEqual(result["chunk_count"], 3)
                        self.assertEqual(created["chunk_size"], 12.)
                        self.assertEqual(created["memory_chunks"], 2)
                        self.assertEqual(created["max_decode_tokens"], 512)
                        self.assertIs(engine._decode, decode)
        self.assertIs(llama.LlamaSampler.sample, original_sample)


class _TemporaryProjectArtifacts(unittest.TestCase):
    def setUp(self):
        # 所有测试数据只在本项目真实目录创建，并随测试销毁，禁止系统临时目录/VM。
        self.temp = tempfile.TemporaryDirectory(prefix="test_v3_flexible_", dir="work")
        self.root = Path(self.temp.name).relative_to(PROJECT_ROOT) if Path(self.temp.name).is_absolute() else Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write_request(self, options=None):
        root = self.root
        audio = root / "source.wav"
        wave = np.concatenate((tone(4), np.zeros(1200, np.float32), tone(4)))
        sf.write(audio, wave, 1000, subtype="FLOAT")
        source = {"path": audio.as_posix(), "sha256": sha256_file(audio),
                  "speaker": "unit", "language": "zh", "group": "unit:song",
                  "group_resolution": {"resolved_song": "song"}}
        options = effective_auto_labeling(options or {})
        return {"contract": {"dataset": {"dataset_name": "unit", "speaker": "unit",
                                        "label_mode": "auto_vocal2midi2",
                                        "quality_tier": "standard", "stages": ["pretrain"]}},
                "options": {"zh": options}, "sources": [source], "stage": "slicer",
                "binding": digest({"source": source, "options": options}),
                "work_dir": (root / "work").as_posix(), "output_dir": (root / "out").as_posix()}


class TestV3AutoLabelingIntegration(_TemporaryProjectArtifacts):
    def test_global_and_local_recipe_overrides_are_parsed_without_audio(self):
        recipe = {"schema_version": 3, "auto_labeling": {"max_decode_tokens": 640},
                  "datasets": [{"raw_data_dir": "data/no_label/unit",
                                "speaker": "unit", "language": "zh",
                                "auto_labeling": {"max_decode_tokens": 768, "asr_memory_chunks": 4}}]}
        path = self.root / "sources.yaml"
        path.write_text(yaml.safe_dump(recipe, allow_unicode=True), encoding="utf-8")
        source = load_sources(path.as_posix())[0]
        self.assertEqual(source["auto_labeling"]["max_decode_tokens"], 768)
        self.assertEqual(source["auto_labeling"]["asr_memory_chunks"], 4)

    def test_unselected_recipe_still_rejects_invalid_local_options(self):
        recipe = {"schema_version": 3, "datasets": [
            {"name": "kept", "raw_data_dir": "data/no_label/one", "speaker": "unit", "language": "zh"},
            {"name": "ignored", "raw_data_dir": "data/no_label/two", "speaker": "unit",
             "language": "zh", "auto_labeling": {"asr_memory_chunks": True}}]}
        path = self.root / "sources.yaml"
        path.write_text(yaml.safe_dump(recipe, allow_unicode=True), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_sources(path.as_posix(), dataset_names=["kept"])

    def test_real_slicer_worker_resume_and_audio_sha_invalidation(self):
        request = self.write_request({"target_min_seconds": 2.})
        first = run_worker_request(request)
        self.assertFalse(first["real_model_inference"])
        self.assertTrue(first["stages"]["slicer"]["executed_this_run"])
        self.assertEqual(first["completed_through"], "slicer")
        chunks = first["recording_details"][0]["slicer"]["chunks"]
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[1]["prev_uid"], chunks[0]["uid"])
        self.assertIn("source_start_s", chunks[0])
        self.assertEqual(first["recording_details"][0]["slicer"]["slicing_options"]["target_min_seconds"], 2.)
        resumed = run_worker_request(request)
        self.assertEqual(resumed["stages"]["slicer"]["reused_items"], 1)
        self.assertFalse(resumed["stages"]["slicer"]["executed_this_run"])
        # 改写一个切片字节后必须重做slicer，不能仅凭旧成功标志跳过。
        Path(chunks[0]["audio"]).write_bytes(b"tampered")
        recomputed = run_worker_request(request)
        self.assertTrue(recomputed["stages"]["slicer"]["executed_this_run"])
        self.assertEqual(sha256_file(chunks[0]["audio"]), sha256_file(recomputed["recording_details"][0]["slicer"]["chunks"][0]["audio"]))
        self.assertNotEqual(Path(chunks[0]["audio"]).read_bytes(), b"tampered")

    def test_worker_cli_uses_relative_request_and_preserves_partial_stage(self):
        request = self.write_request()
        request_path, result_path = self.root / "request.json", self.root / "result.json"
        atomic_json(request_path, request)
        process = subprocess.run([sys.executable, "-B", "-m", "preprocessing.auto_label",
                                  "--worker-request", request_path.as_posix(),
                                  "--worker-result", result_path.as_posix()],
                                 cwd=".", capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        result = json.loads(result_path.read_text(encoding="utf-8"))
        self.assertEqual(result["completed_through"], "slicer")
        self.assertFalse(result["real_model_inference"])
        self.assertEqual(result["binding"], request["binding"])

    def test_all_five_worker_stages_and_rejected_predecessor_topology(self):
        request = self.write_request({"target_min_seconds": 1.})
        # 三个短句由长静音强制隔开，第二句ASR失败后第三句不能跳接第一句。
        wave = np.concatenate((tone(2), np.zeros(1200, np.float32), tone(2),
                               np.zeros(1200, np.float32), tone(2)))
        source = request["sources"][0]
        sf.write(source["path"], wave, 1000, subtype="FLOAT")
        source["sha256"] = sha256_file(source["path"])
        request["stage"] = "all"
        request["binding"] = digest({"source": source, "options": request["options"]})
        call_count = [0]
        def event(wave):
            return {"start": 0., "end": len(wave) / 1000, "duration": len(wave) / 1000,
                    "label": "a", "word_index": 0}
        class Models:
            def __init__(self, _options):
                pass
            def close(self):
                pass
            def asr(self, wave, _sr, _language):
                call_count[0] += 1
                if call_count[0] == 2:
                    raise ValueError("unit_filtered_middle")
                return {"text": "啊", "confidence": {"value": .9}}
            def tifa(self, wave, _sr, _text, _language):
                return {"phone_events": [event(wave)], "words": [], "units": [],
                        "confidence": {"value": .9}}
            def game(self, wave, _sr, _alignment):
                return {"note_events": [dict(event(wave), slur=0)],
                        "score_semantics": "unit_no_real_inference"}
        def aligned(tifa, game, _duration, **_kwargs):
            return {"phone_events": tifa["phone_events"], "note_events": game["note_events"],
                    "words": [], "units": [], "vowel_onset_errors_s": [0.]}
        with patch("preprocessing.vocal2midi_runtime.RealModels", Models), \
             patch("preprocessing.vocal2midi_runtime.align_word_notes", side_effect=aligned):
            result = run_worker_request(request)
            self.assertEqual(len(result["rows"]), 2)
            self.assertIsNone(result["rows"][1]["prev_uid"])
            self.assertEqual(result["rows"][1]["source_audio"], source["path"])
            self.assertEqual(result["rows"][1]["csv"]["source_end_s"], len(wave) / 1000)
            self.assertEqual(result["rejected_count"], 1)
            self.assertTrue(all(result["stages"][stage]["executed"] for stage in STAGES))
            repeated = run_worker_request(request)
        self.assertEqual(repeated["accepted_count"], 3)
        # slicer 每录音只有一个收据，其它四阶段按切片各有独立收据。
        self.assertEqual(repeated["stages"]["slicer"]["reused_items"], 1)
        self.assertTrue(all(repeated["stages"][stage]["reused_items"] >= 2 for stage in STAGES[1:]))

    def test_public_report_csv_and_jsonl_publish_source_topology(self):
        request = self.write_request({"target_min_seconds": 1.})
        source = request["sources"][0]
        dataset = {**request["contract"]["dataset"], "name": "unit", "language": "zh",
                   "audio_files": [source["path"]], "auto_labeling": {"max_decode_tokens": 700}}
        def preflight(options, **_kwargs):
            # 只替身推理模型，使用真实词典摘要，覆盖最终发布前的词典一致性复核。
            from basics.phonemes import normalize_phoneme_policy
            bindings = normalize_phoneme_policy(options)["dictionary_sha256"]
            return {"options": options, "source_files": bindings, "model_files": {},
                    "environment": {"unit": True}}
        def fake_worker(command, **_kwargs):
            # 只替代模型推理；公开发布路径、元数据与输出SHA仍走真实入口。
            self.assertEqual(command[command.index("-m") + 1], "preprocessing.auto_label")
            pending = json.loads(Path(command[command.index("--worker-request") + 1]).read_text(encoding="utf-8"))
            self.assertEqual(pending["options"]["zh"]["max_decode_tokens"], 700)
            audio = self.root / "published.wav"
            sf.write(audio, tone(1), 1000, subtype="FLOAT")
            row = {"uid": "published", "audio": audio.as_posix(), "language": "zh",
                   "phone_events": [{"label": "SP"}], "source_audio": source["path"],
                   "source_start_s": 0., "source_end_s": 1., "prev_uid": None,
                   "csv": {"name": "published", "text": "啊", "ph_seq": "SP", "ph_dur": "1",
                           "ph_num": "1", "note_seq": "rest", "note_dur": "1", "note_slur": "0",
                           "speaker": "unit", "language": "zh", "source_audio": source["path"],
                           "source_group": "song", "source_start_s": 0., "source_end_s": 1., "prev_uid": None}}
            result = {"binding": pending["binding"], "passed": True, "errors": [], "rows": [row],
                      "stages": {}, "output_files": {audio.as_posix(): sha256_file(audio)}}
            atomic_json(command[command.index("--worker-result") + 1], result)
            return SimpleNamespace(returncode=0)
        with patch("preprocessing.auto_label.model_preflight", side_effect=preflight), \
             patch("preprocessing.auto_label.subprocess.run", side_effect=fake_worker):
            report = auto_label_dataset(dataset, {"llama_runtime_dir": "checkpoints/vocal2midi2/llama_runtime"},
                                        self.root / "published", stage="pretrain")
        self.assertTrue(report["passed"], report.get("errors"))
        with Path(report["csv_path"]).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(rows[0]["source_end_s"], "1.0")
        jsonl = json.loads(Path(report["jsonl_path"]).read_text(encoding="utf-8"))
        self.assertIsNone(jsonl["prev_uid"])
        for path, expected in report["output_files"].items():
            self.assertEqual(sha256_file(path), expected)


if __name__ == "__main__":
    unittest.main()
