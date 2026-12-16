"""G.7整曲LUFS对齐专项：真实CPU数值算法，独立官方48kHz reference。

合成信号只检验量纲、门限、纯标量与磁盘FLOAT/SHA合同；不加载模型/GPU。
独立参考使用ITU-R BS.1770-5 Annex1表1/2的字面系数和scipy.lfilter，
不调用被测系数生成器、K滤波器、能量前缀和或门控实现作为预期结果。
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
from scipy.signal import lfilter

from preprocessing.auto_label import auto_label_dataset, run_worker_request
from preprocessing.auto_label_contract import PROJECT_ROOT, atomic_json, digest, sha256_file
from preprocessing.dataset_config import effective_auto_labeling
from preprocessing.loudness import (
    LOUDNESS_DEFAULTS, LOUDNESS_FIELDS, k_weighting_sos, loudness_options,
    measure_gated_lufs, normalize_recording, true_peak_dbfs)


# 来自官方Annex1表1/2，不从生产模块导入或由生产公式生成。
# https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1770-5-202311-I!!PDF-E.pdf
ITU_48K_SHELF_B = [1.53512485958697, -2.69169618940638, 1.19839281085285]
ITU_48K_SHELF_A = [1., -1.69065929318241, .73248077421585]
ITU_48K_RLB_B = [1., -2., 1.]
ITU_48K_RLB_A = [1., -1.99004745483398, .99007225036621]


def reference_lufs_48k(audio):
    """直接按标准定义逐窗计算，舍弃尾部不足19200采样的部分。"""
    filtered = lfilter(ITU_48K_SHELF_B, ITU_48K_SHELF_A, np.asarray(audio, np.float64))
    filtered = lfilter(ITU_48K_RLB_B, ITU_48K_RLB_A, filtered)
    powers = []
    for start in range(0, len(filtered) - 19200 + 1, 4800):
        powers.append(float(np.mean(filtered[start:start + 19200] ** 2)))
    powers = np.asarray(powers)
    if not len(powers):
        return None
    levels = np.full(len(powers), -np.inf)
    positive = powers > 0
    levels[positive] = -.691 + 10 * np.log10(powers[positive])
    absolute = levels > -70
    if not absolute.any():
        return None
    relative_level = -.691 + 10 * np.log10(powers[absolute].mean()) - 10
    kept = absolute & (levels > relative_level)
    return float(-.691 + 10 * np.log10(powers[kept].mean())) if kept.any() else None


def sine(seconds, sr=48000, amplitude=.1, frequency=997., phase=0.):
    t = np.arange(round(seconds * sr), dtype=np.float64) / sr
    return amplitude * np.sin(2 * np.pi * frequency * t + phase)


class TestV3GatedLufsReference(unittest.TestCase):
    def test_generated_coefficients_match_independent_itu_table(self):
        expected = np.array([
            [*ITU_48K_SHELF_B, *ITU_48K_SHELF_A],
            [*ITU_48K_RLB_B, *ITU_48K_RLB_A]])
        np.testing.assert_allclose(k_weighting_sos(48000), expected, atol=5e-13, rtol=0)

    def test_mixed_audio_matches_independent_double_gate_reference(self):
        rng = np.random.default_rng(7)
        wave = np.concatenate((sine(2., amplitude=.07),
                               np.zeros(48000), sine(1., amplitude=.0005),
                               rng.normal(0, .02, 57491)))
        self.assertAlmostEqual(measure_gated_lufs(wave, 48000), reference_lufs_48k(wave), places=8)

    def test_mono_997hz_minus20_dbfs_peak_is_approximately_minus23_lufs(self):
        measured = measure_gated_lufs(sine(2.), 48000)
        self.assertAlmostEqual(measured, -23., delta=.03)

    def test_incomplete_tail_is_discarded_instead_of_padded_or_rounded(self):
        wave = sine(.4)
        tail = np.full(2399, .9)
        self.assertAlmostEqual(measure_gated_lufs(np.concatenate((wave, tail)), 48000),
                               measure_gated_lufs(wave, 48000), places=12)
        self.assertIsNone(measure_gated_lufs(sine(.399), 48000))

    def test_silence_empty_and_absolute_gate_produce_null(self):
        for wave in (np.array([], dtype=np.float32), np.zeros(48000),
                     sine(1., amplitude=1e-6)):
            self.assertIsNone(measure_gated_lufs(wave, 48000))

    def test_relative_gate_excludes_quiet_but_above_absolute_floor(self):
        loud = sine(3., amplitude=.1)
        quiet = sine(3., amplitude=.001)
        wave = np.concatenate((loud, np.zeros(48000), quiet))
        self.assertGreater(reference_lufs_48k(quiet), -70.)
        self.assertAlmostEqual(measure_gated_lufs(wave, 48000),
                               reference_lufs_48k(wave), places=8)
        self.assertAlmostEqual(measure_gated_lufs(wave, 48000),
                               measure_gated_lufs(loud, 48000), delta=.25)

    def test_amplitude_scaling_changes_lufs_by_exact_db(self):
        wave = sine(1., amplitude=.1) + sine(1., amplitude=.03, frequency=2200)
        delta = measure_gated_lufs(wave * 2, 48000) - measure_gated_lufs(wave, 48000)
        self.assertAlmostEqual(delta, 20 * np.log10(2), places=10)

    def test_44100_and_48000_measurements_have_consistent_units(self):
        self.assertAlmostEqual(measure_gated_lufs(sine(2., sr=44100), 44100),
                               measure_gated_lufs(sine(2.), 48000), delta=.02)


class TestV3WholeRecordingGain(unittest.TestCase):
    def test_target_is_reached_by_one_scalar_without_filter_output(self):
        wave = (sine(2., amplitude=.03) + sine(2., amplitude=.015, frequency=333.)).astype(np.float32)
        original = wave.copy()
        result, audit = normalize_recording(wave, 48000)
        scalar = 10 ** (audit["applied_gain_db"] / 20)
        expected = (wave.astype(np.float64) * scalar).astype(np.float32)
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(wave, original)
        self.assertAlmostEqual(measure_gated_lufs(result, 48000), -19., delta=2e-6)
        self.assertTrue(np.array_equal(np.signbit(result), np.signbit(wave)))

    def test_dynamic_envelope_and_polarity_ratios_remain_invariant(self):
        # 不对称周期叠加包络/句间强弱；任何滤波、压缩、分片拉升都会破坏下式。
        carrier = sine(3., amplitude=.03) + sine(3., amplitude=.01, frequency=1994., phase=.7)
        envelope = np.linspace(.2, 1., len(carrier))
        wave = (carrier * envelope).astype(np.float32)
        result, audit = normalize_recording(wave, 48000)
        scalar = 10 ** (audit["applied_gain_db"] / 20)
        np.testing.assert_allclose(result, wave.astype(np.float64) * scalar, rtol=7e-8, atol=1e-12)
        for source in (wave, result):
            self.assertGreater(source.max(), 0)
            self.assertLess(source.min(), 0)
        self.assertAlmostEqual(float(result.max() / -result.min()),
                               float(wave.max() / -wave.min()), delta=2e-7)
        early = np.sqrt(np.mean(wave[:48000].astype(np.float64) ** 2))
        late = np.sqrt(np.mean(wave[-48000:].astype(np.float64) ** 2))
        early_out = np.sqrt(np.mean(result[:48000].astype(np.float64) ** 2))
        late_out = np.sqrt(np.mean(result[-48000:].astype(np.float64) ** 2))
        self.assertAlmostEqual(late_out / early_out, late / early, places=7)

    def test_positive_and_negative_gain_budgets_are_respected(self):
        for wave, wanted in ((sine(1., amplitude=.004), 18.),
                             (sine(1., amplitude=.8), -3.)):
            options = {} if wanted == 18. else {"target_lufs": -40., "max_gain_db": 3.}
            _result, audit = normalize_recording(wave, 48000, options)
            self.assertAlmostEqual(audit["applied_gain_db"], wanted, places=8)

    def test_near_silence_below_minus55_is_not_amplified(self):
        wave = sine(1., amplitude=.0005).astype(np.float32)
        self.assertLess(measure_gated_lufs(wave, 48000), -55.)
        result, audit = normalize_recording(wave, 48000)
        self.assertEqual(audit["applied_gain_db"], 0.)
        self.assertEqual(audit["loudness_reason"], "below_minus55_lufs")
        np.testing.assert_array_equal(result, wave)

    def test_empty_silence_and_short_recordings_keep_zero_gain(self):
        for wave in (np.zeros(48000, np.float32), np.zeros(0, np.float32), sine(.25).astype(np.float32)):
            result, audit = normalize_recording(wave, 48000)
            self.assertEqual(audit["applied_gain_db"], 0.)
            self.assertIsNone(audit["measured_lufs"])
            np.testing.assert_array_equal(result, wave)
            json.dumps(audit, allow_nan=False)

    def test_disabled_is_exact_passthrough_but_still_reports_measurements(self):
        wave = sine(1., amplitude=1.5).astype(np.float32)
        result, audit = normalize_recording(wave, 48000, {"loudness_norm_enabled": False})
        np.testing.assert_array_equal(result, wave)
        self.assertEqual(audit["applied_gain_db"], 0.)
        self.assertIsNotNone(audit["measured_lufs"])
        self.assertEqual(audit["true_peak_dbfs_before"], audit["true_peak_dbfs_after"])
        self.assertGreater(result.max(), 1.)

    def test_true_peak_detects_intersample_peak_above_sample_peak(self):
        wave = sine(1., amplitude=.9, frequency=12000, phase=np.pi / 4)
        sample_peak = 20 * np.log10(np.max(np.abs(wave)))
        self.assertGreater(true_peak_dbfs(wave), sample_peak + 2.)
        self.assertIsNone(true_peak_dbfs(np.zeros(0)))
        self.assertIsNone(true_peak_dbfs(np.zeros(48000)))

    def test_peak_ceiling_reduces_entire_recording_without_local_clipping(self):
        wave = sine(1., amplitude=.9, frequency=12000, phase=np.pi / 4).astype(np.float32)
        result, audit = normalize_recording(wave, 48000, {"target_lufs": -1.})
        self.assertLessEqual(audit["true_peak_dbfs_after"], -1. + 1e-9)
        scalar = 10 ** (audit["applied_gain_db"] / 20)
        np.testing.assert_allclose(result, wave * scalar, rtol=1e-7, atol=1e-8)
        self.assertIn("estimate", audit["true_peak_method"])

    def test_conflicting_peak_and_gain_budget_is_reported(self):
        wave = sine(1., amplitude=20.)
        with self.assertRaisesRegex(ValueError, "loudness_gain_bounds_conflict"):
            normalize_recording(wave, 48000, {"max_gain_db": 3.})

    def test_invalid_audio_or_sample_rate_is_rejected(self):
        for wave, sr in ((np.zeros((2, 500)), 48000),
                         (np.array([np.nan]), 48000),
                         (np.array([np.inf]), 48000),
                         (np.array([1j]), 48000),
                         (np.ones(10), True), (np.ones(10), 0),
                         (np.ones(10), 48000.5)):
            with self.subTest(sr=sr), self.assertRaises(ValueError):
                normalize_recording(wave, sr)


class TestV3LoudnessOptions(unittest.TestCase):
    def test_defaults_and_local_overrides_are_in_full_contract(self):
        first = effective_auto_labeling({})
        for key, value in LOUDNESS_DEFAULTS.items():
            self.assertEqual(first[key], value)
        local = {"loudness_norm_enabled": False, "target_lufs": -20.,
                 "peak_ceiling_dbfs": -2., "max_gain_db": 9.}
        second = effective_auto_labeling(first, local)
        for key, value in local.items():
            self.assertEqual(second[key], value)
        self.assertNotEqual(digest(first), digest(second))

    def test_switch_is_strict_boolean_and_all_numbers_are_finite(self):
        for value in (1, 0, "true", None, np.bool_(True)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                effective_auto_labeling({"loudness_norm_enabled": value})
        for key in ("target_lufs", "peak_ceiling_dbfs", "max_gain_db"):
            for value in (True, None, "18", float("nan"), float("inf")):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    effective_auto_labeling({}, {key: value})

    def test_invalid_global_loudness_cannot_be_hidden_by_valid_local(self):
        with self.assertRaises(ValueError):
            effective_auto_labeling({"loudness_norm_enabled": 1}, {"loudness_norm_enabled": True})
        with self.assertRaises(ValueError):
            effective_auto_labeling({"target_lufs": float("nan")}, {"target_lufs": -19.})

    def test_settings_ranges_and_unknown_are_rejected(self):
        for value in ({"target_lufs": 0.}, {"peak_ceiling_dbfs": .1},
                      {"max_gain_db": -.1}, {"unknown": 1}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                loudness_options(value)


class TestV3LoudnessWorkerIntegration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="test_v3_loudness_", dir="work")
        path = Path(self.temp.name)
        self.root = path.relative_to(PROJECT_ROOT) if path.is_absolute() else path

    def tearDown(self):
        self.temp.cleanup()

    def request(self, options=None, wave=None):
        sr = 16000
        if wave is None:
            wave = np.concatenate((sine(4., sr, .02, 377.), np.zeros(round(1.2 * sr)),
                                   sine(4., sr, .1, 377.))).astype(np.float32)
        path = self.root / "raw.wav"
        sf.write(path, wave, sr, subtype="FLOAT")
        source = {"path": path.as_posix(), "sha256": sha256_file(path),
                  "speaker": "unit", "language": "zh", "group": "unit:song",
                  "group_resolution": {"resolved_song": "song"}}
        options = effective_auto_labeling(options or {})
        return {"contract": {"dataset": {"dataset_name": "unit", "name": "unit",
                                        "speaker": "unit", "language": "zh",
                                        "label_mode": "auto_vocal2midi2",
                                        "quality_tier": "standard", "stages": ["pretrain"]}},
                "binding": digest({"source": source, "options": options}),
                "options": {"zh": options}, "sources": [source], "stage": "slicer",
                "work_dir": (self.root / "work").as_posix(), "output_dir": (self.root / "out").as_posix()}

    def test_one_global_gain_float_storage_original_sha_and_resume(self):
        request = self.request()
        source = request["sources"][0]
        before = sha256_file(source["path"])
        raw, sr = sf.read(source["path"], dtype="float32")
        from preprocessing import loudness
        with patch.object(loudness, "normalize_recording", wraps=normalize_recording) as applied:
            first = run_worker_request(request)
        self.assertEqual(applied.call_count, 1)
        self.assertEqual(first["rejected_count"], 0, first.get("rejections"))
        audit = first["raw_recordings"][0]
        self.assertEqual(audit["sha256"], before)
        self.assertEqual(sha256_file(source["path"]), before)
        chunks = first["recording_details"][0]["slicer"]["chunks"]
        self.assertEqual(len(chunks), 2)
        rebuilt = []
        for chunk in chunks:
            self.assertEqual(sf.info(chunk["audio"]).subtype, "FLOAT")
            values, chunk_sr = sf.read(chunk["audio"], dtype="float32")
            self.assertEqual(chunk_sr, sr)
            rebuilt.append(values)
            self.assertEqual(sha256_file(chunk["audio"]), chunk["audio_sha256"])
            for key in LOUDNESS_FIELDS:
                self.assertEqual(chunk[key], audit[key])
        output = np.concatenate(rebuilt)
        scalar = 10 ** (audit["applied_gain_db"] / 20)
        expected = (raw.astype(np.float64) * scalar).astype(np.float32)
        np.testing.assert_array_equal(output, expected)
        self.assertFalse(np.array_equal(output, raw))
        # 必须只改同一正标量，FLOAT误差限约束在舍入ULP；不能转PCM16。
        nonzero = raw != 0
        relative_error = np.max(np.abs(output[nonzero].astype(np.float64) / raw[nonzero] - scalar)) / scalar
        self.assertLess(relative_error, 7e-8)
        with patch.object(loudness, "normalize_recording", side_effect=AssertionError("断点不应重算整曲")):
            repeated = run_worker_request(request)
        self.assertEqual(repeated["stages"]["slicer"]["reused_items"], 1)
        self.assertEqual(repeated["raw_recordings"], first["raw_recordings"])

    def test_parallel_slicing_keeps_order_rejections_and_resume(self):
        """并发切片不得串写录音、漏算失败记录或改变后续串行恢复的内容。"""
        request = self.request()
        original = request["sources"][0]
        for i, seconds in enumerate((1.5, .12, 2.5, 1., 3.)):
            path = self.root / f"parallel_{i}.wav"
            sf.write(path, sine(seconds, 16000, .12, 300 + i * 37), 16000, subtype="FLOAT")
            request["sources"].append({**original, "path": path.as_posix(), "sha256": sha256_file(path)})
        with patch.dict("os.environ", {"CHAOSINGER_SLICE_WORKERS": "2"}):
            result = run_worker_request(request)
        ordered = [s["path"] for s in request["sources"]]
        self.assertEqual([s["path"] for s in result["raw_recordings"]], ordered)
        self.assertEqual([r["source"] for r in result["rejections"]], [ordered[2]])
        self.assertEqual([r["source"] for r in result["recording_details"]], ordered[:2] + ordered[3:])
        self.assertEqual(result["stages"]["slicer"]["successful_items"], 5)
        with patch.dict("os.environ", {"CHAOSINGER_SLICE_WORKERS": "0"}):
            resumed = run_worker_request(request)
        self.assertEqual(resumed["stages"]["slicer"]["reused_items"], 5)
        self.assertEqual(resumed["recording_details"], result["recording_details"])
        self.assertEqual(resumed["rejections"], result["rejections"])

    def test_disabled_float_output_preserves_over_full_scale_values(self):
        request = self.request({"loudness_norm_enabled": False},
                               sine(1., sr=16000, amplitude=1.5).astype(np.float32))
        result = run_worker_request(request)
        chunk = result["recording_details"][0]["slicer"]["chunks"][0]
        wave, _sr = sf.read(chunk["audio"], dtype="float32")
        raw, _sr = sf.read(request["sources"][0]["path"], dtype="float32")
        self.assertGreater(wave.max(), 1.)
        np.testing.assert_array_equal(wave, raw)
        self.assertEqual(sf.info(chunk["audio"]).subtype, "FLOAT")

    def test_gain_change_binds_new_slices_instead_of_reusing_stale_receipt(self):
        first_request = self.request({"target_lufs": -19.})
        first = run_worker_request(first_request)
        changed = deepcopy(first_request)
        changed["options"]["zh"]["target_lufs"] = -23.
        changed["binding"] = digest({"source": changed["sources"], "options": changed["options"]})
        second = run_worker_request(changed)
        self.assertTrue(second["stages"]["slicer"]["executed_this_run"])
        self.assertNotEqual(first["raw_recordings"][0]["applied_gain_db"],
                            second["raw_recordings"][0]["applied_gain_db"])
        self.assertNotEqual(first["recording_details"][0]["slicer"]["chunks"][0]["audio_sha256"],
                            second["recording_details"][0]["slicer"]["chunks"][0]["audio_sha256"])

    def test_report_raw_recordings_and_jsonl_contain_identical_four_fields(self):
        request = self.request()
        request["stage"] = "all"
        source = request["sources"][0]
        dataset = {**request["contract"]["dataset"], "audio_files": [source["path"]],
                   "auto_labeling": {"target_lufs": -21.}}
        def event(wave, sr, label):
            duration = len(wave) / sr
            return {"start": 0., "end": duration, "duration": duration, "label": label, "word_index": 0}
        class Models:
            def __init__(self, _options):
                pass
            def close(self):
                pass
            def asr(self, _wave, _sr, _language):
                return {"text": "啊", "confidence": {"value": .9}}
            def tifa(self, wave, sr, _text, _language):
                return {"phone_events": [event(wave, sr, "SP")], "words": [], "units": [],
                        "confidence": {"value": .9}}
            def game(self, wave, sr, _alignment):
                return {"note_events": [dict(event(wave, sr, "rest"), slur=0)],
                        "score_semantics": "unit_no_real_inference"}
        def alignment(tifa, game, _duration, **_kwargs):
            return {"phone_events": tifa["phone_events"], "note_events": game["note_events"],
                    "words": [], "units": [], "vowel_onset_errors_s": [0.]}
        def preflight(options, **_kwargs):
            # 只替身推理模型，使用真实词典摘要，覆盖最终发布前的词典一致性复核。
            from basics.phonemes import normalize_phoneme_policy
            bindings = normalize_phoneme_policy(options)["dictionary_sha256"]
            return {"options": options, "source_files": bindings, "model_files": {}, "environment": {"unit": True}}
        def execute(command, **_kwargs):
            pending = json.loads(Path(command[command.index("--worker-request") + 1]).read_text(encoding="utf-8"))
            result = run_worker_request(pending)
            atomic_json(command[command.index("--worker-result") + 1], result)
            return SimpleNamespace(returncode=0)
        with patch("preprocessing.auto_label.model_preflight", side_effect=preflight), \
             patch("preprocessing.auto_label.subprocess.run", side_effect=execute), \
             patch("preprocessing.vocal2midi_runtime.RealModels", Models), \
             patch("preprocessing.vocal2midi_runtime.align_word_notes", side_effect=alignment):
            report = auto_label_dataset(dataset, {"llama_runtime_dir": "checkpoints/vocal2midi2/llama_runtime"},
                                        self.root / "public", stage="pretrain")
        self.assertTrue(report["passed"], report.get("errors", report.get("rejections")))
        audit = report["raw_recordings"][0]
        self.assertEqual(audit["sha256"], source["sha256"])
        self.assertEqual(audit["loudness_options"]["target_lufs"], -21.)
        rows = [json.loads(line) for line in Path(report["jsonl_path"]).read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["source_audio_sha256"], source["sha256"])
        for row in rows:
            for field in LOUDNESS_FIELDS:
                self.assertEqual(row[field], audit[field])
            self.assertEqual(row["audio_sha256"], sha256_file(row["audio"]))
            self.assertEqual(len(row["item_input_sha256"]), 64)
        self.assertEqual(rows[1]["prev_uid"], rows[0]["uid"])
        for path, expected in report["output_files"].items():
            self.assertEqual(sha256_file(path), expected)


if __name__ == "__main__":
    unittest.main()
