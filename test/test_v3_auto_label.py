"""自动标注合同与真实门禁；合成信号只用于时轴单测，不冒充模型推理。

默认 unittest 只验证确定性规则。--real 显式执行真实原录音完整链路，随后
再调用一次公开入口验证SHA断点复用，最终收据写入artifacts/v3_gates。
"""
from __future__ import annotations

from pathlib import Path
import contextlib
import csv
import importlib
import io
import json
import os
import sys
import tempfile
import unittest

import numpy as np

from preprocessing.auto_label_contract import (PROJECT_ROOT, STAGES, atomic_bytes, atomic_json,
    canonical, digest, exclusive_run, load_stage, relative_path, save_stage, sha256_file, validate_events)
from preprocessing.auto_label import auto_label_dataset, normalize_options
from preprocessing.vocal2midi_runtime import slice_recording, vowel_units, align_word_notes
from test.test_v3_original_fixture import original_item, original_fixture_guard, verify_original_fixtures

os.environ['NUMBA_CACHE_DIR'] = str((PROJECT_ROOT / 'artifacts/vocal2midi_runtime/numba').resolve())


class TestAutoLabelContract(unittest.TestCase):
    def setUp(self):
        Path('artifacts/vocal2midi_unit').mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir='artifacts/vocal2midi_unit')
        self.root = Path(self.temp.name)
        if self.root.is_absolute():
            self.root = self.root.relative_to(PROJECT_ROOT)
    def tearDown(self):
        self.temp.cleanup()

    def test_fixed_project_root(self):
        from basics.config import PROJECT_ROOT as config_root
        self.assertEqual(PROJECT_ROOT, config_root)

    def test_absolute_paths_rejected_cross_platform(self):
        for name in ('C:/tmp/x', r'C:\tmp\x', 'C:relative', '/tmp/x', r'\rooted', r'\\server\share\x'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                relative_path(name)

    def test_output_escape_rejected(self):
        for name in ('../v2/artifacts/x', 'artifacts/../../x', 'data/no_label/x'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                relative_path(name, output=True)

    def test_foreign_cwd_guard(self):
        original = Path.cwd()
        try:
            os.chdir(self.root)
            with self.assertRaises(RuntimeError):
                atomic_json('artifacts/never_written.json', {'x': 1})
            self.assertFalse(Path('artifacts').exists())
        finally:
            os.chdir(original)

    def test_atomic_and_resume_content_sha(self):
        artifact, receipt = self.root/'data.bin', self.root/'stage.json'
        atomic_bytes(artifact, b'real persisted bytes')
        save_stage(receipt, 'bound', {'tokens': ['a']}, [artifact])
        self.assertEqual(load_stage(receipt, 'bound'), {'tokens': ['a']})
        self.assertIsNone(load_stage(receipt, 'changed-model'))
        artifact.write_bytes(b'changed bytes')
        self.assertIsNone(load_stage(receipt, 'bound'))

    def test_receipt_tamper_rejected(self):
        receipt = self.root/'stage.json'
        save_stage(receipt, 'bound', {'tokens': ['a']})
        x = json.loads(receipt.read_text(encoding='utf-8'))
        x['data']['tokens'] = ['oov']
        receipt.write_text(json.dumps(x), encoding='utf-8')
        self.assertIsNone(load_stage(receipt, 'bound'))

    def test_corrupted_receipt_shape_recomputed(self):
        for value in (None, [], True, {'schema_version':3,'files':[],'data':{}}):
            receipt = self.root/'bad.json'
            receipt.write_text(json.dumps(value), encoding='utf-8')
            self.assertIsNone(load_stage(receipt, 'bound'))

    def test_json_nan_rejected(self):
        with self.assertRaises(ValueError):
            canonical({'confidence': float('nan')})

    def test_exclusive_does_not_steal(self):
        lock = self.root/'lock'
        lock.write_text('other worker', encoding='utf-8')
        with self.assertRaises(RuntimeError), exclusive_run(lock):
            self.fail('must not acquire')
        self.assertEqual(lock.read_text(encoding='utf-8'), 'other worker')

    def test_closed_timeline_and_invalid_cases(self):
        validate_events([{'start': 0, 'end': 1}], 1, kind='phone')
        for events in ([], [{'start': .1, 'end': 1}], [{'start': 0, 'end': .9}],
                       [{'start': 0, 'end': .7}, {'start': .6, 'end': 1}],
                       [{'start': 0, 'end': 0}], [{'start': 0, 'end': float('nan')}]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                validate_events(events, 1, kind='phone')

    def test_runtime_defaults_to_checkpoint_directory(self):
        # 默认运行库随冻结输入归位；不能继续要求显式填写旧artifacts路径。
        options = normalize_options({})
        self.assertEqual(Path(options['llama_runtime_dir']).resolve(),
                         Path('checkpoints/vocal2midi2/llama_runtime').resolve())

    def test_unknown_option_not_silent(self):
        with self.assertRaisesRegex(ValueError, '未知'):
            normalize_options({'flow_fake_option': 1})

    def test_registered_normalized_root_is_supported(self):
        import soundfile as sf
        from preprocessing.auto_label import _sources
        audio_dir = self.root/'wavs'
        audio_dir.mkdir()
        audio = audio_dir/'song_0001.wav'
        sf.write(audio, np.zeros(500, np.float32), 1000)
        before = sha256_file(audio)
        source = {'name':'normalized','label_mode':'auto_vocal2midi2','speaker':'explicit',
                  'language':'zh','root':self.root.as_posix(),'audio_dir':'wavs'}
        rows = _sources(source)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['speaker'], 'explicit')
        self.assertEqual(rows[0]['sha256'], before)
        self.assertEqual(sha256_file(audio), before)

    def test_no_empty_success(self):
        result = auto_label_dataset({'name': 'empty', 'label_mode': 'auto_vocal2midi2',
            'speaker': 'explicit', 'language': 'zh', 'audio_files': []},
            {}, self.root/'empty')
        self.assertFalse(result['passed'])
        self.assertFalse(result['real_model_inference'])
        self.assertEqual(result['csv_rows'], 0)


class TestBreathPreservingSlicer(unittest.TestCase):
    @staticmethod
    def tone(seconds, sr=1000):
        t = np.arange(round(seconds*sr), dtype=np.float32)/sr
        return .2*np.sin(2*np.pi*123*t)

    def test_continuous_long_vowel_filtered(self):
        with self.assertRaisesRegex(ValueError, 'oversized_unsegmentable'):
            slice_recording(self.tone(36.5), 1000)

    def test_trailing_vowel_not_cut_at_twelve(self):
        wave = np.concatenate([np.zeros(300, np.float32), self.tone(36.5)])
        with self.assertRaisesRegex(ValueError, 'oversized_unsegmentable'):
            slice_recording(wave, 1000)

    def test_true_breath_merge_preserves_every_sample(self):
        wave = np.concatenate([self.tone(8.9), np.zeros(800, np.float32), self.tone(8.3)])
        ranges = slice_recording(wave, 1000)
        self.assertEqual(len(ranges), 1)
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], len(wave))
        self.assertTrue(all(250 <= b-a <= 36000 for a,b in ranges))
        np.testing.assert_array_equal(np.concatenate([wave[a:b] for a,b in ranges]), wave)
        for _, b in ranges[:-1]:
            self.assertTrue(np.all(wave[b-100:b+100] == 0))

    def test_leading_breath_and_tail_preserved(self):
        wave = np.concatenate([np.full(300, .0001, np.float32), self.tone(2), np.full(700, .0001, np.float32)])
        ranges = slice_recording(wave, 1000)
        np.testing.assert_array_equal(np.concatenate([wave[a:b] for a,b in ranges]), wave)

    def test_too_short_rejected(self):
        with self.assertRaises(ValueError):
            slice_recording(self.tone(.2), 1000)


class TestMonotonicSyllables(unittest.TestCase):
    def test_multisyllable_keeps_melisma_and_new_syllable(self):
        def ph(a,b,label,i):
            return {'start': a,'end': b,'duration': b-a,'label': label,'phone_index': i,'word_index': 0}
        phones = [ph(0,.1,'h',0),ph(.1,.4,'eh',1),ph(.4,.6,'l',2),ph(.6,1.,'ow',3)]
        words = [{'text':'hello','start':0.,'end':1.,'phones':phones}]
        units = vowel_units(words, 1., 'en')
        self.assertEqual([u['lyric'] for u in units], ['', 'hello', '+'])
        raw = []
        for a,b,m in ((0.,.1,None),(.1,.3,60.),(.3,.6,62.),(.6,.8,64.),(.8,1.,65.)):
            raw.append({'start':a,'end':b,'duration':b-a,'midi':m,'rest':m is None})
        result = align_word_notes({'words':words,'phone_events':phones,'units':units}, {'note_events':raw}, 1.)
        active = [n for n in result['note_events'] if not n['rest']]
        self.assertEqual([n['slur'] for n in active], [0,1,0,1])
        self.assertEqual([n['vowel_phone_index'] for n in active], [1,1,3,3])
        self.assertEqual(result['vowel_onset_errors_s'], [0.,0.])

    def test_zero_lexical_vowels_rejected(self):
        with self.assertRaisesRegex(ValueError, 'without_vowel'):
            vowel_units([{'text':'x','start':0.,'end':1.,'phones':[{'label':'k','start':0.,'end':1.}]}], 1., 'en')


class TestPublicImportIsolation(unittest.TestCase):
    def test_all_vendor_sources_use_independent_namespace(self):
        import inference
        original, path = inference, list(sys.path)
        checked = []
        for p in sorted(Path('preprocessing/vocal2midi_primary').rglob('*.py')):
            parts = list(p.with_suffix('').parts)
            if parts[-1] == '__init__':
                parts.pop()
            name = '.'.join(parts)
            if name in checked:
                continue
            importlib.import_module(name)
            checked.append(name)
        self.assertIs(sys.modules['inference'], original)
        self.assertEqual(sys.path, path)
        self.assertNotIn('gguf', sys.modules)
        self.assertGreaterEqual(len(checked), 70)

    def test_singer_and_auto_label_share_process(self):
        import inference
        from modules.neural.split import AcousticSinger, VarianceSinger
        from inference.native import Singer
        original = inference
        path = list(sys.path)
        public = importlib.import_module('preprocessing.auto_label')
        importlib.import_module('preprocessing.vocal2midi_primary.inference.qwen3asr_dml.runtime')
        importlib.import_module('preprocessing.vocal2midi_primary.inference.TiFA.aligner')
        importlib.import_module('preprocessing.vocal2midi_primary.inference.API.game_api')
        self.assertIs(sys.modules['inference'], original)
        self.assertEqual(sys.path, path)
        self.assertNotIn('gguf', sys.modules)
        self.assertTrue(callable(public.auto_label_dataset))
        self.assertEqual(AcousticSinger.__module__, 'modules.neural.split')
        self.assertEqual(Singer.__module__, 'inference.native')
        self.assertEqual(VarianceSinger.__module__, 'modules.neural.split')
        self.assertFalse(any('vocal2midi_primary' in str(p) for p in sys.path))


@original_fixture_guard()
def run_real_gate(language='zh'):
    """共用一条中/日原音；真实 ASR 不读取 fixture 中保存的完整标签行。"""
    if language not in ('zh', 'ja'):
        raise ValueError('真实自动标注门禁仅使用白名单中/日原音')
    original = original_item('asr_' + language)
    fixture = verify_original_fixtures()
    # 实际推理仅接收密封 WAV 路径；配套原行 CSV 不进入 ASR。
    input_sha256_before = sha256_file(original['copied_audio'])
    expected_group = 'opencpop:2009' if language == 'zh' else original['speaker'] + ':' + original['name']
    output = 'artifacts/vocal2midi_real_gate' + ('/ja' if language == 'ja' else '')
    gate_path = 'artifacts/v3_gates/auto_label' + ('_ja' if language == 'ja' else '') + '.json'
    dataset = {'name': 'bounded_' + language + '_auto_gate', 'dataset_name': 'bounded_' + language + '_auto_gate',
        'label_mode': 'auto_vocal2midi2', 'speaker': original['speaker'], 'language': language,
        'quality_tier': 'standard', 'stages': ['pretrain'],
        'group': ({'mode': 'regex', 'namespace': 'opencpop',
                   'pattern': r'^(?P<song>\d{4})\d{6}$', 'verified_song_identity': False}
                  if language == 'zh' else {'mode': 'recording', 'namespace': original['speaker'],
                                            'verified_song_identity': False}),
        'audio_files': [original['copied_audio']]}
    import yaml
    current = yaml.safe_load(Path('configs/dataset.yaml').read_text(encoding='utf-8'))
    # 真实短原音门禁显式CPU；正式配置的GPU选择与默认运行时路径保持不变。
    options = {**current['auto_labeling'], 'device': 'cpu',
               **{key: current[key] for key in ('dictionaries','global_phonemes','merged_phoneme_groups')}}
    gate = {'schema_version':3,'passed':False,'real_model_inference':False,
            'stages':{s:{'executed':False} for s in STAGES},'source_files':{},'model_files':{}}
    try:
        first = auto_label_dataset(dataset, options, output, stage='pretrain')
        gate.update(first)
        atomic_json(gate_path.replace('.json', '_first_run.json'), first)
        if not first['passed']:
            raise RuntimeError('真实链路失败，查看rejections/errors与worker.log')
        with Path(first['csv_path']).open('r',encoding='utf-8',newline='') as f:
            csv_rows = list(csv.DictReader(f))
        jsonl_rows = [json.loads(line) for line in Path(first['jsonl_path']).read_text(encoding='utf-8').splitlines()]
        if len(csv_rows) != 1 or len(jsonl_rows) != 1:
            raise AssertionError('bounded原句必须产生恰好一个接受行')
        # 用真实公开CSV解析器读回，检查内容索引改名没有破坏原歌曲/身份。
        from preprocessing.adapters import iter_dataset
        adapted = list(iter_dataset(first['prepared_dataset']))
        if len(adapted) != 1 or adapted[0]['group'] != expected_group:
            raise AssertionError('真实CSV回读歌曲分组或行数不一致')
        for name, expected in first['output_files'].items():
            if sha256_file(name) != expected:
                raise AssertionError('实际输出SHA不匹配')
        second = auto_label_dataset(dataset, options, output, stage='pretrain')
        resume_ok = second['passed'] and all(s['reused_items'] > 0 and not s['executed_this_run'] for s in second['stages'].values())
        if not resume_ok or first['output_files'] != second['output_files']:
            raise AssertionError('实际SHA断点复用失败')
        gate['resume_verification'] = {'passed':True,'stages':second['stages'],'output_sha_unchanged':True}
        gate['actual_outputs'] = {'csv_path':first['csv_path'],'jsonl_path':first['jsonl_path'],
            'csv_rows':len(csv_rows),'jsonl_rows':len(jsonl_rows),'accepted_audio':[r['audio'] for r in jsonl_rows]}
        gate['csv_adapter_readback'] = {'passed':True,'rows':len(adapted),'group':adapted[0]['group']}
        gate['public_import_gate'] = 'test.test_v3_auto_label.TestPublicImportIsolation'
        gate['asr_text'] = jsonl_rows[0]['text']
        gate['measurement_scope'] = 'one_original_' + language + '_recording_real_qwen_tifa_game_not_quality_benchmark'
        gate['fixture'] = original
        fixture = verify_original_fixtures()
        input_sha256_after = sha256_file(original['copied_audio'])
        if input_sha256_after != input_sha256_before:
            raise AssertionError('真实自动标注门禁期间密封输入副本发生变化')
        gate['actual_inputs'] = [{'audio': original['copied_audio'],
            'sha256_before': input_sha256_before, 'sha256_after': input_sha256_after}]
        gate['input_copies_unchanged'] = True
        gate['passed'] = True
    except Exception as exc:
        gate['passed'] = False
        gate['gate_failure'] = {'type':type(exc).__name__,'reason':str(exc)}
    # frozen 只验收测试副本，不把外部正式数据目录宣称为未变。
    gate.update(fixture_mode=fixture['fixture_mode'], input_scope='immutable_test_copies',
        scope=fixture['scope'], origin_sha256=fixture['origin_sha256'],
        external_source_updates=fixture['external_source_updates'])
    gate.setdefault('source_files', {}).update({
        name: sha256_file(name) for name in (
            'test/test_v3_auto_label.py', 'test/test_v3_original_fixture.py')})
    atomic_json(gate_path, gate)
    print(json.dumps({k:gate.get(k) for k in ('passed','schema_version','real_model_inference','accepted_count','rejected_count','asr_text','stages','gate_failure')},ensure_ascii=False))
    return 0 if gate['passed'] else 1


if __name__ == '__main__':
    if '--real' in sys.argv or '--real-ja' in sys.argv:
        raise SystemExit(run_real_gate('ja' if '--real-ja' in sys.argv else 'zh'))
    unittest.main()
