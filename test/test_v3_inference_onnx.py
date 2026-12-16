"""小结构完整乐谱→三图→PCM24端到端回归；不使用随机结构声称音质验收。"""
from __future__ import annotations
import json
from pathlib import Path
import shutil
import unittest
from uuid import uuid4
import numpy as np
import torch

from deployment.onnx import export_model
from deployment.speakers import validate_deployment_tables
from inference.native_score import plan_score
from inference.split_onnx import SplitOnnxSinger
from modules.neural.split import VarianceSinger,AcousticSinger
from modules.neural.acoustic_waveform import FrozenVocoder
from test.test_v3_onnx_export import fixture_config


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(123)
        cls.root=Path('artifacts')/('test_v3_inference_'+uuid4().hex)
        cls.root.mkdir(parents=True)
        cls.tables={'vocabulary':{'<pad>':0,'SP':1,'zh:b':2,'zh:a':3,'AP':4,'BREATH':5,'ja:a':3,'en:aa':3,'nan:a':3},
                    'speakers':{'s':0},'languages':{'zh':0,'ja':1,'en':2,'nan':3}}
        cls.tables=validate_deployment_tables({**cls.tables,'global_phonemes':['AP','SP','BREATH']})
        variance=VarianceSinger(fixture_config('variance'),6,1,4).eval()
        acoustic=AcousticSinger(fixture_config('acoustic'),6,1,4).eval()
        export_model(variance,(cls.root/'variance').as_posix(),unit_fixture=True,**cls.tables)
        export_model(acoustic,(cls.root/'acoustic').as_posix(),unit_fixture=True,**cls.tables)
        vocoder=FrozenVocoder(Path(acoustic.config.vocoder_checkpoint)).eval()
        cls.native_modules = variance, acoustic, vocoder
        export_model(acoustic,(cls.root/'vocoder').as_posix(),task='vocoder',
                     vocoder=vocoder,unit_fixture=True,**cls.tables)
        cls.paths=[(cls.root/name).as_posix() for name in ('variance','acoustic','vocoder')]
        cls.score={'schema_version':3,'speaker':'s','language':'zh',
            'notes':[{'midi':60,'duration':.08,'phonemes':['b','a'],'consonant_lead':.02}],
            'state':{'voiced':1.,'dyn_log_rms':-4.}}

    @classmethod
    def tearDownClass(cls):
        del cls.native_modules
        shutil.rmtree(cls.root)

    def test_random_fixture_not_accepted_as_trained_bank(self):
        with self.assertRaises(ValueError):
            SplitOnnxSinger(*self.paths)

    def test_explicit_preroll_precedes_the_first_consonant_in_ort(self):
        # 0.06 秒中有 0.04 秒真实 SP，不能让 ONNX 编码器把静音排在元音后。
        score = {**self.score, 'pre_roll': .06}
        with SplitOnnxSinger(*self.paths, allow_untrained_fixture=True) as singer:
            audio, report, state = singer.synthesize(score, seed=7)
        self.assertEqual(report['phonemes'], ['SP', 'b', 'a'])
        self.assertEqual(report['vowel_beats_seconds'], [.06])
        self.assertEqual(audio.shape, (round(.14 * 44100),))
        self.assertTrue(np.isfinite(audio).all())
        self.assertTrue(np.isfinite(state['condition_state']).all())

    def test_complete_score_reproducible_audio_and_actual_state(self):
        with SplitOnnxSinger(*self.paths,allow_untrained_fixture=True) as singer:
            first,report,state=singer.synthesize(self.score,seed=7)
            again,_,_=singer.synthesize(self.score,seed=7)
            other,_,_=singer.synthesize(self.score,seed=8)
        self.assertEqual(first.shape,(4410,))
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_array_equal(first,again)
        self.assertFalse(np.array_equal(first,other))
        self.assertEqual(report['flow_steps'],8)
        self.assertTrue(report['vowel_anchor'])
        self.assertEqual(state['condition_state'].shape[-1],32)
        self.assertEqual(state['source_filter'].shape[-1],12)
        self.assertEqual(state['macro_pos_env'].shape[-1],4)

    def test_detail_preserves_vibrato_in_native_synthesis(self):
        # 与导出使用完全相同的真实前向模块，在两个乐谱时值上逐帧核对颤音。
        from inference.native import Singer
        singer = object.__new__(Singer)
        singer.variance, singer.acoustic, singer.vocoder = self.native_modules
        singer.config, singer.device = singer.acoustic.config, torch.device('cpu')
        singer.v_payload = {**self.tables, 'step': 1}
        singer.a_payload = {'step': 1}
        score = {**self.score, 'notes': self.score['notes'] +
                 [{'midi': 62, 'duration': .42, 'phonemes': ['a']}]}
        _, _, original = singer.synthesize(score, seed=7)
        audio, report, enhanced = singer.synthesize(score, seed=7, detail=True)
        self.assertTrue(report['aco_detail'] and np.isfinite(audio).all())
        for key in ('vibrato_rate_hz', 'vibrato_extent_cents', 'vibrato_phase', 'vibrato_cents'):
            np.testing.assert_array_equal(original[key], enhanced[key])

    def test_detail_uses_corrected_pitch_in_ort(self):
        # 实际完成三图推理，检查导出的音高状态与送给后两图的载波一致。
        from basics.contract import decode_state
        with SplitOnnxSinger(*self.paths,allow_untrained_fixture=True) as singer:
            audio, report, state = singer.synthesize(self.score, seed=7, detail=True)
        self.assertTrue(report['aco_detail'])
        self.assertTrue(np.isfinite(audio).all())
        decoded = decode_state(torch.from_numpy(state['condition_state'])[None])
        np.testing.assert_allclose(decoded['f0'][0].numpy(), state['f0'], atol=.0004)

    def test_four_languages_share_global_and_merged_tokens_in_full_ort_synthesis(self):
        """实际ORT时长/VAR/ACO/声码器全执行，检查全局/共享键和语言ID同时保留。"""
        vocabulary = self.tables['vocabulary']
        with SplitOnnxSinger(*self.paths,allow_untrained_fixture=True) as singer:
            for language,row in self.tables['languages'].items():
                phone = 'aa' if language=='en' else 'a'
                score = {'schema_version':3,'speaker':'s','language':language,
                    'notes':[{'midi':None,'duration':.02},
                             {'midi':60,'duration':.04,'phonemes':[phone]},
                             {'midi':60,'duration':.02,'phonemes':['AP'],'vowel_index':0}]}
                plan = plan_score(score,singer,singer.config,vocabulary,self.tables['speakers'],
                    self.tables['languages'],global_phonemes=self.tables['global_phonemes'])
                self.assertEqual(plan.batch['tokens'][0].tolist(),[vocabulary['SP'],vocabulary['zh:a'],vocabulary['AP']])
                self.assertEqual(plan.batch['language_id'].item(),row)
                audio,report,state = singer.synthesize(score,seed=11)
                self.assertEqual(audio.shape,(3528,))
                self.assertTrue(np.isfinite(audio).all())
                self.assertEqual(report['phonemes'],['SP',phone,'AP'])
                self.assertEqual(state['condition_state'].shape[-1],32)

    def test_explicit_custom_global_crosses_manifest_to_actual_ort_score(self):
        score = {'schema_version':3,'speaker':'s','language':'ja',
            'notes':[{'midi':60,'duration':.05,'phonemes':['BREATH'],'vowel_index':0}]}
        with SplitOnnxSinger(*self.paths,allow_untrained_fixture=True) as singer:
            self.assertEqual(singer.variance.metadata['global_phonemes'],['AP','BREATH','SP'])
            plan = plan_score(score,singer,singer.config,self.tables['vocabulary'],self.tables['speakers'],
                self.tables['languages'],global_phonemes=singer.variance.metadata['global_phonemes'])
            self.assertEqual(plan.batch['tokens'].item(),self.tables['vocabulary']['BREATH'])
            audio,report,_ = singer.synthesize(score,seed=12)
        self.assertEqual(audio.shape,(2205,))
        self.assertEqual(report['phonemes'],['BREATH'])
        self.assertTrue(np.isfinite(audio).all())

    def test_file_entry_writes_pcm24_report_and_32_state(self):
        import soundfile as sf
        score=self.root/'score.json'
        score.write_text(json.dumps(self.score,ensure_ascii=False),encoding='utf-8')
        output=self.root/'synthesis.wav'
        with SplitOnnxSinger(*self.paths,allow_untrained_fixture=True) as singer:
            report=singer.synthesize_file(score.as_posix(),output.as_posix(),seed=5)
            with self.assertRaises(FileExistsError):
                singer.synthesize_file(score.as_posix(),output.as_posix(),seed=5)
        info=sf.info(output)
        self.assertEqual((info.frames,info.samplerate,info.subtype),(4410,44100,'PCM_24'))
        self.assertEqual(report['schema_version'],3)
        self.assertTrue(output.with_suffix('.report.json').is_file())
        with np.load(output.with_suffix('.state.npz'),allow_pickle=False) as arrays:
            self.assertEqual(arrays['condition_state'].shape[-1],32)

    def test_v2_layout_frozen_voicebank_auto_discovery_and_synthesis(self):
        """验证 v2 风格声库目录（var/、aco/、vocoder/，冻结单声线）可直接推理。"""
        vb_root = self.root / 'v2_style_vb'
        variance = VarianceSinger(fixture_config('variance'), 6, 1, 4).eval()
        acoustic = AcousticSinger(fixture_config('acoustic'), 6, 1, 4).eval()
        vocoder = FrozenVocoder(Path(acoustic.config.vocoder_checkpoint)).eval()
        export_model(vocoder_model := acoustic, (vb_root / 'vocoder').as_posix(),
                     task='vocoder', vocoder=vocoder, unit_fixture=True, **self.tables)
        export_model(variance, (vb_root / 'var').as_posix(), unit_fixture=True,
                     freeze_spk='s', emb_names=['opencpop'], **self.tables)
        export_model(acoustic, (vb_root / 'aco').as_posix(), unit_fixture=True,
                     freeze_spk='s', emb_names=['opencpop'], **self.tables)
        self.assertTrue((vb_root / 'var' / 'config.yaml').is_file())
        self.assertTrue((vb_root / 'var' / 'opencpop.emb').is_file())
        self.assertTrue((vb_root / 'var' / 'base.emb').is_file())
        self.assertTrue((vb_root / 'aco' / 'config.yaml').is_file())
        self.assertTrue((vb_root / 'vocoder' / 'config.yaml').is_file())
        frozen_score = {**self.score, 'speaker': 'voice_0000'}
        with SplitOnnxSinger(voicebank=vb_root.as_posix(), allow_untrained_fixture=True) as singer:
            audio, report, _ = singer.synthesize(frozen_score, seed=7)
        self.assertEqual(audio.shape, (4410,))
        self.assertTrue(np.isfinite(audio).all())
        self.assertEqual(report['flow_steps'], 8)


if __name__=='__main__':
    unittest.main()
