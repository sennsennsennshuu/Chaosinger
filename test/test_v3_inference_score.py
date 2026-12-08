"""完整schema3乐谱、词典、元音拍点、延音与物理状态编辑单元测试。"""
from __future__ import annotations
from copy import deepcopy
import json
from pathlib import Path
import shutil
import unittest
from uuid import uuid4
import numpy as np
import torch

from basics.config import Config
from basics.contract import decode_state,STATE_INDEX
from deployment.contracts import relative_path
from inference.native_score import load_score,plan_score,read_dictionary,validate_score


class Durations:
    def predict_durations(self,tokens,*arguments,speaker_strength=None):
        return torch.ones_like(tokens,dtype=torch.float32)


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.root=Path('artifacts')/('test_v3_inference_score_'+uuid4().hex)
        self.root.mkdir(parents=True)
        self.config=Config()
        self.tables=({'<pad>':0,'SP':1,'zh:b':2,'zh:a':3,'zh:n':4,'AP':5},{'s':0},{'zh':0})

    def tearDown(self):
        shutil.rmtree(self.root)

    def plan(self,score):
        return plan_score(score,Durations(),self.config,*self.tables)

    def score(self,notes,**fields):
        return {'schema_version':3,'speaker':'s','language':'zh','notes':notes,**fields}

    def test_vowel_on_beat_consonants_use_previous_rest(self):
        score=self.score([{'midi':None,'duration':.2},{'midi':60,'duration':.4,
            'phonemes':['b','a'],'consonant_lead':.05}])
        plan=self.plan(score)
        times=np.arange(plan.metadata['frames'])*512/44100
        vowel=plan.batch['mel2ph'][0].numpy()==3
        consonant=plan.batch['mel2ph'][0].numpy()==2
        self.assertGreater(consonant.sum(),0)
        self.assertTrue((times[consonant]<.2).all())
        self.assertGreaterEqual(times[vowel].min(),.2)
        self.assertEqual(plan.metadata['vowel_beats_seconds'],[.2])
        self.assertEqual(plan.metadata['pre_roll_seconds'],0.)
        self.assertTrue(plan.batch['note_rest'][0,torch.from_numpy(consonant)].all())

    def test_first_consonant_records_auto_preroll_and_tie_keeps_phonemes(self):
        plan=self.plan(self.score([{'midi':60,'duration':.3,'phonemes':['b','a']},
                                   {'midi':64,'duration':.4,'tie':True}]))
        self.assertEqual(plan.batch['tokens'].shape,(1,2))
        self.assertAlmostEqual(plan.metadata['pre_roll_seconds'],.15)
        self.assertEqual(plan.samples,round(.85*44100))
        self.assertTrue((plan.batch['note_midi']==64).any())
        self.assertEqual(plan.metadata['phonemes'],['b','a'])

    def test_dictionary_lyric_import_uses_real_vocabulary(self):
        path=self.root/'dictionary.txt'
        path.write_text('# UTF-8词典\nba\tb a\n',encoding='utf-8')
        self.assertEqual(read_dictionary(path.as_posix()),{'ba':['b','a']})
        plan=self.plan(self.score([{'midi':60,'duration':.2,'lyric':'ba'}],dictionary=path.as_posix()))
        self.assertEqual(plan.metadata['phonemes'],['b','a'])
        with self.assertRaises(ValueError):
            self.plan(self.score([{'midi':60,'duration':.2,'lyric':'unknown'}],dictionary=path.as_posix()))

    def test_explicit_durations_keep_nucleus_on_beat(self):
        plan=self.plan(self.score([{'midi':60,'duration':.4,'phonemes':['b','a'],
            'phone_durations':[.05,.4]}]))
        self.assertAlmostEqual(plan.metadata['pre_roll_seconds'],.05)
        self.assertEqual(plan.samples,round(.45*44100))
        with self.assertRaises(ValueError):
            self.plan(self.score([{'midi':60,'duration':.4,'phonemes':['b','a'],
                'phone_durations':[.05,.35]}]))

    def test_physical_edits_use_shared_encoding_and_preserve_zero_mask(self):
        plan=self.plan(self.score([{'midi':60,'duration':.2,'phonemes':['a']}],
            state={'dyn_log_rms':-3.,'jaw_lip_aperture':.4,'voiced':1.}))
        values=decode_state(plan.overrides['state'])
        torch.testing.assert_close(values['dyn_log_rms'],torch.full_like(values['dyn_log_rms'],-3.))
        torch.testing.assert_close(values['jaw_lip_aperture'],torch.full_like(values['jaw_lip_aperture'],.4))
        self.assertTrue((plan.overrides['state_mask'][...,STATE_INDEX['voiced']]==1).all())
        self.assertTrue((plan.overrides['state_mask'][...,STATE_INDEX['egg_contact_quotient']]==0).all())

    def test_old_schema_unlabelled_axes_and_invalid_probabilities_rejected(self):
        base=self.score([{'midi':60,'duration':.2,'phonemes':['a']}])
        for version in (2,True,None):
            with self.assertRaises(ValueError):
                validate_score({**base,'schema_version':version})
        for state in ({'registration':1.},{'breathiness':.5},{'onset_balanced':1.},
                      {'dyn_log_rms':float('nan')},{'f0':220.}):
            with self.subTest(state=state),self.assertRaises(ValueError):
                self.plan({**base,'state':state})
        self.plan({**base,'state':{'onset_balanced':.5,'onset_breathy':.2,'onset_glottal':.3}})

    def test_no_absolute_outputs_or_outside_artifacts(self):
        for path in ('test/out.wav','../v2/out.wav','H:/Chaosinger/v3/artifacts/out.wav'):
            with self.subTest(path=path),self.assertRaises(ValueError):
                relative_path(path,output=True)

    def test_json_duplicate_fields_rejected(self):
        path=self.root/'duplicate.json'
        path.write_text('{"schema_version":3,"schema_version":2}',encoding='utf-8')
        with self.assertRaises(ValueError):
            load_score(path.as_posix())

    def test_committed_example_matches_public_v3_score_contract(self):
        score=load_score('samples/example_score.json')
        vocabulary={'<pad>':0,'SP':1,'zh:b':2,'zh:a':3,'zh:ai':4,'AP':5}
        plan=plan_score(score,Durations(),self.config,vocabulary,{'opencpop':0},{'zh':0})
        self.assertEqual(plan.samples,84672)
        self.assertTrue(plan.metadata['vowel_anchor'])
        self.assertEqual(plan.metadata['pre_roll_seconds'],0.)
        self.assertEqual(plan.metadata['phonemes'],['SP','b','a','ai','SP'])

    def test_preroll_cannot_bypass_phrase_length_limit(self):
        with self.assertRaisesRegex(ValueError,'pre_roll'):
            self.plan(self.score([{'midi':60,'duration':.2,'phonemes':['a']}],pre_roll=1000.))


if __name__=='__main__':
    unittest.main()
