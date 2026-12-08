"""真实RMVPE PT/候选ONNX/原录音门禁；无训练、无其他F0模型、原模型只读。

默认CPU复用已有91.996M RMVPE。门禁仅说明指定权重、前端、阈值及测试输入的
工程一致性，不将这些原录音当作独立生理F0真值或声学质量评分。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from basics.config import PROJECT_ROOT
from modules.pe.rmvpe.inference import prepare_rmvpe_mel
from modules.pe.rmvpe.utils import align_f0_to_frames
from preprocessing.rmvpe import (ALIGNMENT,DEFAULT_PT,DEFAULT_ONNX,RMVPEExtractor,
                                 extract_rmvpe,source_files,_cached)
from utils.audio import resample_audio
from test.test_v3_runtime import ort_interpreter
from test.test_v3_original_fixture import prepare_original_fixtures, verify_original_fixtures

GATE_ROOT=Path('artifacts/v3_gates/rmvpe_cases')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


class RMVPETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 原音只来自统一密封副本；默认 strict，显式 frozen 才容许外部源更新。
        cls._fixture = prepare_original_fixtures()
        cls.addClassCleanup(verify_original_fixtures)
        cls._failed=False
        cls._pt_results=[]
        cls._comparisons=[]
        cls._old_threads=torch.get_num_threads()
        torch.set_num_threads(2)
        GATE_ROOT.mkdir(parents=True,exist_ok=True)
        cls._before={name:(sha(name),Path(name).stat().st_size,Path(name).stat().st_mtime_ns)
                     for name in (DEFAULT_PT,DEFAULT_ONNX)}
        initial_rng=torch.get_rng_state().clone()
        started=time.monotonic()
        cls.pt=RMVPEExtractor(device='cpu',threshold=.03)
        cls.load_seconds=time.monotonic()-started
        torch.testing.assert_close(initial_rng,torch.get_rng_state(),rtol=0,atol=0)
        # 全套门禁共用中/日两个单声道副本；不再借助 v2 索引定位原录音。
        receipt = cls._fixture
        cls.recordings = []
        for role, seconds in (('asr_ja', 1.6), ('asr_zh', 1.9)):
            original = next(item for item in receipt['items'] if item['role'] == role)
            path = Path(original['copied_audio'])
            info = sf.info(path)
            if info.channels != 1:
                raise AssertionError('RMVPE 中/日原音必须为单声道，不能静默混音')
            wave, rate = sf.read(path, frames=min(info.frames, round(info.samplerate * seconds)), dtype='float32')
            cls.recordings.append({'name': 'real_' + role, 'path': path.as_posix(), 'wave': wave, 'rate': rate,
                'source_sha256': original['audio_sha256'], 'source_size': path.stat().st_size,
                'source_mtime_ns': path.stat().st_mtime_ns, 'original_fixture': original})

    def tearDown(self):
        result=self._outcome.result
        prefix=type(self).__module__+'.'+type(self).__qualname__+'.'
        if any(test.id().startswith(prefix) for test,_ in result.failures+result.errors):
            type(self)._failed=True

    @classmethod
    def tearDownClass(cls):
        try:
            fixture = verify_original_fixtures()
            # 回执明确区分实际只读测试副本与正在由其它会话更新的外部源。
            fixture_binding = {
                'fixture_mode': fixture['fixture_mode'], 'input_scope': 'immutable_test_copies',
                'scope': fixture['scope'], 'origin_sha256': fixture['origin_sha256'],
                'external_source_updates': fixture['external_source_updates'],
                'input_copies_unchanged': True,
            }
            if cls._failed or not cls._pt_results or not cls._comparisons:
                return
            for path,(digest,size,mtime) in cls._before.items():
                if (sha(path),Path(path).stat().st_size,Path(path).stat().st_mtime_ns)!=(digest,size,mtime):
                    raise AssertionError('RMVPE原模型被修改')
            equal=all(value['passed'] for value in cls._comparisons)
            binding=cls.pt.binding
            equivalent={'schema_version':3,'passed':equal,**fixture_binding,
                'pt_sha256':cls._before[DEFAULT_PT][0],'onnx_sha256':cls._before[DEFAULT_ONNX][0],
                'threshold':cls.pt.threshold,'source_files':binding['source_files'],
                'frame_alignment':ALIGNMENT,'same_resample_mel_padding':True,
                'real_recording_cases':[value['name'] for value in cls._comparisons if value.get('original_recording')],
                'provider':'CPUExecutionProvider','cases':cls._comparisons}
            gate_path=Path('artifacts/v3_gates/rmvpe_onnx_equivalence.json')
            gate_path.write_text(json.dumps(equivalent,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
            # 等价通过后还要真正用生产ONNX绑定执行，不能只凭一份报告开放后端。
            onnx_result=None
            if equal:
                onnx=RMVPEExtractor(backend='onnx',device='cpu',threshold=.03)
                recording=cls.recordings[0]
                count=len(recording['wave'])*44100//(recording['rate']*512)
                pt_f0,pt_voiced=cls.pt.extract(recording['wave'],recording['rate'],count)
                onnx_f0,onnx_voiced=onnx.extract(recording['wave'],recording['rate'],count)
                np.testing.assert_array_equal(pt_voiced,onnx_voiced)
                voiced=pt_voiced&onnx_voiced
                error=float(np.max(np.abs(1200*np.log2(pt_f0[voiced].astype(np.float64)/onnx_f0[voiced])),initial=0.))
                if error>.1:
                    raise AssertionError('生产ONNX绑定与真实PT目标帧差异超过门禁')
                onnx_result={'real_model_inference':True,'backend':'onnx','frames':count,
                             'voiced_equal':True,'f0_max_cents':error,'binding':onnx.binding}
            implementation=source_files()
            implementation['test/test_v3_rmvpe.py']=sha('test/test_v3_rmvpe.py')
            implementation['test/test_v3_original_fixture.py']=sha('test/test_v3_original_fixture.py')
            receipt={'schema_version':3,'passed':True,'real_model_inference':True,**fixture_binding,
                'source_files':implementation,'model_files':{name:value[0] for name,value in cls._before.items()},
                'allowed_production_backends':['pt','onnx'] if equal else ['pt'],
                'default_production_backend':'pt','pt':{'passed':True,'device':'cpu',
                    'load_seconds':cls.load_seconds,'parameter_count':sum(p.numel() for p in cls.pt._engine.model.parameters()),
                    'binding':binding,'original_recording_results':cls._pt_results},
                'onnx':{'equivalent':equal,'production_allowed':equal,
                    'equivalence_receipt':gate_path.as_posix(),'equivalence_receipt_sha256':sha(gate_path),
                    'cases':cls._comparisons,'production_binding_execution':onnx_result},
                'source_audio_files':{value['path']:value['source_sha256'] for value in cls.recordings},
                'original_models_unchanged':True,'measurement_scope':'RMVPE训练F0/voiced；pitch.onnx仅可作独立periodicity/oral gating'}
            Path('artifacts/v3_gates/rmvpe.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        finally:
            torch.set_num_threads(cls._old_threads)
            _cached.cache_clear()

    def test_binding_frozen_model_identity_and_no_rng_side_effect(self):
        self.assertEqual(self.pt.binding['model'],DEFAULT_PT)
        self.assertEqual(self.pt.binding['model_sha256'],self._before[DEFAULT_PT][0])
        self.assertEqual(self.pt.binding['threshold'],.03)
        self.assertFalse(self.pt._engine.model.training)
        self.assertFalse(any(p.requires_grad for p in self.pt._engine.model.parameters()))
        copied=self.pt.binding
        copied['source_files'].clear()
        self.assertTrue(self.pt.binding['source_files'])
        self.assertEqual(self.pt.binding_for()['target_grid'],{'sample_rate':44100,'hop_size':512,'frame_origin':'sample_0'})

    def test_centered_padding_boundary_and_very_short_audio(self):
        for samples in (1,159,160,4959,4960,4961,5119,5120):
            with self.subTest(samples=samples):
                mel,count=prepare_rmvpe_mel(np.zeros(samples,np.float32),16000,self.pt._mel)
                self.assertEqual(count,samples//160+1)
                self.assertEqual(mel.shape[-1]%32,0)
                self.assertGreaterEqual(mel.shape[-1],count)
                if samples==4960:
                    self.assertEqual(mel.shape[-1],32)
                if samples==4961:
                    self.assertEqual(mel.shape[-1],64)
        f0,voiced=self.pt.extract(np.zeros(1,np.float32),16000,1)
        self.assertEqual((f0.dtype,voiced.dtype),(np.dtype('float32'),np.dtype('bool')))
        self.assertEqual(f0.shape,(1,))

    def test_empty_and_invalid_audio_do_not_load_or_switch_model(self):
        f0,voiced=extract_rmvpe(np.empty(0,np.float32),44100,0)
        self.assertEqual((f0.shape,voiced.shape),((0,),(0,)))
        for wave,rate,count,hop,target in ((np.ones(32,np.int16),44100,1,512,44100),
                (np.ones((2,32),np.float32),44100,1,512,44100),
                (np.array([np.nan],np.float32),44100,1,512,44100),
                (np.zeros(16,np.float32),True,1,512,44100),
                (np.zeros(16,np.float32),44100,-1,512,44100),
                (np.zeros(16,np.float32),44100,1000,512,44100),
                (np.zeros(16,np.float32),44100,1,0,44100)):
            with self.subTest(rate=rate,count=count,hop=hop),self.assertRaises(ValueError):
                extract_rmvpe(wave,rate,count,hop,target,extractor=self.pt)
        with self.assertRaises(ValueError):
            RMVPEExtractor(model_path=DEFAULT_ONNX,backend='pt')

    def test_exact_shared_decoder_and_native_time_alignment(self):
        recording=self.recordings[0]
        native=self.pt._engine.infer_from_audio(recording['wave'],sample_rate=recording['rate'],thred=.03)
        count=len(recording['wave'])*44100//(recording['rate']*512)
        expected=align_f0_to_frames(native,.01,512/44100,count)
        actual,voiced=extract_rmvpe(recording['wave'],recording['rate'],count,extractor=self.pt)
        np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal(voiced,expected>0)

    def test_target_clock_uses_target_rate_and_does_not_bridge_unvoiced(self):
        native=np.array([100.,200.,0.,400.,500.],np.float32)
        with patch.object(self.pt,'_native',return_value=native):
            f0,voiced=self.pt.extract(np.zeros(48000,np.float32),48000,9,hop_size=1,target_sample_rate=200)
        np.testing.assert_allclose(f0,[100,150,200,0,0,400,400,450,500],rtol=0,atol=1e-4)
        np.testing.assert_array_equal(voiced,f0>0)
        # 相同源音频可选不同目标网格，绝不能把source_rate=48000代入目标hop时钟。
        ramp=np.arange(101,dtype=np.float32)+100
        with patch.object(self.pt,'_native',return_value=ramp):
            f0,_=self.pt.extract(np.zeros(48000,np.float32),48000,40,hop_size=512,target_sample_rate=44100)
        np.testing.assert_allclose(f0,100+np.arange(40)*512/44100/.01,atol=2e-5,rtol=0)

    def test_missing_or_invalid_onnx_equivalence_forces_pt_only(self):
        path=GATE_ROOT/'rejected_equivalence.json'
        path.write_text(json.dumps({'schema_version':3,'passed':False}),encoding='utf-8')
        try:
            with self.assertRaisesRegex(ValueError,'PT'):
                RMVPEExtractor(backend='onnx',equivalence_path=path.as_posix())
        finally:
            path.unlink(missing_ok=True)
        with self.assertRaises(ValueError):
            extract_rmvpe(np.zeros(44100,np.float32),44100,10,extractor=self.pt,threshold=.05)

    def test_real_pt_original_audio_and_readonly_model_assets(self):
        results=[]
        for recording in self.recordings:
            count=len(recording['wave'])*44100//(recording['rate']*512)
            started=time.monotonic()
            f0,voiced=extract_rmvpe(recording['wave'],recording['rate'],count,extractor=self.pt)
            self.assertEqual(f0.shape,(count,))
            self.assertEqual(f0.dtype,np.float32)
            self.assertEqual(voiced.dtype,np.bool_)
            self.assertTrue(voiced.any())
            self.assertTrue(np.isfinite(f0).all())
            self.assertTrue((f0[~voiced]==0).all())
            self.assertEqual(sha(recording['path']),recording['source_sha256'])
            results.append({'name':recording['name'],'original_recording':recording['path'],
                'source_sha256':recording['source_sha256'],'input_sample_rate':recording['rate'],
                'input_samples':len(recording['wave']),'target_sample_rate':44100,'hop_size':512,
                'frames':count,'voiced_frames':int(voiced.sum()),'f0_min_voiced':float(f0[voiced].min()),
                'f0_max_voiced':float(f0[voiced].max()),'seconds':time.monotonic()-started})
        type(self)._pt_results=results

    def test_same_threshold_frontend_onnx_native_and_target_parity(self):
        cases=[]
        for recording in self.recordings:
            cases.append((recording['name'],recording['wave'],recording['rate'],True))
        recording=self.recordings[0]
        for rate in (44100,16000):
            cases.append((f'real_train_resampled_{rate}',resample_audio(recording['wave'],recording['rate'],rate),rate,True))
        native=resample_audio(recording['wave'],recording['rate'],16000)
        cases.extend([('silence_16000',np.zeros(6560,np.float32),16000,False),
                      ('short_159',native[:159],16000,False),
                      ('padding_4960',native[:4960],16000,False),
                      ('padding_4961',native[:4961],16000,False)])
        reports=[]
        for name,wave,rate,real in cases:
            count=max(1,len(wave)*44100//(rate*512))
            report=self.pt.compare_onnx(wave,rate,count,artifact_prefix=(GATE_ROOT/name).as_posix())
            reports.append({'name':name,'original_recording':real,**report})
        # 候选图若不等价仍是合格的“PT-only”结果；不会伪造成功或自动替换生产F0。
        self.assertTrue(all(value['same_resample_mel_padding'] for value in reports))
        self.assertGreaterEqual(sum(value['original_recording'] for value in reports),2)
        type(self)._comparisons=reports

    def test_cross_interpreter_onnx_cpu_same_mel(self):
        recording=self.recordings[0]
        count=len(recording['wave'])*44100//(recording['rate']*512)
        report=self.pt.compare_onnx(recording['wave'],recording['rate'],count,
                                  artifact_prefix=(GATE_ROOT/'cross_reference').as_posix())
        path=GATE_ROOT/'cross_reference.npz'
        output=GATE_ROOT/'cross_ort312.json'
        code="""import json,numpy as np,onnxruntime as ort
from pathlib import Path
s=ort.SessionOptions();s.intra_op_num_threads=2;s.inter_op_num_threads=1
session=ort.InferenceSession('checkpoints/vocal2midi2/RMVPE/rmvpe.onnx',sess_options=s,providers=['CPUExecutionProvider']);session.disable_fallback()
with np.load('artifacts/v3_gates/rmvpe_cases/cross_reference.npz',allow_pickle=False) as arrays:
 actual=session.run(['output'],{'input':arrays['mel']})[0]
 expected=arrays['pt_hidden']
 passed=bool(np.allclose(actual,expected,atol=2e-5,rtol=2e-4))
 report={'passed':passed,'provider':session.get_providers(),'max_abs':float(np.max(np.abs(actual-expected))),'same_serialized_mel':True}
 Path('artifacts/v3_gates/rmvpe_cases/cross_ort312.json').write_text(json.dumps(report)+'\\n',encoding='utf-8')
"""
        result=subprocess.run([ort_interpreter(),'-B','-c',code],capture_output=True,
            env={**os.environ,'PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1'},timeout=60)
        self.assertEqual(result.returncode,0,result.stderr.replace(b'\x00',b'').decode('utf-8',errors='replace'))
        evidence=json.loads(output.read_text(encoding='utf-8'))
        self.assertTrue(evidence['same_serialized_mel'])
        self.assertEqual(evidence['passed'],report['hidden_allclose'])


if __name__=='__main__':
    unittest.main()
