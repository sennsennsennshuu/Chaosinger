"""新正式独立声区的CPU真实导出/ORT检查；随机小模型仅验证工程，不验收音质。"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
import torch

from basics.config import project_path,load_config,config_from_dict
from basics.controls import registration_control,registry_hash
from basics.vocal_outputs import VARIANCE_OUTPUT_NAMES,vocal_output_contract
from deployment.onnx import export_onnx,_example
from deployment.split_onnx import VarianceGraph,AcousticGraph,prepare_examples
from deployment.voicebank_config import write_voicebank_config
from inference.native import read_inference_checkpoint
from inference.split_onnx import _Voicebank
from modules.neural.split import VarianceSinger,AcousticSinger
from modules.neural.model import NeuralSinger
from test.test_registration_independent_v2 import config_v2
from test.test_registration_v2_fixtures import write_checkpoint


class NewOnlyExportChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(241204)
        cls.temp=tempfile.TemporaryDirectory(dir='test',prefix='test_registration_v2_export_')
        cls.root=Path(cls.temp.name).resolve().relative_to(project_path('.'))
        cls.models={};cls.manifests={};cls.directories={}
        for task,kind in (('variance',VarianceSinger),('acoustic',AcousticSinger),('unified',NeuralSinger)):
            directory=cls.root/task;directory.mkdir()
            config=config_v2(task)
            if task in ('variance','acoustic'):
                values=load_config(f'configs/{task}.yaml').to_dict()
                values['model'].update(hidden_size=32,num_heads=2,encoder_layers=1,state_layers=1,
                    phonator_layers=1,flow_layers=1,ffn_multiplier=2,kernel_size=3,dropout=0.,flow_steps=8 if task=='acoustic' else 2)
                values['training'].update(device='cpu',precision='fp32',validation_device='cpu')
                config=config_from_dict(values)
            model=kind(config,6,2,2).eval()
            checkpoint=write_checkpoint(directory.resolve(),model,step=9000)
            cls.models[task]=model
            cls.directories[task]=directory/'release'
            cls.manifests[task]=export_onnx(checkpoint,cls.directories[task].as_posix(),steps=None if task=='variance' else model.config.model.flow_steps)
        receipt={'scope':'CPU synthetic models only; no optimizer step; no production data/models',
                 'interfaces':{task:manifest['interface'] for task,manifest in cls.manifests.items()},
                 'registration_control':registration_control(),
                 'export_validation':{task:manifest['validation'] for task,manifest in cls.manifests.items()}}
        Path('test/registration_v2_receipts/newonly_cpu_export.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_new_manifests_and_yaml_have_only_revision2(self):
        for task,manifest in self.manifests.items():
            self.assertEqual(manifest['controls']['registration_control'],registration_control())
            self.assertEqual(manifest['controls']['registry_hash'],registry_hash())
            self.assertEqual(manifest['controls']['categorical'],{'onset':('balanced','breathy','glottal')})
            graph=onnx.load(self.directories[task]/'model.onnx')
            self.assertEqual({entry.key:entry.value for entry in graph.metadata_props}['chaosinger.registration_control_revision'],'2')
        self.assertEqual(self.manifests['variance']['interface'],'chaosinger.v2.onnx.variance.v4')
        self.assertEqual(self.manifests['acoustic']['interface'],'chaosinger.v2.onnx.acoustic.v4')
        self.assertEqual(self.manifests['variance']['vocal_outputs'],vocal_output_contract())
        self.assertEqual(self.manifests['variance']['vocal_outputs']['parameters']['registration_chest']['encoding'],'independent_strengths_v1')
        self.assertNotIn('registration_weights',self.manifests['variance']['inputs'])
        import yaml
        config=yaml.safe_load((self.directories['variance']/'config.yaml').read_text(encoding='utf-8'))
        self.assertEqual(config['controls']['registration_control'],registration_control())

    def test_real_ort_dynamic_shapes_and_axis_overrides(self):
        bank=_Voicebank(self.directories['variance'].as_posix(),'variance')
        try:
            self.assertEqual(bank.outputs,VARIANCE_OUTPUT_NAMES)
            for batch,frames,tokens in ((1,1,1),(2,31,4),(1,73,5)):
                model=self.models['variance'];inputs=_example(model,batch,frames,tokens,24)
                prepare_examples(model,[inputs]);graph=VarianceGraph(model).eval()
                values={name:value.numpy() for name,value in inputs.items()}
                for target in (0.,1.):
                    values['registration_strengths']=np.full((batch,frames,4),target,np.float32)
                    values['registration_mask']=np.ones((batch,frames,4),np.float32)
                    actual=bank.evaluate(values)
                    np.testing.assert_array_equal(actual['condition_state'][...,12:16][values['frame_mask']],target)
                    np.testing.assert_array_equal(actual['condition_state'][~values['frame_mask']],0.)
                values['registration_mask'][...,1]=0.;values['registration_mask'][...,3]=0.
                values['registration_strengths'][...,0]=1.;values['registration_strengths'][...,2]=0.
                actual=bank.evaluate(values)
                tensors={name:torch.from_numpy(value) for name,value in values.items()}
                with torch.inference_mode():expected=graph(*(tensors[name] for name in graph.input_names))
                for name,reference in zip(graph.output_names,expected,strict=True):
                    np.testing.assert_allclose(actual[name],reference.numpy(),atol=3e-4,rtol=3e-4)
                auto={**values,'registration_mask':np.zeros((batch,frames,4),np.float32)}
                automatic=bank.evaluate(auto)
                np.testing.assert_array_equal(actual['condition_state'][...,13],automatic['condition_state'][...,13])
                np.testing.assert_array_equal(actual['condition_state'][...,15],automatic['condition_state'][...,15])
                np.testing.assert_allclose(actual['condition_state'][...,16:19].sum(-1)[values['frame_mask']],1.,atol=2e-6)
        finally:bank.close()

    def test_real_acoustic_ort_consumes_multiaxis_conditions(self):
        model=self.models['acoustic'];inputs=_example(model,2,31,4,24)
        prepare_examples(model,[inputs]);inputs['condition_state'][...,12:16]=torch.tensor([1.,1.,0.,1.])
        graph=AcousticGraph(model,steps=self.manifests['acoustic']['flow_steps'],use_flow=True).eval()
        bank=_Voicebank(self.directories['acoustic'].as_posix(),'acoustic')
        try:
            feed={name:value.numpy() for name,value in inputs.items()}
            actual=bank.evaluate(feed)
            with torch.inference_mode():expected=graph(*(inputs[name] for name in graph.input_names))
            for name,reference in zip(graph.output_names,expected,strict=True):
                np.testing.assert_allclose(actual[name],reference.numpy(),atol=3e-4,rtol=3e-4)
        finally:bank.close()

    def test_real_ort_rejects_nan_and_wrong_mask_shape(self):
        bank=_Voicebank(self.directories['variance'].as_posix(),'variance')
        inputs=_example(self.models['variance'],1,7,2,24);prepare_examples(self.models['variance'],[inputs])
        feed={name:value.numpy() for name,value in inputs.items()}
        try:
            with self.assertRaises(ValueError):bank.evaluate({**feed,'registration_mask':np.ones((1,7),np.float32)})
            with self.assertRaises(ValueError):bank.evaluate({**feed,'registration_strengths':np.full((1,7,4),np.nan,np.float32)})
        finally:bank.close()

    def test_old_interface_and_missing_contract_are_rejected_before_model_load(self):
        directory=self.root/'old_fixture';directory.mkdir(exist_ok=True)
        for interface,contract in (('chaosinger.v2.onnx.variance.v3',registration_control()),
                                   ('chaosinger.v2.onnx.variance.v4',None),
                                   ('chaosinger.v2.onnx.variance.v4',{'version':'chaosinger.v2.registration.v1','encoding':'convex_weights_v1'})):
            manifest={'model':'model.onnx','interface':interface,'controls':{'registration_control':contract,'registry_hash':registry_hash()}}
            (directory/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
            with self.assertRaises(ValueError):_Voicebank(directory.as_posix(),'variance')

    def test_only_changing_manifest_cannot_advertise_new_graph_capability(self):
        import shutil
        from deployment.native import sha256_file
        directory=self.root/'false_capability'
        shutil.copytree(self.directories['variance'],directory)
        manifest=deepcopy(self.manifests['variance'])
        graph=onnx.load(directory/'model.onnx')
        properties=[(item.key,item.value) for item in graph.metadata_props if item.key!='chaosinger.registration_control_revision']
        graph.ClearField('metadata_props')
        for key,value in properties:graph.metadata_props.add(key=key,value=value)
        onnx.save_model(graph,directory/'model.onnx',save_as_external_data=False)
        manifest['files']['model.onnx']=sha256_file(directory/'model.onnx')
        write_voicebank_config(directory,manifest)
        (directory/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'真实ONNX独立声区版本'):
            _Voicebank(directory.as_posix(),'variance')

    def test_new_native_bundle_roundtrip_keeps_saved_identity(self):
        from deployment.native import export_bundle,verify_bundle
        directory=self.root/'native_bundle'
        source=self.root/'unified'/'private_checkpoint.pt'
        manifest=export_bundle(source.as_posix(),directory.as_posix(),include_vocoder=False)
        self.assertEqual(manifest['registration_control'],registration_control())
        self.assertIsNotNone(verify_bundle((directory/'model.pt').resolve()))
        payload=read_inference_checkpoint((directory/'model.pt').as_posix())
        self.assertEqual(payload['resolved_config'].model.registration_control_revision,2)
        self.assertEqual(payload['metadata']['registration_control'],registration_control())


    def test_old_or_missing_checkpoint_revision_is_rejected(self):
        # 只构造旧元信息格式，使用测试随机权重；不读取任何已有模型。
        directory=self.root/'checkpoint_rejections';directory.mkdir(exist_ok=True)
        reference=write_checkpoint(directory.resolve(),self.models['variance'])
        payload=torch.load(project_path(reference),map_location='cpu',weights_only=True)
        for revision in (None,1):
            old=deepcopy(payload)
            if revision is None:old['config']['model'].pop('registration_control_revision')
            else:old['config']['model']['registration_control_revision']=revision
            old_path=directory/f'old_{revision}.pt';torch.save(old,old_path)
            with self.assertRaisesRegex(ValueError,'旧|revision'):read_inference_checkpoint(old_path.as_posix())


if __name__=='__main__':unittest.main()
