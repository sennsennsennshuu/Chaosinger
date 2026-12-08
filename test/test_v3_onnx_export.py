"""v3三图真实导出/CPU ORT回归；小结构只用于工程单元测试，不冒充768d正式验收。"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest
from uuid import uuid4

import numpy as np
import torch

from basics.config import Config, ModelConfig, load_config
from basics.contract import STATE_DIM, contract, contract_hash
from deployment.contracts import (ROOT, CONTRACT_SHA256_V1, canonical_hash, relative_path, safe_member,
    validate_external_data, validate_manifest)
from deployment.onnx import (_example, _verify_graph, export_model, require_production_model)
from deployment.ort_validate import validate_reference
from deployment.split_onnx import VarianceGraph, AcousticGraph
from deployment.speakers import validate_deployment_tables
from deployment.ort_runtime import load_package
from deployment.voicebank_config import write_voicebank_config
from deployment.contracts import read_json, sha256_file
from modules.neural.split import VarianceSinger, AcousticSinger
from test.test_v3_runtime import ort_interpreter


def fixture_config(task):
    """不生成yaml，不经过正式768d配置解析器，不能从CLI选择该小结构。"""
    config=Config(task=task)
    config.model=ModelConfig(hidden_size=32,num_heads=2,encoder_layers=1,state_layers=1,
        phonator_layers=1,flow_layers=1,ffn_multiplier=4,kernel_size=3,
        dropout=0.,drop_path_rate=0.,gradient_checkpointing=False)
    return config


class OnnxExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(20261208)
        cls.output=Path('artifacts')/('test_v3_onnx_'+uuid4().hex)
        cls.output.mkdir(parents=True)
        cls.tables={'vocabulary':{'<pad>':0,'SP':1,'zh:b':2,'zh:a':3,'zh:n':4,'AP':5,'ja:a':3,'en:aa':3,'nan:a':3},
                    'speakers':{'singer':0,'second':1},'languages':{'zh':0,'ja':1,'en':2,'nan':3}}
        cls.tables=validate_deployment_tables({**cls.tables, 'dictionary_sha256':{
            'dictionaries/opencpop-extension.txt':sha256_file('dictionaries/opencpop-extension.txt')}})
        cls.variance=VarianceSinger(fixture_config('variance'),6,2,4).eval()
        cls.acoustic=AcousticSinger(fixture_config('acoustic'),6,2,4).eval()
        with torch.no_grad():
            # 激活Flow与身份/微观读出，避免零初始化路径掩盖条件接线问题。
            cls.acoustic.flow.output.weight.normal_(0.,.005)
            cls.acoustic.source_filter.weight.normal_(0.,.005)
            cls.acoustic.identity_acoustic.weight.normal_(0.,.005)
        cls.manifests={}
        for task,model in (('variance',cls.variance),('acoustic',cls.acoustic)):
            cls.manifests[task]=export_model(model,(cls.output/task).as_posix(),
                unit_fixture=True,external_weights=True,**cls.tables)
        from modules.neural.acoustic_waveform import FrozenVocoder
        cls.vocoder=FrozenVocoder(Path(cls.acoustic.config.vocoder_checkpoint)).eval()
        cls.manifests['vocoder']=export_model(cls.acoustic,(cls.output/'vocoder').as_posix(),
            task='vocoder',vocoder=cls.vocoder,unit_fixture=True,external_weights=True,**cls.tables)

    @classmethod
    def tearDownClass(cls):
        # 只清本测试独占UUID根；报错时unittest不会进入此方法，保留失败现场。
        shutil.rmtree(cls.output)

    def test_three_graphs_dynamic_cpu_parity_and_external_data(self):
        for task,manifest in self.manifests.items():
            with self.subTest(task=task):
                self.assertEqual(manifest['interface'],'chaosinger.v3.onnx.v1')
                self.assertEqual(manifest['state_contract'],contract())
                self.assertTrue(manifest['external_data'])
                self.assertFalse(manifest['production_architecture'])
                self.assertEqual([(case['batch'],case['frames']) for case in manifest['validation']['cpu']['cases']],
                                 [(1,7),(2,11),(1,1)] if task=='vocoder' else [(1,9),(2,13),(1,1)])
                self.assertEqual(manifest['validation']['cuda'],None)

    def test_graph_and_sidecars_preserve_complete_shared_vocabulary_metadata(self):
        """验证真实图和全部配套文件；仅validate_table通过不足以作为端到端证据。"""
        import onnx
        import yaml
        evidence = {}
        for task in self.manifests:
            directory,manifest,path = load_package((self.output/task).as_posix(),task)
            graph = onnx.load(str(path),load_external_data=False)
            metadata = {item.key:item.value for item in graph.metadata_props}
            self.assertGreater(len(manifest['vocabulary']),manifest['vocab_size'])
            self.assertEqual(metadata['chaosinger.tables_sha256'],canonical_hash(self.tables))
            self.assertEqual(metadata['chaosinger.vocab_size'],str(self.tables['vocab_size']))
            self.assertEqual(json.loads(metadata['chaosinger.global_phonemes']),self.tables['global_phonemes'])
            self.assertEqual(json.loads(metadata['chaosinger.merged_phoneme_groups']),self.tables['merged_phoneme_groups'])
            public_cfg = yaml.safe_load((directory/'config.yaml').read_text(encoding='utf-8'))
            self.assertEqual(public_cfg['engine'],'chaosinger')
            self.assertEqual(public_cfg['task'],task)
            self.assertEqual(public_cfg[task],'model.onnx')
            if task != 'vocoder':
                for name,value in self.tables.items():
                    self.assertEqual(manifest[name],value)
                    self.assertEqual(read_json(directory/'tables.json')[name],value)
                self.assertEqual(read_json(directory/'phonemes.json'),self.tables['vocabulary'])
                sidecar = read_json(directory/'phonemes.meta.json')
                self.assertEqual(sidecar['vocab_size'],self.tables['vocab_size'])
                self.assertEqual(sidecar['dictionary_sha256'],self.tables['dictionary_sha256'])
                self.assertTrue((directory/'base.emb').is_file())
                self.assertEqual(public_cfg['speaker_base']['file'],'base.emb')
                for spk,emb_name in manifest['speaker_embeddings']['files'].items():
                    self.assertTrue((directory/emb_name).is_file())
                    self.assertEqual(public_cfg['speaker_embeddings']['files'][spk],emb_name)
            evidence[task] = {'manifest':manifest,'graph_metadata':metadata}
        # 专项验收显式请求时才保存回执，普通单测不产生固定路径的共享状态。
        target = os.environ.get('CHAOSINGER_V3_E_RECEIPT_DIR')
        if target:
            path = relative_path(target,output=True)
            path.mkdir(parents=True,exist_ok=True)
            (path/'small_export_evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

    def test_v2_style_speaker_selection_freeze_emb_and_base_population_mean(self):
        """验证对齐 v2 的 --export_spk / --freeze_spk / --emb_name / .emb / base.emb 行为。"""
        import yaml
        from deployment.speaker_base import read_speaker_base
        expected_base = self.variance.speaker.weight.detach().to(dtype=torch.float64).mean(dim=0).to(torch.float32).numpy()
        # 1. 多声线混合 + 自定义 .emb 文件名
        mixed_dir = (self.output/'var_mixed').as_posix()
        mixed = export_model(self.variance, mixed_dir, unit_fixture=True,
            export_spk=['normal=singer', 'blend=singer:0.25|second:0.75'],
            emb_names=['normal=Custom_normal', 'blend=Custom_blend'], **self.tables)
        directory, loaded, _ = load_package(mixed_dir, 'variance')
        self.assertEqual(loaded['speaker_mode'], 'runtime_id')
        self.assertIsNone(loaded['frozen_speaker_id'])
        self.assertEqual(loaded['speakers'], {'normal': 0, 'blend': 1})
        self.assertEqual(loaded['speaker_embeddings']['files'],
                         {'normal': 'Custom_normal.emb', 'blend': 'Custom_blend.emb'})
        np.testing.assert_allclose(read_speaker_base(directory, loaded), expected_base, atol=1e-6)
        blend_vec = np.fromfile(directory/'Custom_blend.emb', dtype='<f4')
        expected_blend = (0.25 * self.variance.speaker.weight[0] + 0.75 * self.variance.speaker.weight[1]).detach().numpy()
        np.testing.assert_allclose(blend_vec, expected_blend, atol=1e-6)
        cfg = yaml.safe_load((directory/'config.yaml').read_text(encoding='utf-8'))
        self.assertEqual(cfg['speakers'], ['normal', 'blend'])
        # 2. 冻结单声线：移除 speaker_id 输入，仍保留全体训练底模 base.emb
        frozen_dir = (self.output/'var_frozen').as_posix()
        export_model(self.variance, frozen_dir, unit_fixture=True,
            freeze_spk='singer', emb_names=['opencpop'], **self.tables)
        f_dir, f_loaded, _ = load_package(frozen_dir, 'variance')
        self.assertEqual(f_loaded['speaker_mode'], 'frozen')
        self.assertEqual(f_loaded['frozen_speaker_id'], 0)
        self.assertNotIn('speaker_id', f_loaded['inputs'])
        self.assertEqual(f_loaded['speaker_embeddings']['files'], {'voice_0000': 'opencpop.emb'})
        np.testing.assert_allclose(read_speaker_base(f_dir, f_loaded), expected_base, atol=1e-6)

    def test_highest_global_id_and_four_language_aliases_execute_var_and_aco(self):
        """用最大AP行、SP与共享元音执行两个ORT图，验证语言ID保留和去重行边界。"""
        for task,model,cls in (('variance',self.variance,VarianceGraph),('acoustic',self.acoustic,AcousticGraph)):
            cases = []
            for language in self.tables['languages']:
                case = _example(model,batch_size=1,frames=7,tokens=3)
                vowel = 'en:aa' if language=='en' else language+':a'
                case['tokens'][0] = torch.tensor([self.tables['vocabulary']['AP'],self.tables['vocabulary']['SP'],self.tables['vocabulary'][vowel]])
                case['language_id'].fill_(self.tables['languages'][language])
                cases.append(case)
            checks = _verify_graph(cls(model).eval(),self.output/task/'model.onnx',cases)
            self.assertEqual(len(checks['cases']),4)

    def test_relabelled_json_without_new_graph_is_rejected(self):
        """全部JSON重新计算SHA后，原图tables摘要仍会阻止旧图补签。"""
        directory = self.output/'relabelled'
        shutil.copytree(self.output/'variance',directory)
        manifest = deepcopy(self.manifests['variance'])
        manifest['speakers'] = {'renamed':0,'second':1}
        manifest['speaker_embeddings']['files'] = {
            'renamed': manifest['speaker_embeddings']['files']['singer'],
            'second': manifest['speaker_embeddings']['files']['second'],
        }
        tables = validate_deployment_tables({name:manifest[name] for name in self.tables})
        manifest['tables_sha256'] = canonical_hash(tables)
        write_voicebank_config(directory,manifest)
        manifest['files'] = {name:sha256_file(directory/name) for name in manifest['files']}
        (directory/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'真实图词表metadata'):
            load_package(directory.as_posix())

    def test_rehashed_but_semantically_wrong_phoneme_sidecar_is_rejected(self):
        directory = self.output/'wrong_sidecar'
        shutil.copytree(self.output/'variance',directory)
        manifest = deepcopy(self.manifests['variance'])
        sidecar = read_json(directory/'phonemes.meta.json')
        sidecar['vocab_size'] += 1
        (directory/'phonemes.meta.json').write_text(json.dumps(sidecar),encoding='utf-8')
        manifest['files']['phonemes.meta.json'] = sha256_file(directory/'phonemes.meta.json')
        (directory/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'phonemes.meta.json'):
            load_package(directory.as_posix())

    def test_additional_unseen_batch_and_frame(self):
        graph=VarianceGraph(self.variance)
        check=_verify_graph(graph,self.output/'variance'/'model.onnx',
                            [_example(self.variance,batch_size=3,frames=17,tokens=4)])
        self.assertEqual(check['cases'][0]['batch'],3)

    def test_serialized_reference_same_inputs_cpu(self):
        for task in self.manifests:
            report=validate_reference((self.output/task).as_posix(),
                (self.output/(task+'_cpu.json')).as_posix(),provider='cpu')
            self.assertTrue(report['success'])
            self.assertEqual(len(report['cases']),3)

    def test_cross_interpreter_cpu_uses_torch_free_ort_environment(self):
        interpreter=Path(ort_interpreter())
        self.assertTrue(interpreter.is_file())
        result=subprocess.run([str(interpreter),'-B','-m','deployment.ort_validate',
            '--package',(self.output/'variance').as_posix(),
            '--output',(self.output/'cross_cpu.json').as_posix(),'--provider','cpu'],
            text=True,encoding='utf-8',capture_output=True,
            env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUTF8':'1'},timeout=120)
        self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
        report=json.loads((self.output/'cross_cpu.json').read_text(encoding='utf-8'))
        self.assertTrue(report['success'])

    @unittest.skipUnless(os.environ.get('CHAOSINGER_V3_CUDA_ORT')=='1', 'CUDA资源需与主代理协调后显式开启')
    def test_cross_interpreter_cuda_no_fallback_and_actual_nodes(self):
        for task in self.manifests:
            result=subprocess.run([ort_interpreter(),'-B','-m','deployment.ort_validate',
                '--package',(self.output/task).as_posix(),
                '--output',(self.output/(task+'_cuda.json')).as_posix(),'--provider','cuda'],
                text=True,encoding='utf-8',capture_output=True,
                env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUTF8':'1'},timeout=120)
            self.assertEqual(result.returncode,0,task+'\n'+result.stdout+'\n'+result.stderr)
            report=json.loads((self.output/(task+'_cuda.json')).read_text(encoding='utf-8'))
            self.assertGreater(report['profile']['cuda_nodes'],0)
            self.assertEqual(report['profile']['cpu_compute_nodes'],0)

    def test_small_fixture_cannot_pass_production_guard(self):
        with self.assertRaises(ValueError):
            require_production_model(self.variance)

    def test_old_state_and_version_are_rejected(self):
        for update in ({'schema_version':2},{'interface':'chaosinger.v2.onnx.v1'}):
            bad={**self.manifests['variance'],**update}
            with self.assertRaises(ValueError):
                validate_manifest(bad)
        bad=deepcopy(self.manifests['variance'])
        bad['state_contract']['state_dim']=19
        bad['state_contract_sha256']=canonical_hash(bad['state_contract'])
        with self.assertRaises(ValueError):
            validate_manifest(bad)
        with self.assertRaises((RuntimeError,ValueError)):
            self.variance.load_state_dict({name:value for name,value in self.variance.state_dict().items()
                                          if name!='_chaosinger_contract_revision'},strict=False)

    def test_external_data_path_traversal_and_unlisted_member_rejected(self):
        import onnx
        from onnx import helper,TensorProto
        for location in ('../outside.weights','C:/outside.weights','/tmp/weights','nested/../../weights','..\\weights'):
            with self.subTest(location=location),self.assertRaises((ValueError,FileNotFoundError)):
                tensor=onnx.TensorProto(name='bad',data_type=TensorProto.FLOAT,dims=[1],data_location=TensorProto.EXTERNAL)
                tensor.external_data.add(key='location',value=location)
                graph=helper.make_model(helper.make_graph([], 'bad', [], [], initializer=[tensor]))
                validate_external_data(self.output,graph,{})
        for path in ('../outside','C:/outside','/outside','a/../outside','a\\outside'):
            with self.subTest(path=path),self.assertRaises(ValueError):
                safe_member(self.output,path,exists=False)

    def test_profile_audit_accepts_only_proven_shape_scalars(self):
        """伪造profile仅用于审计器单元测试，绝不写入正式GPU验收收据。"""
        import onnx
        from onnx import helper as h,TensorProto as T
        from deployment.ort_runtime import inspect_cuda_profile
        graph=h.make_model(h.make_graph([
            h.make_node('Shape',['input'],['shape'],name='shape_node'),
            h.make_node('Gather',['shape','axis'],['width'],name='shape_gather'),
            h.make_node('Cast',['width'],['scale'],name='shape_cast',to=T.FLOAT),
            h.make_node('Gather',['weights','axis'],['value'],name='model_gather')],
            'audit_fixture',[h.make_tensor_value_info('input',T.FLOAT,['B','T',32])],[],
            initializer=[h.make_tensor('axis',T.INT64,[],[0]),h.make_tensor('weights',T.FLOAT,[3],[1,2,3])]))
        path=self.output/'audit_fixture.onnx'
        onnx.save_model(graph,path)
        def event(name,op,inputs,outputs,provider='CPUExecutionProvider'):
            return {'cat':'Node','name':name+'_kernel_time','args':{'op_name':op,
                'provider':provider,'input_type_shape':inputs,'output_type_shape':outputs}}
        cuda=event('fixture_cuda','MatMul',[{'float':[1,3]}],[{'float':[1,3]}],'CUDAExecutionProvider')
        cpu=event('shape_gather','Gather',[{'int64':[3]},{'int64':[]}],[{'int64':[]}])
        profile=self.output/'audit_fixture.json'
        profile.write_text(json.dumps([cuda,cpu]),encoding='utf-8')
        self.assertEqual(inspect_cuda_profile(profile,path)['cpu_metadata_nodes'],1)
        bad=event('model_gather','Gather',[{'float':[3]},{'int64':[]}],[{'float':[]}])
        profile.write_text(json.dumps([cuda,bad]),encoding='utf-8')
        with self.assertRaisesRegex(RuntimeError,'CPU'):
            inspect_cuda_profile(profile,path)


class ProductionStructureTests(unittest.TestCase):
    def test_torch_free_runtime_digest_is_exact_shared_contract(self):
        self.assertEqual(CONTRACT_SHA256_V1,contract_hash())

    def test_unique_768_independent_layers_exact_meta_counts(self):
        """meta只核对真实最终结构/别名，不把该检查冒充GPU前后向或大文件导出。"""
        for task,cls,expected in (('variance',VarianceSinger,588776525),('acoustic',AcousticSinger,605877784)):
            config=load_config(f'configs/{task}.yaml')
            with torch.device('meta'):
                model=cls(config,500,20,3)
            self.assertEqual(require_production_model(model),expected)
            self.assertEqual(len(list(model.named_parameters(remove_duplicate=False))),len(list(model.named_parameters())))


if __name__=='__main__':
    unittest.main()
