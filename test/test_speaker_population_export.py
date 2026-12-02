"""完整训练说话人平均底模的发布边界；不训练、改写或签收正式声库音质。"""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch

from deployment.native import sha256_file
from deployment.speaker_base import (export_speaker_base, mix_speaker_embeddings,
    read_speaker_base, validate_speaker_base_contract)


class SpeakerPopulationExportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='test_speaker_population_', dir='test')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def fixture(self, source=None):
        # 部署模型已选成单声线，来源全表仍有三行，防止错误计算产品子集均值。
        source = (torch.tensor([[1., 2., 3., 4.], [-3., 6., 2., -8.], [7., -9., 3., 1.]])
                  if source is None else source)
        model = SimpleNamespace(config=SimpleNamespace(model=SimpleNamespace(speaker_base_revision=0)),
            speaker=torch.nn.Embedding.from_pretrained(source[:1].clone()))
        payload = {'step': 12, 'speakers': {f'train_{i}': i for i in range(len(source))}}
        return model, payload, source

    def manifest(self, source=None):
        model, payload, source = self.fixture(source)
        contract = export_speaker_base(model, payload, self.root, population_embeddings=source)
        return {'task': 'variance', 'speaker_base': contract,
            'speaker_embeddings': {'dimension': source.shape[1], 'dtype': 'float32_little_endian',
                                   'files': {'product_only': 'product_only.emb'}},
            'files': {'base.emb': sha256_file(self.root / 'base.emb')}}

    def test_full_training_table_used_before_product_selection_without_new_training(self):
        manifest = self.manifest()
        contract = manifest['speaker_base']
        self.assertEqual(contract, {'revision': 2, 'file': 'base.emb',
            'semantics': 'training_speaker_mean', 'mixing': 'base_complement_v1',
            'population': {'speaker_count': 3, 'weighting': 'equal'}})
        expected = self.fixture()[2].double().mean(0).float().numpy()
        np.testing.assert_array_equal(read_speaker_base(self.root, manifest), expected)
        self.assertFalse(np.array_equal(expected, self.fixture()[0].speaker.weight[0].numpy()))

    def test_zero_all_full_and_intermediate_use_same_population_definition(self):
        vectors = self.fixture()[2].numpy()
        base = vectors.astype(np.float64).mean(0).astype(np.float32)
        zero = mix_speaker_embeddings(np.zeros(3, np.float32), vectors, base)
        everyone = mix_speaker_embeddings(np.ones(3, np.float32), vectors, base)
        np.testing.assert_array_equal(zero, base)
        np.testing.assert_allclose(zero, everyone, rtol=1e-6, atol=1e-6)
        for amount in (0., .25, .5, .75, 1.):
            weights = np.array([amount, 0., 0.], np.float32)
            result = mix_speaker_embeddings(weights, vectors, base)
            np.testing.assert_allclose(result, (1-amount)*base+amount*vectors[0], rtol=0, atol=1e-6)

    def test_full_strength_preserves_original_float32_bit_patterns(self):
        vectors = np.array([[-0., 1e-40, -1e-40, 2.], [1., 2., 3., 4.]], np.float32)
        base = vectors.astype(np.float64).mean(0).astype(np.float32)
        result = mix_speaker_embeddings(np.array([1., 0.], np.float32), vectors, base)
        self.assertEqual(result.tobytes(), vectors[0].tobytes())

    def test_symmetric_population_can_have_legal_zero_mean(self):
        source = torch.tensor([[1., -2., 3., -4.], [-1., 2., -3., 4.]])
        manifest = self.manifest(source)
        np.testing.assert_array_equal(read_speaker_base(self.root, manifest), np.zeros(4, np.float32))

    def test_rejects_incomplete_source_table_and_unupdated_checkpoint(self):
        for mutation in ('missing_table', 'duplicate_id', 'extra_row', 'nonfinite', 'step_zero'):
            model, payload, source = self.fixture()
            if mutation == 'missing_table': payload.pop('speakers')
            elif mutation == 'duplicate_id': payload['speakers']['alias'] = 0
            elif mutation == 'extra_row': source = source[:1]
            elif mutation == 'nonfinite': source[1, 0] = float('nan')
            else: payload['step'] = 0
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                export_speaker_base(model, payload, self.root, population_embeddings=source)
            self.assertFalse((self.root / 'base.emb').exists())

    def test_contract_rejects_false_population_or_mixed_training_semantics(self):
        manifest = self.manifest()
        for value in (0, -1, True, 2., '3'):
            broken = deepcopy(manifest); broken['speaker_base']['population']['speaker_count'] = value
            with self.subTest(count=value), self.assertRaises(ValueError): validate_speaker_base_contract(broken)
        for change in ('extra_training', 'weighted', 'wrong_semantics', 'missing_population'):
            broken = deepcopy(manifest); contract = broken['speaker_base']
            if change == 'extra_training': contract['training'] = {'base_records': 2, 'interpolation_records': 3}
            elif change == 'weighted': contract['population']['weighting'] = 'record_count'
            elif change == 'wrong_semantics': contract['semantics'] = 'shared_neutral'
            else: contract.pop('population')
            with self.subTest(change=change), self.assertRaises(ValueError): validate_speaker_base_contract(broken)


if __name__ == '__main__':
    unittest.main(verbosity=2)
