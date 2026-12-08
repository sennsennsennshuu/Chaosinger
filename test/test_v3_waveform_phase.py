"""真实PC-NSF相位接口回归：整句默认逐值不变，短窗复用整句相位而非重积分。"""
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from modules.neural.acoustic_waveform import FrozenVocoder,render_acoustic_waveform
from modules.neural.source_filter import SourceFilter


class WaveformPhaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(2)
        cls.vocoder=FrozenVocoder(Path('checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt')).cpu()
    @classmethod
    def tearDownClass(cls):
        del cls.vocoder;torch.set_num_threads(cls.threads)
    def inputs(self):
        generator=torch.Generator().manual_seed(20261209)
        f0=torch.linspace(180.,310.,48)[None]
        mel=torch.randn((1,48,128),generator=generator)*.1-5.
        parameters=torch.randn((1,48,12),generator=generator)*.2
        mask=torch.ones_like(f0,dtype=torch.bool)
        noise=torch.randn((1,1,48*self.vocoder.generator.upp),generator=generator)
        return [self.vocoder,SourceFilter(),parameters,mel,f0,mask,mask,noise]
    def test_default_full_phrase_equals_explicit_generator_phase_bitwise(self):
        values=self.inputs();phase=self.vocoder.generator.source_phase(values[4])
        with torch.no_grad():
            first=render_acoustic_waveform(*values)
            second=render_acoustic_waveform(*values,phase=phase)
        torch.testing.assert_close(first,second,atol=0,rtol=0)
    def test_explicit_global_phase_keeps_mel_and_micro_gradients(self):
        values=self.inputs();values[2].requires_grad_();values[3].requires_grad_()
        phase=self.vocoder.generator.source_phase(values[4])
        audio=render_acoustic_waveform(*values,phase=phase)
        audio.square().mean().backward()
        for value in (values[2],values[3]):
            self.assertIsNotNone(value.grad);self.assertTrue(torch.isfinite(value.grad).all())
            self.assertGreater(float(value.grad.abs().sum()),0.)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in self.vocoder.parameters()))
    def test_short_window_passes_exact_global_phase_slice_without_reintegrating(self):
        values=self.inputs();phase=self.vocoder.generator.source_phase(values[4]);upp=self.vocoder.generator.upp
        short=[*values]
        for index in (2,3,4,5,6):short[index]=values[index][:,12:36]
        short[7]=values[7][:,:,12*upp:36*upp]
        selected=phase[:,:,12*upp:36*upp]
        with torch.no_grad(),patch.object(self.vocoder.generator,'source_phase',side_effect=AssertionError('短窗不能重新积分')):
            result=render_acoustic_waveform(*short,phase=selected)
        self.assertEqual(tuple(result.shape),(1,24*512));self.assertTrue(torch.isfinite(result).all())
    def test_invalid_phase_dtype_shape_and_device_rejected_before_vocoder(self):
        values=self.inputs();phase=self.vocoder.generator.source_phase(values[4])
        invalid=[phase.float(),phase[:,:,:-1],phase[:,0]]
        if torch.cuda.is_available():invalid.append(phase.cuda())
        for bad in invalid:
            with self.subTest(shape=tuple(bad.shape),dtype=bad.dtype),self.assertRaisesRegex(ValueError,'显式相位'):
                render_acoustic_waveform(*values,phase=bad)

if __name__=='__main__':unittest.main(verbosity=2)
