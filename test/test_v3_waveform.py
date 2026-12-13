"""真实PC-NSF及可微声门接线门禁；不以替代声码器冒充生产VJP。"""
import unittest
from pathlib import Path
import torch
from modules.neural.source_filter import SourceFilter
from modules.neural.acoustic_waveform import FrozenVocoder,render_acoustic_waveform
from training.waveform_losses import waveform_objectives,macro_envelopes,hf_glottal_modulation


class WaveformTests(unittest.TestCase):
    def test_neutral_residual_budget_and_unvoiced_gate(self):
        source=SourceFilter()
        f0=torch.full((1,48),220.)
        visible=torch.ones_like(f0,dtype=torch.bool)
        parameters=torch.zeros((1,48,12),requires_grad=True)
        phase=torch.arange(48*64,dtype=torch.float64).reshape(1,1,-1)*220/5512.5
        residual=source.render_residual(parameters,f0,visible,visible,phase,source_hop=64,source_sample_rate=5512.5)
        self.assertEqual(residual.abs().max().item(),0)
        noisy=torch.randn_like(parameters)*20
        bounded=source.render_residual(noisy,f0,visible,visible,phase,source_hop=64,source_sample_rate=5512.5)
        self.assertLessEqual(bounded.abs().max().item(),.250001)
        gate=source.noise_gate(parameters,phase,~visible,visible,source_hop=64)
        torch.testing.assert_close(gate,torch.ones_like(gate),rtol=0,atol=0)
        with self.assertRaises(ValueError):SourceFilter(revision=2)

    def test_macro_polarity_and_finite_losses(self):
        x=torch.randn(1,48*512)*.02
        p=macro_envelopes(x)
        torch.testing.assert_close(p[...,0],macro_envelopes(-x)[...,1])
        target=torch.randn_like(x)*.025
        x.requires_grad_()
        mask=torch.ones((1,48),dtype=torch.bool)
        terms=waveform_objectives(x,target,torch.full((1,48),220.),mask,mask)
        self.assertTrue(all(torch.isfinite(value) for value in terms.values()))
        sum(terms.values()).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(),0)

    def test_real_vocoder_coupled_mel_and_micro_vjp(self):
        device='cuda' if torch.cuda.is_available() else 'cpu'
        torch.manual_seed(321)
        vocoder=FrozenVocoder(Path('checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt')).to(device)
        source=SourceFilter().to(device)
        mel=(torch.randn(1,48,128,device=device)*.1-5).requires_grad_()
        parameters=torch.zeros((1,48,12),device=device,requires_grad=True)
        f0=torch.full((1,48),220.,device=device)
        mask=torch.ones_like(f0,dtype=torch.bool)
        noise=torch.randn((1,1,48*vocoder.generator.upp),device=device)
        output=render_acoustic_waveform(vocoder,source,parameters,mel,f0,mask,mask,noise)
        target=torch.randn_like(output)*.02
        loss=sum(waveform_objectives(output,target,f0,mask,mask).values())
        loss.backward()
        for parameter in (mel,parameters):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(),0)
        self.assertFalse(any(p.requires_grad or p.grad is not None for p in vocoder.parameters()))

    def test_window_phase_reuses_full_phrase_clock_and_default_render_is_unchanged(self):
        """用真实PC-NSF比较整句与带足量上下文的短窗，不靠不同初相的包络凑数。"""
        torch.set_num_threads(2)
        torch.manual_seed(812)
        vocoder=FrozenVocoder(Path('checkpoints/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.ckpt'))
        source=SourceFilter()
        frames, first, last = 128, 20, 108
        mel=torch.randn(1,frames,128)*.03-5
        parameters=torch.randn(1,frames,12)*.02
        f0=torch.linspace(210.,235.,frames).reshape(1,-1)
        visible=torch.ones_like(f0,dtype=torch.bool)
        noise=torch.randn(1,1,frames*vocoder.generator.upp)
        phase=vocoder.generator.source_phase(f0)
        with torch.no_grad():
            full=render_acoustic_waveform(vocoder,source,parameters,mel,f0,visible,visible,noise)
            explicit=render_acoustic_waveform(vocoder,source,parameters,mel,f0,visible,visible,noise,phase=phase)
            self.assertTrue(torch.equal(full,explicit))
            sliced_phase=phase[...,first*vocoder.generator.upp:last*vocoder.generator.upp]
            local=render_acoustic_waveform(vocoder,source,parameters[:,first:last],mel[:,first:last],
                f0[:,first:last],visible[:,first:last],visible[:,first:last],
                noise[...,first*vocoder.generator.upp:last*vocoder.generator.upp],phase=sliced_phase)
        # 两侧各避开32帧卷积上下文，中央区域的载波/噪声与整句逐值对齐。
        hop=source.hop
        torch.testing.assert_close(local[:,32*hop:-32*hop],
            full[:,(first+32)*hop:(last-32)*hop],rtol=2e-4,atol=2e-5)
        local_phase=vocoder.generator.source_phase(f0[:,first:last])
        self.assertGreater((torch.sin(2*torch.pi*local_phase)-
                            torch.sin(2*torch.pi*sliced_phase)).abs().max().item(),.1)
        with self.assertRaisesRegex(ValueError,'显式相位'):
            render_acoustic_waveform(vocoder,source,parameters,mel,f0,visible,visible,noise,phase=phase.float())


if __name__=='__main__':unittest.main()
