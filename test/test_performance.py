"""额外演唱层的实际边界：编辑优先、声学条件一致、补帧不跨句传播。"""
import unittest
import torch

from inference.performance import with_transition
from inference.performance_renderer import SpeakerEnvelope, band_levels
from modules.neural.transition_head import TransitionHead
from modules.neural.residual_decoder import ResidualDecoder


class PerformanceTests(unittest.TestCase):
    def test_frozen_alias_dynamic_envelope(self):
        """将训练表第 1 行设为冻结第 0 行。实跑 ONNX，覆盖带谱包络时的动态帧索引。"""
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from deployment.onnx import _example, _export_graph, _verify_graph
        from deployment.speakers import build_speaker_export
        from deployment.split_onnx import AcousticGraph
        from modules.neural.split import AcousticSinger
        from test.test_v3_onnx_export import fixture_config

        torch.manual_seed(77)
        model = AcousticSinger(fixture_config('acoustic'), 6, 2, 4).eval()
        selected = build_speaker_export({'a': 0, 'b': 1}, model.speaker.weight, freeze_spk='solo=b')
        model.speaker = torch.nn.Embedding.from_pretrained(selected.embeddings)
        params = dict(center=torch.zeros(51), std=torch.ones(51),
                      weight=torch.zeros(51, 16), bias=torch.linspace(-.2, .2, 16))
        performance = SimpleNamespace(decoder=ResidualDecoder(32, 32), scale=.45,
                                      envelope=SpeakerEnvelope(params, 32, 1, 'cpu'))
        graph = AcousticGraph(model, frozen_speaker=0, performance=performance,
                              source_ids=selected.source_ids).eval()
        self.assertEqual(graph.envelope.speaker, 0)
        self.assertEqual(performance.envelope.speaker, 1)
        self.assertNotIn('speaker_id', graph.input_names)
        cases = [_example(model, batch_size=b, frames=t, tokens=n)
                 for b, t, n in ((1, 9, 3), (2, 13, 2), (1, 1, 1))]
        Path('work').mkdir(exist_ok=True)
        with TemporaryDirectory(dir='work') as tmp:
            path = Path(tmp) / 'model.onnx'
            _export_graph(graph, path, cases[0])
            _verify_graph(graph, path, cases)

    def test_speaker_envelope_isolation(self):
        # 随机支路整体偏亮时必须保留带内纹理；休止、补帧和其他歌手不应跟着变化。
        size = 32 + 19
        params = dict(center=torch.zeros(size), std=torch.ones(size),
                      weight=torch.zeros(size, 16), bias=torch.zeros(16))
        layer = SpeakerEnvelope(params, 32, 2, 'cpu')
        mask = torch.tensor([[True, True, False]]).expand(3, -1)
        batch = dict(speaker_id=torch.tensor([2, 1, 2]), speaker_strength=torch.tensor([1., 1., 0.]),
                     frame_mask=mask, note_rest=torch.tensor([[False, True, False]]).expand_as(mask),
                     phone_phase=mask.float())
        mean = torch.randn(3, 3, 128)
        mel = mean + .3 * torch.randn_like(mean)
        result = layer(torch.zeros(3, 3, 32), mean, mel, batch, dict(voiced=mask, f0=mask.float()*220))
        torch.testing.assert_close(band_levels(result[0, 0]), band_levels(mean[0, 0]))
        self.assertTrue(torch.equal(result[1:], mel[1:]))
        self.assertTrue(torch.equal(result[0, 1:], mel[0, 1:]))
        torch.testing.assert_close(result[0, 0].view(16, 8).diff(), mel[0, 0].view(16, 8).diff())

    def test_edit_pause_and_carrier(self):
        # 第一个音已手工指定，第二帧位于休止，第三个音向上滑一个半音，末尾为补帧。
        mask=torch.tensor([[1,1,1,0]],dtype=torch.bool)
        rest=torch.tensor([[0,1,0,0]],dtype=torch.bool)
        b=dict(frame_mask=mask,note_rest=rest,note_midi=torch.full((1,4),69.))
        code=torch.zeros(1,4,32)
        code[0,:,0]=torch.tensor([-.78,-1.,-.78,0.])
        info=dict(voiced=mask&~rest,transition_cents=torch.zeros(1,4),pitch_cents=torch.zeros(1,4),
                  f0_continuous=mask.float()*440.,state=code)
        locked=torch.zeros_like(code)
        locked[0,0,2]=1.
        out=with_transition(info,b,torch.full((1,4),100.),{'state_mask':locked})
        self.assertTrue(torch.equal(out['state'][:,[0,1,3]],code[:,[0,1,3]]))
        self.assertEqual(out['f0'][0,1].item(),0.)
        self.assertAlmostEqual(out['f0'][0,2].item(),440.*2**(1./12),places=3)
        self.assertAlmostEqual((out['condition_state'][0,2,0].item()+1.)*2000.,
                               out['f0'][0,2].item(),places=3)
        self.assertEqual(code[0,2,2].item(),0.)

    @torch.inference_mode()
    def test_padding_not_a_neighbour(self):
        # 真实生成路径中的条件卷积如果忽略 mask，会在拼批后改变句尾气音。
        torch.manual_seed(35)
        decoder=ResidualDecoder(32,32).eval()
        trans=TransitionHead(32,32).eval()
        torch.nn.init.normal_(trans.head[-1].weight,std=.02)
        parts=[torch.randn(1,19,n) for n in (32,128,32,128)]
        identity=torch.randn(1,32)
        ticks=torch.arange(19)[None]
        def render(length):
            mask=ticks[:,:length]<12
            h,c,s,n=[t[:,:length] for t in parts]
            b=dict(frame_mask=mask,note_rest=~mask,note_midi=62.+ticks[:,:length],
                   note_duration=mask.float(),phone_phase=ticks[:,:length]/20.,note_phase=ticks[:,:length]/20.)
            return (*decoder.generate(h,c,s,identity,mask,n,steps=2),trans(h,s,b))
        for short,long in zip(render(12),render(19),strict=True):
            torch.testing.assert_close(short,long[:,:12],atol=3.e-5,rtol=1.e-5)
            self.assertTrue((long[:,12:]==0.).all())

if __name__=='__main__':
    unittest.main()
