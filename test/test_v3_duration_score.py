"""DUR 的谱面条件、有效域、帧数反变换和比例监督回归。"""
import unittest

import numpy as np
import torch

from modules.neural.split import VarianceSinger
from test.test_v3_model import fixture_batch, fixture_config
from training.duration_score import score_from_row
from training.physical_objective import duration_losses


class DurationTests(unittest.TestCase):
    def test_mandarin_beat_to_syllable_keeps_original_notes(self):
        # x 和 l 的时值若先移入下一字再配谱，会误选 0.1 秒的音符切点。
        row = dict(ph_seq='SP x ing l ai', ph_dur='.02 .18 .08 .22 .3', ph_num='2 2 1',
                   note_seq='rest F4 G4 A4', note_dur='.2 .1 .2 .3')
        expected = [[1, 1, .2, 0, 1], [1, 0, .3, 65, 0], [0, 1, .3, 65, 0],
                    [1, 0, .3, 69, 0], [0, 1, .3, 69, 0]]
        np.testing.assert_allclose(score_from_row(row, 5, language='zh'), expected)
        np.testing.assert_allclose(score_from_row(row, 4, language='zh'), expected[:4])
        for lang in (None, 'en', 'ja', 'nan', 'yue'):
            self.assertEqual(score_from_row(row, 5, language=lang)[1, 4], 1.)
        row.update(ph_seq='x ing l ai', ph_dur='.2 .08 .22 .3', ph_num='1 2 1')
        np.testing.assert_allclose(score_from_row(row, 4, language='zh'), expected[1:])
        row['note_seq'] = 'E4 F4 G4 A4'
        np.testing.assert_allclose(score_from_row(row, 4, language='zh'), expected[1:])
        row['note_seq'] = 'rest F4 G4 A4'
        row.update(ph_seq='SP x ing l ai', ph_dur='.20 0 .08 .22 .3', ph_num='2 2 1')
        np.testing.assert_allclose(score_from_row(row, 4, language='zh'),
                                   [expected[0], [1, 1, .3, 65, 0], *expected[3:]])

    def test_no_repartition_for_uncertain_or_already_grouped_syllables(self):
        for seq, sizes in [('SP b a n', '1 2 1'), ('SP b a n', '2 1 1'),
                           ('SP x en/v a', '2 1 1'), ('SP n AP a', '2 1 1')]:
            row = dict(ph_seq=seq, ph_dur='.1 .1 .1 .1', ph_num=sizes,
                       note_seq='rest D4 E4', note_dur='.2 .1 .1')
            np.testing.assert_allclose(score_from_row(row, 4, language='zh'), score_from_row(row, 4))

    def test_log_mse_and_ratio_are_separate_and_skip_incomplete_groups(self):
        # 真实 1:3，预测 2:2。另一组只有一枚可监督音素，不能进入比例平均。
        score = torch.zeros(1, 7, 5)
        score[0, [0, 2, 4], 0] = 1.
        score[0, [1, 3, 5], 1] = 1.
        batch = dict(tokens=torch.tensor([[1, 2, 3, 4, 1, 2, 0]]),
                     token_durations=torch.tensor([[1., 3., 2., float('nan'), 0., 0., 0.]]),
                     loss_token_mask=torch.tensor([[1, 1, 1, 0, 1, 1, 0]], dtype=torch.bool),
                     duration_score=score)
        pred = torch.tensor([[2., 2., 2., float('nan'), 0., 0., 0.]]).log1p().requires_grad_()
        base, ratio = duration_losses(pred, batch)
        self.assertAlmostEqual(base.item(), (np.log(3/2)**2 + np.log(3/4)**2) / 5)
        self.assertAlmostEqual(ratio.item(), 1/16)
        ratio.backward()
        self.assertGreater(pred.grad[0, 0].item(), 0.)
        self.assertLess(pred.grad[0, 1].item(), 0.)
        self.assertEqual(pred.grad[0, 2:].abs().sum().item(), 0.)

    def test_csv_tie_or_missing_slur_and_silence(self):
        row = dict(ph_seq='SP b a n', ph_dur='.1 .05 .25 .2', ph_num='1 2 1',
                   note_seq='rest C4 E4 D4', note_dur='.1 .2 .1 .2', note_slur='0 0 1 0')
        expected = [[1, 1, .1, 0, 1], [1, 0, .3, 60, 0], [0, 1, .3, 60, 0], [1, 1, .2, 62, 0]]
        np.testing.assert_allclose(score_from_row(row, 4), expected)
        del row['note_slur']
        np.testing.assert_allclose(score_from_row(row, 4), expected)
        # 组内时值变化不会改变谱面条件。
        row['ph_dur'] = '.1 .15 .15 .2'
        np.testing.assert_allclose(score_from_row(row, 4), expected)

    def test_head_gradient_and_no_frame_target_input(self):
        batch = fixture_batch(batch_size=1)
        model = VarianceSinger(fixture_config(), 6, 1, 1).eval()
        score = torch.tensor([[[1., 0., .2, 65., 0.], [0., 1., .2, 65., 0.], [1., 1., .3, 0., 1.]]])
        batch['duration_score'] = score
        out = model.encode_score(batch)[1]
        batch['mel2ph'].fill_(3)
        batch['token_durations'] = torch.tensor([[0, 0, 32]])
        torch.testing.assert_close(model.encode_score(batch)[1], out, rtol=0., atol=0.)
        out.square().mean().backward()
        self.assertTrue((model.duration[0].weight.grad[:, -5:].abs().sum(0) > 0).all())
