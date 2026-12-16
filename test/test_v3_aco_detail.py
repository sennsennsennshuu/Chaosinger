"""合成分支核验：音高、颤音与传给 ACO 的编码状态一致，遮挡数据不能泄漏。"""
import unittest
import torch

from basics.contract import decode_state
from inference.aco_detail import articulate, score_pitch
from inference.aco_release import release_mel


class DetailTests(unittest.TestCase):
    def test_soft_release_only_where_both_models_predict_a_drop(self):
        # 同时检查四种情形：两头都转弱、仅 ACO、仅 VAR、两头都弱但用户手绘。
        mask = torch.ones(4, 125, dtype=torch.bool)
        uv = mask.clone()
        uv[:, 100:] = False
        state = torch.zeros(4, 125, 32)
        state[..., 25] = .50
        state[[0, 2, 3], 66:, 25] = .375
        mel = torch.full((4, 125, 128), -4.)
        mel[[0, 1, 3], 66:] -= 1.
        edits = {'state_mask': torch.zeros_like(state)}
        edits['state_mask'][3, :, 27] = 1.
        pristine = state.clone()
        result = release_mel(mel, uv, mask, state, edits)
        self.assertLess(result[0, 80, 70].item(), mel[0, 80, 70].item())
        self.assertTrue(torch.equal(result[1:], mel[1:]))
        self.assertTrue(torch.equal(result[:, :45], mel[:, :45]))
        self.assertTrue(torch.equal(result[:, 100:], mel[:, 100:]))
        self.assertTrue(torch.equal(pristine, state))
        mask[:, 62] = False
        mel[:, 62] = float('nan')
        partial = release_mel(mel, uv, mask, state)
        self.assertTrue(torch.equal(partial[mask], mel[mask]))

    def test_preserve_explicit_pitch_and_all_vibrato(self):
        mask = torch.ones(1, 4, dtype=torch.bool)
        batch = dict(frame_mask=mask, note_rest=~mask, note_midi=torch.full((1, 4), 69.),
                     note_duration=torch.tensor([[.10, 1., .10, .10]]), note_phase=torch.full((1, 4), .5))
        code = torch.zeros(1, 4, 32)
        code[..., 3] = .2
        code[..., 8] = -.6
        values = dict(condition_state=code, base_cents=torch.full((1, 4), 20.), transition_cents=code[..., 2],
                      vibrato_cents=torch.full((1, 4), 40.), vibrato_extent_cents=torch.full((1, 4), 40.),
                      f0=torch.full((1, 4), 440. * 2**(60./1200)), voiced=mask)
        edits = {'state_mask': torch.zeros_like(code)}
        edits['state_mask'][0, 2, 0] = edits['state_mask'][0, 3, 1] = 1.
        result = score_pitch(values, batch, edits)
        for key in ('vibrato_cents', 'vibrato_extent_cents'):
            torch.testing.assert_close(result[key], values[key], rtol=0, atol=0)
        torch.testing.assert_close(result['f0'][:, 0], result['f0'][:, 1], rtol=0, atol=0)
        torch.testing.assert_close(result['f0'][:, 2:], values['f0'][:, 2:], rtol=0, atol=0)
        torch.testing.assert_close(result['condition_state'][:, 2:], code[:, 2:])
        decoded = decode_state(result['condition_state'])
        for key in ('f0', 'vibrato_cents', 'vibrato_extent_cents'):
            torch.testing.assert_close(decoded[key][:, :2], result[key][:, :2], atol=.0002, rtol=0)

    def test_detail_preserves_energy_and_respects_boundaries(self):
        mel = torch.randn(1, 6, 128) - 5.
        active = torch.tensor([[True, True, False, True, True, True]])
        voiced = torch.tensor([[True, True, False, False, True, True]])
        y = articulate(mel, voiced, active)
        torch.testing.assert_close(y.exp().square().sum(-1), mel.exp().square().sum(-1), atol=1e-6, rtol=1e-5)
        self.assertFalse(torch.equal(y, mel))
        mel[:, 2:4] = -9.
        z = articulate(mel, voiced, active)
        torch.testing.assert_close(z[:, :2], y[:, :2])
        torch.testing.assert_close(z[:, 4:], y[:, 4:])
