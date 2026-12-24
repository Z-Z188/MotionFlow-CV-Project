import unittest
from unittest.mock import Mock

import torch

from motionflow.dit import pack_tokens, reference_attention
from motionflow.motion import chunk_flow, motion_score, recompute_mask
from utils.vae_utils.flow_cache_utils import forward_warp_cache_4d


class MotionTests(unittest.TestCase):
    def test_last_frames_and_backward_direction(self):
        prev, cur = torch.randn(1, 3, 1, 4, 4), torch.randn(1, 3, 4, 4, 4)
        estimator = Mock()
        field = torch.rand(1, 2, 4, 4)
        estimator.compute_flow_from_tensors.return_value = (None, field)
        self.assertIs(chunk_flow(estimator, prev, cur), field)
        args, kwargs = estimator.compute_flow_from_tensors.call_args
        torch.testing.assert_close(args[0], prev[:, :, -1])
        torch.testing.assert_close(args[1], cur[:, :, -1])
        self.assertEqual(kwargs["stage"], "lookahead")

    def test_camera_motion_and_foreground(self):
        field = torch.ones(2, 2, 6, 6)
        self.assertEqual(motion_score(field).count_nonzero(), 0)
        field[0, 0, :2, :2] += 9
        fg = torch.zeros(2, 6, 6, dtype=torch.bool)
        fg[:, :2, :2] = True
        score = motion_score(field, foreground=fg, previous=torch.ones_like(fg).float(), eta=0.5)
        self.assertEqual(score[0, 0, 0], 4.5)
        self.assertEqual(score[0, -1, -1], 0.5)
        self.assertTrue(recompute_mask(score, (3, 3), 0.1)[0, 0, 0])

    def test_budget(self):
        for ratio, expected in [(0, 0), (0.26, 3), (1, 8)]:
            mask = recompute_mask(torch.randn(2, 6, 6), (2, 4), ratio)
            self.assertEqual(mask.sum((1, 2)).tolist(), [expected, expected])

    def test_mixed_lengths_and_restore(self):
        x = torch.arange(24.).reshape(3, 4, 2)
        keep = torch.tensor([[1, 0, 0, 1], [0, 0, 1, 0], [0, 0, 0, 0]], dtype=torch.bool)
        p = pack_tokens(x, keep, sparse_bs=2)
        self.assertEqual(p.cu_seqlens.tolist(), [0, 2, 3, 7])
        self.assertEqual(p.cu_seqlens.dtype, torch.int32)
        self.assertEqual(p.positions.tolist(), [0, 3, 2, 0, 1, 2, 3])
        old = torch.arange(24.).reshape(3, 2, 2, 2)
        flow = torch.zeros(3, 2, 2, 2)
        flow[:, 0] = 1
        cache = forward_warp_cache_4d(old, flow).flatten(2).transpose(1, 2)
        output = p.restore(p.values + 1, cache)
        self.assertFalse(keep[2].any())
        keep[2] = True
        torch.testing.assert_close(output, torch.where(keep[..., None], x+1, cache))
        torch.testing.assert_close(output[1, 0], old[1, :, 0, 1])

    def test_separate_attention_with_empty_samples(self):
        x = torch.tensor([1., 3., 0., 0., 5., 9.]).reshape(3, 2, 1)
        for mask in (x[..., 0] > 0, torch.zeros(3, 2, dtype=torch.bool)):
            p = pack_tokens(x, mask)
            v = p.values.unsqueeze(1)
            q = torch.zeros_like(v)
            out = reference_attention(p, q, q, v)
            self.assertEqual(out.flatten().tolist(), [2., 2., 7., 7.] if mask.any() else [])
