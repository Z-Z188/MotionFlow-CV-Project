import unittest
from unittest.mock import Mock

import torch

from motionflow.motion import chunk_flow, motion_score, recompute_mask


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
