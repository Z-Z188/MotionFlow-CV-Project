import unittest

import torch
from deps.sige3d.torch_kernels import gather3d, scatter3d
from motionflow.encoder import Encoder3d
from utils.vae_utils.flow_cache_utils import forward_warp_cache_4d, forward_warp_cache_5d
from utils.vae_utils.mask_utils import dilate_mask


class CacheTests(unittest.TestCase):
    def test_zero_flow(self):
        x = torch.randn(2, 3, 4, 5, 7).transpose(-1, -2)
        torch.testing.assert_close(forward_warp_cache_5d(x, torch.zeros(7, 5, 2)), x)

    def test_resized_flow_per_sample(self):
        x = torch.arange(24.).reshape(2, 1, 3, 4)
        flow = torch.zeros(2, 2, 3, 2)
        flow[0, 0] = 1
        flow[1, 1] = -1
        expected = torch.zeros_like(x)
        expected[0, :, :, :2] = x[0, :, :, 2:]
        expected[1, :, 1:] = x[1, :, :-1]
        torch.testing.assert_close(forward_warp_cache_4d(x, flow), expected)

    def test_dilation(self):
        mask = torch.zeros(2, 5, 5, dtype=torch.bool)
        mask[1, 2, 2] = True
        out = dilate_mask(mask, (2, 1))
        self.assertFalse(out[0].any())
        self.assertEqual(out.sum().item(), 7)

    def test_block_roundtrip(self):
        x = torch.randn(2, 3, 2, 4, 4)
        origins = torch.tensor([[0, 0], [2, 0], [0, 2], [2, 2]])
        blocks = gather3d(x, 2, 2, origins)
        result = scatter3d(blocks, torch.zeros_like(x), 0, 0, 1, 1, origins)
        torch.testing.assert_close(result, x)

    @torch.no_grad()
    def test_encoder(self):
        model = Encoder3d(dim=8, z_dim=4, dim_mult=[1], num_res_blocks=1,
                          temperal_downsample=[]).eval()
        x = torch.randn(1, 3, 4, 8, 8)
        cache = [None] * 20
        model(x, feat_cache=cache, feat_idx=[0], is_first_frame=True)
        model(x, feat_cache=cache, feat_idx=[0])
        model.set_mode('sparse')
        model.set_masks({(8, 8): torch.ones(8, 8, dtype=torch.bool)})
        model.flow_cache(torch.zeros(8, 8, 2))
        out = model(x, feat_cache=cache, feat_idx=[0])
        self.assertEqual(out.shape, (1, 4, 4, 8, 8))
        self.assertTrue(torch.isfinite(out).all())
