# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Course extract: Wan encoder and sparse blocks, without decoder or training utilities."""
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange

from deps.sige3d import SIGECausalConv3d, Gather3d, Scatter3d, \
    ScatterWithBlockResidual3d, ScatterGather3d, SIGEModel3d, SIGEModule3d, \
    SIGEConv2d, Gather2d, Scatter2d

CACHE_T = 2


class CausalConv3d(nn.Conv3d):
    """
    Causal 3d convolusion.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 因为 nn.Conv3d.padding 的顺序是 (T, H, W)，
        # 而 F.pad 对 5D Tensor 的 padding 顺序是 (W, H, T)（而且是成对的）
        self._padding = (self.padding[2], self.padding[2],
                         self.padding[1], self.padding[1],
                         2 * self.padding[0], 0)
        # nn.Conv3d内部会自动pad, 要关掉
        self.padding = (0, 0, 0)

    def forward(self, x, cache_x=None):
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        x = F.pad(x, padding)   # 默认就是零填充

        return super().forward(x)


class RMS_norm(nn.Module):
    def __init__(self, dim, channel_first=True, images=True, bias=False, eps=1e-6):
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)

        self.channel_first = channel_first
        self.scale = dim**0.5
        self.eps = eps

        # 这些 nn.Parameter 在推理（inference）时，正常情况下就是从训练好的权重里加载进来的
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.

    def forward(self, x):
        return F.normalize(x, dim=1, eps=self.eps) * self.scale \
            * self.gamma + self.bias


class Upsample(nn.Upsample):

    def forward(self, x):
        """
        Fix bfloat16 support for nearest neighbor interpolation.
        """
        return super().forward(x.float()).type_as(x)


time_list = []
class Resample(SIGEModule3d):
    def __init__(self, dim, resample_mode, block_size=6):
        assert resample_mode in ('none', 'upsample2d', 'upsample3d', 'downsample2d',
                                 'downsample3d')
        super().__init__()
        self.dim = dim
        self.resample_mode = resample_mode

        # layers
        if resample_mode == 'upsample2d':
            # self.resample = nn.Sequential(
            #     Upsample(scale_factor=(2., 2.), mode='nearest-exact'),
            #     nn.Conv2d(dim, dim // 2, 3, padding=1))

            self.spatupsample = Upsample(
                scale_factor=(2., 2.), mode='nearest-exact')
            self.conv = SIGEConv2d(dim, dim // 2, 3, padding=1)
            # self.conv = nn.Conv2d(dim, dim // 2, 3, padding=1)

            self.gather2d = Gather2d(self.conv, block_size=block_size)
            self.scatter2d = Scatter2d(self.gather2d)

        elif resample_mode == 'upsample3d':
            # self.resample = nn.Sequential(
            #     Upsample(scale_factor=(2., 2.), mode='nearest-exact'),
            #     nn.Conv2d(dim, dim // 2, 3, padding=1))

            self.spatupsample = Upsample(
                scale_factor=(2., 2.), mode='nearest-exact')
            self.conv = SIGEConv2d(dim, dim // 2, 3, padding=1)
            # self.conv = nn.Conv2d(dim, dim // 2, 3, padding=1)

            self.gather2d = Gather2d(self.conv, block_size=block_size)
            self.scatter2d = Scatter2d(self.gather2d)

            self.time_conv = SIGECausalConv3d(
                dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
            self.gather3d = Gather3d(self.time_conv, block_size=block_size)
            self.scatter3d = Scatter3d(self.gather3d)

        elif resample_mode == 'downsample2d':
            # self.resample = nn.Sequential(
            #     nn.ZeroPad2d((0, 1, 0, 1)), # 右边、下边补 1，保证 stride=2 时尺寸整齐（常见 trick
            #     nn.Conv2d(dim, dim, 3, stride=(2, 2)))

            self.downpad = nn.ZeroPad2d((0, 1, 0, 1))
            self.conv = SIGEConv2d(dim, dim, 3, stride=(2, 2))
            # self.conv = nn.Conv2d(dim, dim, 3, stride=(2, 2))
            self.gather2d = Gather2d(self.conv, block_size=block_size)
            self.scatter2d = Scatter2d(self.gather2d)

        elif resample_mode == 'downsample3d':
            # self.resample = nn.Sequential(
            #     nn.ZeroPad2d((0, 1, 0, 1)),
            #     nn.Conv2d(dim, dim, 3, stride=(2, 2)))

            self.downpad = nn.ZeroPad2d((0, 1, 0, 1))
            self.conv = SIGEConv2d(dim, dim, 3, stride=(2, 2))
            self.gather2d = Gather2d(self.conv, block_size=block_size)
            self.scatter2d = Scatter2d(self.gather2d)

            self.time_conv = SIGECausalConv3d(
                dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
            self.gather3d = Gather3d(self.time_conv, block_size=block_size)
            self.scatter3d = Scatter3d(self.gather3d)

    def first_forward(self, x, feat_cache=None, feat_idx=[0]):
        b, c, t, h, w = x.size()
        self.spatial_res = (int(h), int(w))
        if self.resample_mode == 'upsample3d':
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = 'Rep'
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -CACHE_T:, :, :].clone()
                    if cache_x.shape[2] < CACHE_T and feat_cache[
                            idx] is not None and feat_cache[idx] != 'Rep':
                        # cache last frame of last two chunk
                        cache_x = torch.cat([
                            feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(
                                cache_x.device), cache_x
                        ],
                            dim=2)

                    if feat_cache[idx] == 'Rep':
                        x = self.time_conv(x)
                    else:
                        x = self.time_conv(x, feat_cache[idx])
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1

                    # 把时间维度扩展为2倍, 用通道维翻倍（2C）换来时间维翻倍（2T）
                    # 和空间上采样直接用Upsample(scale_factor=(2., 2.)不一样
                    x = x.reshape(b, 2, c, t, h, w)
                    x = torch.stack(
                        (x[:, 0, :, :, :, :], x[:, 1, :, :, :, :]), dim=3)
                    x = x.reshape(b, c, t * 2, h, w)

        # 统一做空间 2D resample
        t = x.shape[2]
        x = rearrange(x, 'b c t h w -> (b t) c h w')

        if self.resample_mode == 'upsample3d' or self.resample_mode == 'upsample2d':
            x = self.spatupsample(x)
            x = self.conv(x)    # 2D卷积

        if self.resample_mode == 'downsample2d' or self.resample_mode == 'downsample3d':
            x = self.downpad(x)
            x = self.conv(x)    # 2D卷积，通过stride=2下采样

        x = rearrange(x, '(b t) c h w -> b c t h w', t=t)

        if self.resample_mode == 'downsample3d':
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = x.clone()
                    feat_idx[0] += 1
                else:

                    cache_x = x[:, :, -1:, :, :].clone()
                    x = self.time_conv(
                        torch.cat([feat_cache[idx][:, :, -1:, :, :], x], 2))
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
        return x

    def sparse_forward(self, x, feat_cache=None, feat_idx=[0]):
        if self.resample_mode == 'upsample3d':
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = 'Rep'
                    feat_idx[0] += 1
                else:
                    cache_x = x[:, :, -CACHE_T:, :, :].clone()

                    x = self.gather3d(x)

                    if cache_x.shape[2] < CACHE_T and feat_cache[
                            idx] is not None and feat_cache[idx] != 'Rep':
                        # cache last frame of last two chunk
                        cache_x = torch.cat([
                            feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(
                                cache_x.device), cache_x
                        ],
                            dim=2)

                    if feat_cache[idx] == 'Rep':
                        x = self.time_conv(x)
                    else:
                        cache = feat_cache[idx]
                        cache = self.gather3d(cache, is_cache_gather=True)
                        x = self.time_conv(x, cache)
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1

                    # 把时间维度扩展为2倍, 用通道维翻倍（2C）换来时间维翻倍（2T）
                    N, C2, T, bh, bw = x.shape
                    assert C2 % 2 == 0
                    C = C2 // 2

                    # 拆成 2 份通道
                    # [N, 2, C, T, bh, bw]
                    x = x.view(N, 2, C, T, bh, bw)

                    # 把“2”插到时间维，变成 2T
                    # [N, C, T, 2, bh, bw]
                    x = x.permute(0, 2, 3, 1, 4, 5)
                    # [N, C, 2T, bh, bw]
                    x = x.reshape(N, C, T * 2, bh, bw)

                    x = self.scatter3d(x)

        # 统一做空间 2D resample
        t = x.shape[2]
        # x = rearrange(x, 'b c t h w -> (b t) c h w')
        x = rearrange(x, 'b c t h w -> (b t) c h w').contiguous()

        if self.resample_mode == 'upsample3d' or self.resample_mode == 'upsample2d':
            x = self.spatupsample(x)
            self.spatial_res = (int(x.size(2)), int(x.size(3)))


            # torch.cuda.synchronize()
            # start = torch.cuda.Event(enable_timing=True)
            # end   = torch.cuda.Event(enable_timing=True)
            # start.record()
            x = self.gather2d(x, time_list)
            # end.record()
            # torch.cuda.synchronize()
            # time = start.elapsed_time(end)   # ms
            # if self.mode == "sparse":
            # gather2d_time_list.append(time)

            # x = self.gather2d(x.float()).to(torch.bfloat16)
            x = self.conv(x)    # 2D卷积
            x = self.scatter2d(x)

        if self.resample_mode == 'downsample2d' or self.resample_mode == 'downsample3d':
            # TODO: 稀疏计算的时候是不是不需要padding
            # DONE: 不需要
            
            # print(f"Before gather2d: x.mean(): {x.mean():.4f}")
            x = self.gather2d(x, time_list)
            # print(f"After gather2d: x.mean(): {x.mean():.4f}")

            if self.mode == "full" or self.gather2d.mode == "nocache":
                x = self.downpad(x)
            x = self.conv(x)    # 2D卷积，通过stride=2下采样
            # print(f"After conv: x.mean(): {x.mean():.4f}")
            self.spatial_res = (int(x.size(2)), int(x.size(3)))

            x = self.scatter2d(x)
            # print(f"After scatter2d: x.mean(): {x.mean():.4f}")


        x = rearrange(x, '(b t) c h w -> b c t h w', t=t)

        if self.resample_mode == 'downsample3d':
            if feat_cache is not None:
                idx = feat_idx[0]
                if feat_cache[idx] is None:
                    feat_cache[idx] = x.clone()
                    feat_idx[0] += 1
                else:
                    # 先因果缓存，再gather，因为这个因果缓存要缓存整张图，而不是稀疏的部分
                    cache_x = x[:, :, -1:, :, :].clone()

                    # print(f"Before gather3d: x.mean(): {x.mean():.4f}")
                    x = self.gather3d(x)
                    # print(f"After gather3d: x.mean(): {x.mean():.4f}")

                    cache = feat_cache[idx][:, :, -1:, :, :]
                    # print(f"Before gather3d: cache.mean(): {cache.mean():.4f}")
                    cache = self.gather3d(cache, is_cache_gather=True)
                    # print(f"After gather3d: cache.mean(): {cache.mean():.4f}")
                    # x = self.time_conv(
                    #     torch.cat([feat_cache[idx][:, :, -1:, :, :], x], 2))
                    x = self.time_conv(torch.cat([cache, x], 2))
                    # print(f"After time_conv: x.mean(): {x.mean():.4f}")

                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                    x = self.scatter3d(x)
                    # print(f"After scatter3d: x.mean(): {x.mean():.4f}")
        return x

    def forward(self, x, feat_cache=None, feat_idx=[0], is_first_frame=False):
        if is_first_frame:
            return self.first_forward(x, feat_cache, feat_idx)
        else:
            return self.sparse_forward(x, feat_cache, feat_idx)



cnt = 0
class ResidualBlock(SIGEModule3d):
    def __init__(self, in_dim, out_dim, dropout=0.0, main_block_size=6, shortcut_block_size=4):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        # 各个模块得分开写
        self.norm1 = RMS_norm(in_dim, images=False)
        self.nonlinearity = nn.SiLU()
        self.conv1 = SIGECausalConv3d(in_dim, out_dim, 3, padding=1)
        self.norm2 = RMS_norm(out_dim, images=False)
        self.conv2 = SIGECausalConv3d(out_dim, out_dim, 3, padding=1)

        self.main_gather = Gather3d(
            self.conv1, main_block_size, activation_name="silu", rms_norm=self.norm1)
        self.scatter_gather = ScatterGather3d(
            self.main_gather, activation_name="silu", rms_norm=self.norm2)
        # self.scatter1 = Scatter3d(self.main_gather)
        # self.gather2 = Gather3d(self.conv2, main_block_size, activation_name="silu", rms_norm=self.norm2)

        if self.in_dim != self.out_dim:
            # shortcut是1×1×1的卷积，不需要看过去帧，也就不需要类似于WAN的cache_pad
            self.shortcut = SIGECausalConv3d(
                in_dim, out_dim, kernel_size=1, stride=1, padding=0)
            self.shortcut_gather = Gather3d(self.shortcut, shortcut_block_size)
            self.scatter = ScatterWithBlockResidual3d(
                self.main_gather, self.shortcut_gather)
        else:
            self.scatter = Scatter3d(self.main_gather)

        # 兼容wan_vae在conv之前的cache
        self.scatter_for_time1 = Scatter3d(self.main_gather)
        self.scatter_for_time2 = Scatter3d(self.main_gather)

    def first_forward(self, x, feat_cache=None, feat_idx=[0]):
        self.spatial_res = (int(x.size(3)), int(x.size(4)))
        h = x
        if self.in_dim != self.out_dim:
            h = self.shortcut(h)

        x = self.norm1(x)
        x = self.nonlinearity(x)

        cache_x = x[:, :, -CACHE_T:, :, :].clone()

        # 对conv特殊处理
        idx = feat_idx[0]
        if cache_x.shape[2] < CACHE_T and feat_cache[idx] is not None:
            # cache last frame of last two chunk
            cache_x = torch.cat([
                feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(
                    cache_x.device), cache_x
            ],
                dim=2)

        x = self.conv1(x, feat_cache[idx])
        feat_cache[idx] = cache_x
        feat_idx[0] += 1

        x = self.norm2(x)
        x = self.nonlinearity(x)

        cache_x = x[:, :, -CACHE_T:, :, :].clone()

        idx = feat_idx[0]
        if cache_x.shape[2] < CACHE_T and feat_cache[idx] is not None:
            # cache last frame of last two chunk
            cache_x = torch.cat([
                feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(
                    cache_x.device), cache_x
            ],
                dim=2)

        x = self.conv2(x, feat_cache[idx])
        feat_cache[idx] = cache_x
        feat_idx[0] += 1

        return x + h

    def sparse_forward(self, x, feat_cache=None, feat_idx=[0]):
        self.spatial_res = (int(x.size(3)), int(x.size(4)))
        # 注意：Gather3d / ScatterGather3d 在 mode=="full" 时是 identity（只记录分辨率/缓存），
        # 不会执行 RMSNorm/激活融合逻辑；因此 full 模式下需要走“dense 计算 + 写 baseline cache”的路径，
        # 否则输出和 cache（feat_cache / scatter original_outputs）都会错，后续 sparse 也会基于错误 baseline。
        if self.mode in ["full", "nocache"]:
            h = x
            if self.in_dim != self.out_dim:
                h = self.shortcut_gather(h)
                h = self.shortcut(h)

            x = self.norm1(x)
            x = self.nonlinearity(x)

            # 记录 input_res，供后续 set_masks 使用
            x = self.main_gather(x)
            cache_x = self.scatter_for_time1(x)[:, :, -CACHE_T:, :, :].clone()

            idx = feat_idx[0]
            if cache_x.shape[2] < CACHE_T and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                )
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1

            x = self.scatter_gather(x)
            # x = self.scatter1(x)
            # x = self.gather2(x)

            x = self.norm2(x)
            x = self.nonlinearity(x)

            cache_x = self.scatter_for_time2(x)[:, :, -CACHE_T:, :, :].clone()

            idx = feat_idx[0]
            if cache_x.shape[2] < CACHE_T and feat_cache[idx] is not None:
                cache_x = torch.cat(
                    [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
                )
            x = self.conv2(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1

            x = self.scatter(x, h)

            return x

        global cnt
        h = x
        if self.in_dim != self.out_dim:
            h = self.shortcut_gather(x)
            h = self.shortcut(h)

        # print(f"{cnt}: Enter: {x.mean():.4f}")
        cnt += 1
        # gather自带rms_norm, 激活函数silu
        x = self.main_gather(x)
        # print(f"{cnt}: After Gather: {x.mean():.4f}")
        cnt += 1

        cache_x = self.scatter_for_time1(x)[:, :, -CACHE_T:, :, :].clone()

        # 对conv特殊处理
        idx = feat_idx[0]
        if cache_x.shape[2] < CACHE_T and feat_cache[idx] is not None:
            # cache last frame of last two chunk
            cache_x = torch.cat(
                [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
            )

        # print(f"{cnt}: Before Gather Cache: {feat_cache[idx].mean():.4f}")
        # 这个gather不需要norm和激活，只是简单的gather即可
        cache = self.main_gather(feat_cache[idx], is_cache_gather=True)
        # print(f"{cnt}: After Gather Cache: {cache.mean():.4f}")
        x = self.conv1(x, cache)
        # print(f"{cnt}: After Conv1: {x.mean():.4f}")
        cnt += 1

        feat_cache[idx] = cache_x
        feat_idx[0] += 1

        # gather自带激活函数silu
        x = self.scatter_gather(x)
        # print(f"{cnt}: After Scatter Gather: {x.mean():.4f}")
        cnt += 1   
        # x = self.scatter1(x)
        # if not x.is_contiguous():
        # pass
        # x = self.gather2(x, test_gather3d=True)

        cache_x = self.scatter_for_time2(x)[:, :, -CACHE_T:, :, :].clone()

        idx = feat_idx[0]
        if cache_x.shape[2] < CACHE_T and feat_cache[idx] is not None:
            # cache last frame of last two chunk
            cache_x = torch.cat(
                [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2
            )

        # print(f"{cnt}: Before Gather Cache: {feat_cache[idx].mean():.4f}")
        # 这个gather不需要norm和激活，只是简单的gather即可
        cache = self.main_gather(feat_cache[idx], is_cache_gather=True)
        # print(f"{cnt}: After Gather Cache: {cache.mean():.4f}")

        x = self.conv2(x, cache)
        # print(f"{cnt}: After Conv2: {x.mean():.4f}")

        cnt += 1
        feat_cache[idx] = cache_x
        feat_idx[0] += 1

        # no sparse: x:[1, 128, 512, 1024], self.scatter = Scatter3d
        # sparse: x:[405, 256, 4, 4]), self.scatter = ScatterWithBlockResidual3d
        x = self.scatter(x, h)
        # print(f"{cnt}: After Scatter: {x.mean():.4f}")
        cnt += 1
        return x

    def forward(self, x, feat_cache=None, feat_idx=[0], is_first_frame=False):
        if is_first_frame:
            return self.first_forward(x, feat_cache, feat_idx)
        else:
            return self.sparse_forward(x, feat_cache, feat_idx)


class AttentionBlock(nn.Module):
    """
    Causal self-attention with a single head.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        # layers
        self.norm = RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

        # zero out the last layer params
        nn.init.zeros_(self.proj.weight)

    def forward(self, x):
        identity = x
        b, c, t, h, w = x.size()
        x = rearrange(x, 'b c t h w -> (b t) c h w')
        x = self.norm(x)
        # compute query, key, value
        q, k, v = self.to_qkv(x).reshape(b * t, 1, c * 3,
                                         -1).permute(0, 1, 3,
                                                     2).contiguous().chunk(
                                                         3, dim=-1)

        # apply attention
        x = F.scaled_dot_product_attention(
            q,
            k,
            v,
        )
        x = x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w)

        # output
        x = self.proj(x)
        x = rearrange(x, '(b t) c h w-> b c t h w', t=t)
        return x + identity


class Encoder3d(SIGEModel3d):
    def __init__(self,
                 dim=128,
                 z_dim=4,
                 dim_mult=[1, 2, 4, 4],
                 num_res_blocks=2,
                 attn_scales=[],
                 temperal_downsample=[True, True, False],
                 dropout=0.0,
                 resample_block_size=4,
                 residual_main_block_size=4,
                 residual_shortcut_block_size=2):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample

        # dimensions
        dims = [dim * u for u in [1] + dim_mult]
        scale = 1.0

        # 不进行稀疏计算
        # CausalConv3d(3, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1))
        self.conv1 = CausalConv3d(3, dims[0], 3, padding=1)

        # downsample blocks
        downsamples = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            # residual (+attention) blocks
            for _ in range(num_res_blocks):
                downsamples.append(
                    ResidualBlock(
                        in_dim,
                        out_dim,
                        dropout,
                        main_block_size=residual_main_block_size,
                        shortcut_block_size=residual_shortcut_block_size,
                    )
                )
                if scale in attn_scales:
                    downsamples.append(AttentionBlock(out_dim))
                in_dim = out_dim

            # downsample block
            if i != len(dim_mult) - 1:
                mode = 'downsample3d' if temperal_downsample[i] else 'downsample2d'
                downsamples.append(
                    Resample(out_dim, resample_mode=mode, block_size=resample_block_size)
                )
                scale /= 2.0
        self.downsamples = nn.Sequential(*downsamples)

        # middle blocks
        self.middle = nn.Sequential(
            ResidualBlock(
                out_dim,
                out_dim,
                dropout,
                main_block_size=residual_main_block_size,
                shortcut_block_size=residual_shortcut_block_size,
            ),
            AttentionBlock(out_dim),
            ResidualBlock(
                out_dim,
                out_dim,
                dropout,
                main_block_size=residual_main_block_size,
                shortcut_block_size=residual_shortcut_block_size,
            ),
        )

        # output blocks
        self.head = nn.Sequential(
            RMS_norm(out_dim, images=False), nn.SiLU(),
            # 不进行稀疏计算
            CausalConv3d(out_dim, z_dim, 3, padding=1))

    def forward(self, x, feat_cache=None, feat_idx=[0], is_first_frame=False):
        # 针对conv1的, 不进行稀疏计算
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < CACHE_T and feat_cache[idx] is not None:
                # cache last frame of last two chunk
                cache_x = torch.cat([
                    feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(
                        cache_x.device), cache_x
                ],
                    dim=2)
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        # downsamples
        for layer in self.downsamples:
            if feat_cache is not None:
                # if isinstance(layer, Resample):
                    # print("Resample forward")
                x = layer(x, feat_cache, feat_idx, is_first_frame)
            else:
                x = layer(x)

        # print("*" * 40)
        # print("Enter middle blocks")
        # middle
        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx, is_first_frame)
            else:
                # transformers
                # torch.cuda.synchronize()
                # start = torch.cuda.Event(enable_timing=True)
                # end   = torch.cuda.Event(enable_timing=True)
                # start.record()

                x = layer(x)

                # end.record()
                # torch.cuda.synchronize()
                # print(f"encoder transformers: {start.elapsed_time(end):.2f} ms")   # ms

        # head
        # 针对head中的conv, 不进行稀疏计算
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < CACHE_T and feat_cache[idx] is not None:
                    # cache last frame of last two chunk
                    cache_x = torch.cat([
                        feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(
                            cache_x.device), cache_x
                    ],
                        dim=2)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x
