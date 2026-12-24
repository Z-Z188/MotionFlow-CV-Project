# MotionFlow 运行与测试

## 运行 CPU 测试

在项目根目录运行以下命令。建议使用 Python 3.11 或以上版本。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
```

测试使用合成张量和随机初始化的小型编码器，无需下载模型。实际验证环境使用 PyTorch 2.16.0、einops 0.8.2 和 NumPy 2.5.5。报告中的 RTX 4090 帧率和视频质量指标来自原系统实验。课程版仅验证核心计算，不包含完整训练、生成管线或预训练权重。

## 从运动场到缓存写回

以下例子在 4×4 的特征图上选择 4 个位置，更新后保留其余 12 个位置的历史特征。示例用加一代替模型前向，便于检查写回位置。

```python
import torch
from motionflow.motion import motion_score, recompute_mask
from motionflow.dit import pack_tokens
from utils.vae_utils.flow_cache_utils import forward_warp_cache_4d

flow = torch.zeros(1, 2, 8, 8)
flow[:, 0, :4, :4] = 2
mask = recompute_mask(motion_score(flow), (4, 4), ratio=0.25)
old = torch.arange(16.).reshape(1, 1, 4, 4)
warped = forward_warp_cache_4d(old, flow).flatten(2).transpose(1, 2)
tokens = torch.ones(1, 16, 1)
packed = pack_tokens(tokens, mask.flatten(1))
out = packed.restore(packed.values + 1, warped)
assert packed.cu_seqlens.tolist() == [0, 4]
assert torch.equal(out[~mask.flatten(1)], warped[~mask.flatten(1)])
print(out.reshape(4, 4))
```

| 实现 | 输入与输出 | 测试 |
| --- | --- | --- |
| [运动选点](motionflow/motion.py) | 两块 RGB 视频末帧得到反向位移，再生成各层重算掩码 | 末帧顺序、全局平移、平滑、取整 |
| [缓存对齐](utils/vae_utils/flow_cache_utils.py) | 当前像素在历史特征的采样坐标为 (x + dx, y + dy)，分辨率变化时同步缩放位移 | 零运动、独立平移、边界填零 |
| [稀疏编码器](motionflow/encoder.py) 与 [块算子](deps/sige3d) | 先完整编码并保留上下文，再按活动块聚集与写回 | 块往返、掩码膨胀、编码器模式切换 |
| [DiT](motionflow/dit.py) | 保留原始位置和累计序列长度，按样本隔离注意力并恢复空间布局 | 混合批次、不同序列长度、空序列、写回 |

## 外部依赖与验证范围

- 实际视频运动估计还需安装 `opencv-python`，并向 `utils.x265_native.X265NativeWrapper(device="cpu", lib_path=...)` 提供与原项目匹配的定制动态库。常规 x265 缺少此接口。调用 `chunk_flow(estimator, previous, current)` 时传入范围为 [−1, 1] 的 RGB 视频块，维度依次为批次、通道、时间、高、宽。单元测试用模拟对象验证调用顺序和位移方向，未加载动态库。
- 块算子默认使用 PyTorch。CUDA 路径需要兼容的 NVIDIA GPU、PyTorch、CUDA 工具链和 Ninja，设置 `SIGE3D_KERNEL_BACKEND=cuda` 后在 CUDA 张量上按需编译。部分算子编译失败时会回退到 PyTorch。本次只实测了 CPU 路径。
