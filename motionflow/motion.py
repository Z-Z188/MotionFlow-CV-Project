"""Motion estimation, relative motion scoring and fixed-ratio selection."""
from math import ceil

import torch
from torch.nn import functional as F


@torch.no_grad()
def chunk_flow(estimator, previous: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    """Return backward (dx,dy) in pixels as [B,2,H,W] for use by the cache."""
    if any(x.ndim != 5 or x.shape[1] != 3 or x.shape[2] == 0 for x in (previous, current)):
        raise ValueError("Expected nonempty RGB chunks [B,3,T,H,W]")
    ref, cur = previous[:, :, -1], current[:, :, -1]
    if ref.shape != cur.shape:
        raise ValueError("The two chunks must have the same batch and spatial size")
    _, backward = estimator.compute_flow_from_tensors(ref, cur, stage="lookahead")
    if backward.shape != (ref.shape[0], 2, *ref.shape[-2:]):
        raise ValueError("Expected [B,2,H,W] displacement from the estimator")
    return backward


def motion_score(flow: torch.Tensor, *, foreground=None, previous=None, eta=0.0):
    """Subtract global motion, apply the foreground prior, then smooth in time."""
    if flow.ndim != 4 or flow.shape[1] != 2 or not 0 <= eta <= 1:
        raise ValueError("Expected flow [B,2,H,W] and eta in [0,1]")
    flow = flow.float()
    score = torch.linalg.vector_norm(flow - flow.mean((-2, -1), keepdim=True), dim=1)
    if foreground is not None:
        if foreground.shape != score.shape:
            raise ValueError("Expected a foreground mask [B,H,W]")
        score = score * foreground
    if previous is None:
        return score
    if previous.shape != score.shape:
        raise ValueError("Expected previous score [B,H,W]")
    return torch.lerp(score, previous, eta)


def recompute_mask(score: torch.Tensor, size: tuple[int, int], ratio: float):
    """Choose exactly ceil(ratio*H*W) positions independently for each sample."""
    if score.ndim != 3 or not 0 <= ratio <= 1 or len(size) != 2 or min(size) <= 0:
        raise ValueError("Expected [B,H,W], positive target size and ratio in [0,1]")
    down = F.interpolate(score[:, None].float(), size=size, mode="area").flatten(1)
    indices = down.topk(ceil(ratio * down.shape[1]), sorted=False).indices
    mask = torch.zeros_like(down, dtype=torch.bool).scatter_(1, indices, True)
    return mask.reshape(score.shape[0], *size)
