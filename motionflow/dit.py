"""Pack mixed-length DiT sequences and restore outputs over a warped cache."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class PackedTokens:
    values: torch.Tensor
    batch: torch.Tensor
    positions: torch.Tensor
    cu_seqlens: torch.Tensor
    layout: tuple[int, int]

    def restore(self, updates: torch.Tensor, warped: torch.Tensor) -> torch.Tensor:
        """Scatter fresh outputs once. Unselected tokens retain the warped values."""
        if warped.ndim != 3 or warped.shape[:2] != self.layout:
            raise ValueError("Cache must match the original [B,L] layout")
        if updates.shape != (self.values.shape[0], warped.shape[-1]):
            raise ValueError("Expected one output vector per selected token")
        result = warped.clone()
        result[self.batch, self.positions] = updates
        return result


def pack_tokens(x: torch.Tensor, keep: torch.Tensor, *, sparse_bs: int | None = None):
    """Pack selected tokens in spatial order, keeping trailing dense samples intact."""
    if x.ndim != 3 or keep.shape != x.shape[:2] or keep.dtype != torch.bool:
        raise ValueError("Expected [B,L,C] tokens and a boolean [B,L] mask")
    b, length, _ = x.shape
    if sparse_bs is not None:
        if not 0 <= sparse_bs <= b:
            raise ValueError("sparse_bs must be between 0 and the batch size")
        keep = keep.clone()
        keep[sparse_bs:] = True
    batch, positions = keep.nonzero(as_tuple=True)
    boundaries = F.pad(keep.sum(1).cumsum(0, dtype=torch.int32), (1, 0))
    return PackedTokens(x[batch, positions], batch, positions, boundaries, (b, length))


def reference_attention(packed: PackedTokens, q, k, v):
    """Self-attention reference for [N,heads,dim] tensors, without cross-sample mixing."""
    if q.shape != k.shape or q.shape != v.shape or q.ndim != 3 or len(q) != len(packed.values):
        raise ValueError("Expected matching packed Q/K/V tensors [N,heads,dim]")
    offsets = packed.cu_seqlens.tolist()
    pieces = []
    for start, end in zip(offsets, offsets[1:]):
        if end > start:
            tensors = (t[start:end].transpose(0, 1) for t in (q, k, v))
            pieces.append(F.scaled_dot_product_attention(*tensors).transpose(0, 1))
    return torch.cat(pieces) if pieces else v.clone()
