from __future__ import annotations

import atexit
import os
import sys
import threading
from collections import Counter

import torch
import torch.nn.functional as F


_FLOW_CACHE_SHAPE_CALL_COUNTS: Counter[tuple[int, ...]] = Counter()
_FLOW_CACHE_SHAPE_UNIQUE_SLOT_COUNTS: Counter[tuple[int, ...]] = Counter()
_FLOW_CACHE_SLOT_TO_SHAPE: dict[tuple[int, str], tuple[int, ...]] = {}
_FLOW_CACHE_STATS_LOCK = threading.Lock()


def _env_truthy(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _infer_owner_slot_name(owner: object, cache: torch.Tensor) -> str | None:
    owner_dict = getattr(owner, "__dict__", None)
    if not isinstance(owner_dict, dict):
        return None
    for name, value in owner_dict.items():
        if value is cache:
            return str(name)
    return None


def _record_flow_cache_shape(cache: torch.Tensor, *, owner: object | None = None) -> None:
    shape = tuple(int(s) for s in cache.shape)
    with _FLOW_CACHE_STATS_LOCK:
        _FLOW_CACHE_SHAPE_CALL_COUNTS[shape] += 1

        if owner is None:
            return
        slot_name = _infer_owner_slot_name(owner, cache)
        if slot_name is None:
            return

        slot_key = (id(owner), slot_name)
        prev_shape = _FLOW_CACHE_SLOT_TO_SHAPE.get(slot_key)
        if prev_shape == shape:
            return

        if prev_shape is not None:
            _FLOW_CACHE_SHAPE_UNIQUE_SLOT_COUNTS[prev_shape] -= 1
            if _FLOW_CACHE_SHAPE_UNIQUE_SLOT_COUNTS[prev_shape] <= 0:
                del _FLOW_CACHE_SHAPE_UNIQUE_SLOT_COUNTS[prev_shape]

        _FLOW_CACHE_SLOT_TO_SHAPE[slot_key] = shape
        _FLOW_CACHE_SHAPE_UNIQUE_SLOT_COUNTS[shape] += 1


def get_flow_cache_shape_counts(*, unique_slots: bool = True) -> dict[tuple[int, ...], int]:
    """
    Return cache shape counts recorded in this process.

    - unique_slots=True: count unique cache "slots" (e.g. module.original_outputs),
      which approximates "how many caches of each shape exist".
    - unique_slots=False: count how many times each shape was passed into the warp fns.
    """
    with _FLOW_CACHE_STATS_LOCK:
        src = _FLOW_CACHE_SHAPE_UNIQUE_SLOT_COUNTS if unique_slots else _FLOW_CACHE_SHAPE_CALL_COUNTS
        return dict(src)


def reset_flow_cache_shape_counts() -> None:
    with _FLOW_CACHE_STATS_LOCK:
        _FLOW_CACHE_SHAPE_CALL_COUNTS.clear()
        _FLOW_CACHE_SHAPE_UNIQUE_SLOT_COUNTS.clear()
        _FLOW_CACHE_SLOT_TO_SHAPE.clear()


def print_flow_cache_shape_stats(*, unique_slots: bool = True, file=None) -> None:
    if file is None:
        file = sys.stderr
    counts = get_flow_cache_shape_counts(unique_slots=unique_slots)
    if not counts:
        print("[flow_cache_utils] no cache shapes recorded", file=file)
        return
    title = "unique cache slots by shape" if unique_slots else "warp calls by shape"
    print(f"[flow_cache_utils] {title}:", file=file)
    for shape, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {shape}: {count}", file=file)


if _env_truthy(os.getenv("FLOW_CACHE_SHAPE_STATS")):
    atexit.register(print_flow_cache_shape_stats)
    # atexit.register(lambda: print_flow_cache_shape_stats(unique_slots=False))



def _as_flow_hw2(flow: torch.Tensor) -> torch.Tensor:
    """Accept (H,W,2), (2,H,W), (1,2,H,W) and return contiguous (H,W,2)."""
    if flow.dim() == 4:
        if int(flow.size(0)) != 1 or int(flow.size(1)) != 2:
            raise ValueError(f"Unsupported flow shape: {tuple(flow.shape)} (expected (1,2,H,W))")
        return flow[0].permute(1, 2, 0).contiguous()

    if flow.dim() == 3 and int(flow.size(-1)) == 2:
        return flow.contiguous()

    if flow.dim() == 3 and int(flow.size(0)) == 2:
        return flow.permute(1, 2, 0).contiguous()

    raise ValueError(f"Unsupported flow shape: {tuple(flow.shape)} (expected (H,W,2) or (2,H,W))")

def normalize_flow(flow: torch.Tensor, h: int, w: int, *, device: torch.device) -> torch.Tensor:
    """
    Normalize flow to shape (H, W, 2) on `device`.

    If input resolution differs from (h,w), bilinearly resize and scale the
    displacement so it stays in pixel units at the target resolution.
    """
    if not torch.is_tensor(flow):
        flow = torch.as_tensor(flow)

    flow = _as_flow_hw2(flow).to(device=device, dtype=torch.float32)

    h0, w0 = int(flow.size(0)), int(flow.size(1))
    if (h0, w0) == (h, w):
        return flow

    flow_chw = flow.permute(2, 0, 1).unsqueeze(0)  # (1,2,H,W)
    flow_rs = F.interpolate(flow_chw, size=(h, w), mode="bilinear", align_corners=False)

    # Keep displacement in pixel units after resizing.
    #
    # Intuition: if a 480p image moves +10px, then at 240p it should be +5px.
    # So we scale by the resolution ratio (target / source).
    flow_rs[:, 0].mul_(float(w) / float(max(w0, 1)))
    flow_rs[:, 1].mul_(float(h) / float(max(h0, 1)))

    return flow_rs[0].permute(1, 2, 0).contiguous()


def _warp(cache: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Sample the previous chunk at (x+dx, y+dy), in pixel units."""
    b, h, w = cache.shape[0], *cache.shape[-2:]
    if _env_truthy(os.getenv("FLOW_CACHE_SHAPE_STATS")):
        _record_flow_cache_shape(cache, owner=sys._getframe(2).f_locals.get("self"))
    if flow.ndim == 4 and flow.shape[0] != 1:
        if flow.shape[:2] != (b, 2):
            raise ValueError("Expected one shared flow or one [2,H,W] field per sample")
        offsets = torch.stack([normalize_flow(f[None], h, w, device=cache.device) for f in flow])
    else:
        offsets = normalize_flow(flow, h, w, device=cache.device).expand(b, h, w, 2)
    y, x = torch.meshgrid(torch.arange(h, device=cache.device),
                          torch.arange(w, device=cache.device), indexing="ij")
    # With align_corners=False, pixel centers sit half a pixel inside the edges.
    grid = torch.stack((2 * (x + offsets[..., 0] + 0.5) / w - 1,
                        2 * (y + offsets[..., 1] + 0.5) / h - 1), -1)
    warped = F.grid_sample(cache.reshape(b, -1, h, w).float(), grid,
                           mode="bilinear", padding_mode="zeros", align_corners=False)
    return warped.reshape_as(cache).to(cache.dtype)


def forward_warp_cache_5d(cache: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Use the same spatial displacement for every time slice in one chunk."""
    if cache.ndim != 5:
        raise ValueError("Expected [B,C,T,H,W]")
    return _warp(cache, flow)


def forward_warp_cache_4d(cache: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    if cache.ndim != 4:
        raise ValueError("Expected [B,C,H,W]")
    return _warp(cache, flow)
