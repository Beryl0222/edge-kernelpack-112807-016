"""Output tiling / chunking plans with honest workspace accounting.

The board may only accept a bounded scratch workspace (the capture fixture
carries ``preserved.scratch_bytes = 380``).  The planner splits the output
spatial grid into tiles and accounts, in target dtype bytes (float32), the
tile-local halo input buffer plus the output tile buffer for a blocked
cross-correlation kernel::

    span_y   = (tile_h - 1) * stride_y + dilation_y * (KH - 1) + 1
    span_x   = (tile_w - 1) * stride_x + dilation_x * (KW - 1) + 1
    scratch  = N_batch * C * span_y * span_x * itemsize      # halo
             + N_batch * OC * tile_h * tile_w * itemsize     # output tile

The CPU execution path additionally records the real float64 halo buffer size
so the audit can compare planned board workspace with the host temporaries.
Tiled results are assembled tile-by-tile and must equal the whole-tensor conv.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .audit import TileRecord, WeightUse
from .numeric import correlate_padded, edge_pad
from .reference import BranchConvResult, apply_branch_affine
from .spec import BranchSpec


@dataclass
class Tile:
    tile_id: str
    oy0: int
    oy1: int
    ox0: int
    ox1: int
    scratch_bytes: int
    span_y: int
    span_x: int

    @property
    def tile_h(self) -> int:
        return self.oy1 - self.oy0

    @property
    def tile_w(self) -> int:
        return self.ox1 - self.ox0

    def slice(self) -> tuple[slice, slice]:
        return slice(self.oy0, self.oy1), slice(self.ox0, self.ox1)


@dataclass
class TilePlan:
    step: str
    out_h: int
    out_w: int
    tile_h: int
    tile_w: int
    tiles: list[Tile]
    budget_bytes: int | None
    itemsize: int
    batch: int
    channels: int
    out_channels: int
    kernel: tuple[int, int]
    stride: tuple[int, int]
    dilation: tuple[int, int]
    feasible: bool = True
    min_scratch_bytes: int = 0

    @property
    def tile_count(self) -> int:
        return len(self.tiles)

    def max_scratch(self) -> int:
        return max((t.scratch_bytes for t in self.tiles), default=0)

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "output_grid": [self.out_h, self.out_w],
            "tile_size": [self.tile_h, self.tile_w],
            "tile_count": self.tile_count,
            "budget_bytes": self.budget_bytes,
            "itemsize": self.itemsize,
            "max_scratch_bytes": self.max_scratch(),
            "min_scratch_bytes": self.min_scratch_bytes,
            "feasible": self.feasible,
            "kernel": list(self.kernel),
            "stride": list(self.stride),
            "dilation": list(self.dilation),
            "tiles": [
                {"tile_id": t.tile_id, "out_slice": [t.oy0, t.oy1, t.ox0, t.ox1],
                 "tile_h": t.tile_h, "tile_w": t.tile_w,
                 "scratch_bytes": t.scratch_bytes, "span": [t.span_y, t.span_x]}
                for t in self.tiles],
        }


def tile_scratch_bytes(*, batch: int, channels: int, out_channels: int,
                       tile_h: int, tile_w: int, kh: int, kw: int,
                       stride: tuple[int, int], dilation: tuple[int, int],
                       itemsize: int) -> tuple[int, int]:
    """Return ``(scratch_bytes, span_y, span_x)`` for one tile block."""
    sy, sx = stride
    dy, dx = dilation
    span_y = (tile_h - 1) * sy + dy * (kh - 1) + 1
    span_x = (tile_w - 1) * sx + dx * (kw - 1) + 1
    halo = batch * channels * span_y * span_x * itemsize
    out = batch * out_channels * tile_h * tile_w * itemsize
    return int(halo + out), int(span_y), int(span_x)


def plan_tiles(step: str, *, out_h: int, out_w: int, channels: int,
               out_channels: int, kernel: tuple[int, int],
               stride: tuple[int, int] = (1, 1), dilation: tuple[int, int] = (1, 1),
               budget_bytes: int | None = None, itemsize: int = 4,
               batch: int = 1) -> TilePlan:
    """Choose the largest regular-ish tile block fitting the scratch budget.

    When ``budget_bytes is None`` a single tile covers the whole output grid.
    The chosen full tile size is searched over all block sizes; edge tiles are
    clipped and accounted with their real (smaller) dimensions.
    """
    kh, kw = kernel
    if budget_bytes is None:
        th, tw = out_h, out_w
    else:
        best: tuple[int, int, int] | None = None  # (area, -tiles, th*? )
        for th in range(1, out_h + 1):
            for tw in range(1, out_w + 1):
                scratch, _, _ = tile_scratch_bytes(
                    batch=batch, channels=channels, out_channels=out_channels,
                    tile_h=th, tile_w=tw, kh=kh, kw=kw, stride=stride,
                    dilation=dilation, itemsize=itemsize)
                if scratch <= budget_bytes:
                    n_tiles = ((out_h + th - 1) // th) * ((out_w + tw - 1) // tw)
                    area = th * tw
                    # prefer bigger tiles, then fewer tiles, then balanced dims
                    score = (area, -n_tiles, min(th, tw))
                    if best is None or score > best[:3]:
                        best = (area, -n_tiles, min(th, tw), th, tw)
        if best is None:
            min_scratch, _, _ = tile_scratch_bytes(
                batch=batch, channels=channels, out_channels=out_channels,
                tile_h=1, tile_w=1, kh=kh, kw=kw, stride=stride,
                dilation=dilation, itemsize=itemsize)
            return TilePlan(step=step, out_h=out_h, out_w=out_w, tile_h=1, tile_w=1,
                            tiles=[], budget_bytes=budget_bytes, itemsize=itemsize,
                            batch=batch, channels=channels, out_channels=out_channels,
                            kernel=kernel, stride=stride, dilation=dilation,
                            feasible=False, min_scratch_bytes=min_scratch)
        th, tw = best[3], best[4]

    tiles: list[Tile] = []
    tid = 0
    for oy0 in range(0, out_h, th):
        oy1 = min(oy0 + th, out_h)
        for ox0 in range(0, out_w, tw):
            ox1 = min(ox0 + tw, out_w)
            tid += 1
            scratch, sy_span, sx_span = tile_scratch_bytes(
                batch=batch, channels=channels, out_channels=out_channels,
                tile_h=oy1 - oy0, tile_w=ox1 - ox0, kh=kh, kw=kw,
                stride=stride, dilation=dilation, itemsize=itemsize)
            tiles.append(Tile(f"{step}-t{tid:03d}", oy0, oy1, ox0, ox1,
                              scratch, sy_span, sx_span))
    return TilePlan(step=step, out_h=out_h, out_w=out_w, tile_h=th, tile_w=tw,
                    tiles=tiles, budget_bytes=budget_bytes, itemsize=itemsize,
                    batch=batch, channels=channels, out_channels=out_channels,
                    kernel=kernel, stride=stride, dilation=dilation, feasible=True,
                    min_scratch_bytes=min(t.scratch_bytes for t in tiles))


def tile_conv(x: np.ndarray, weight: np.ndarray, groups: int, plan: TilePlan, *,
              stride: tuple[int, int], dilation: tuple[int, int],
              padding: tuple[int, int, int, int], edge_mode: str,
              bias: np.ndarray | None = None, step: str | None = None,
              weight_name: str | None = None) -> tuple[np.ndarray, list[TileRecord], list[WeightUse]]:
    """Execute one convolution step tile-by-tile and assemble the output."""
    x64 = np.asarray(x, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    n_batch, _, _, _ = x64.shape
    oc = w.shape[0]
    kh, kw = w.shape[2], w.shape[3]
    sy, sx = stride
    dy, dx = dilation
    xp_full = edge_pad(x64, padding, edge_mode)
    y = np.zeros((n_batch, oc, plan.out_h, plan.out_w), dtype=np.float64)
    records: list[TileRecord] = []
    uses: list[WeightUse] = []
    step_name = step or plan.step
    for t in plan.tiles:
        ay0 = t.oy0 * sy
        ay1 = (t.oy1 - 1) * sy + dy * (kh - 1) + 1
        ax0 = t.ox0 * sx
        ax1 = (t.ox1 - 1) * sx + dx * (kw - 1) + 1
        xp_tile = xp_full[:, :, ay0:ay1, ax0:ax1]
        yt = correlate_padded(xp_tile, w, groups, stride=stride, dilation=dilation,
                               bias=bias)
        if yt.shape[-2:] != (t.tile_h, t.tile_w):
            raise RuntimeError(
                f"tile {t.tile_id} produced {yt.shape[-2:]} != expected "
                f"{(t.tile_h, t.tile_w)}; tiling geometry mismatch")
        y[:, :, t.oy0:t.oy1, t.ox0:t.ox1] = yt
        record = TileRecord(
            step=step_name, tile_id=t.tile_id,
            out_slice=[t.oy0, t.oy1, t.ox0, t.ox1],
            tile_h=t.tile_h, tile_w=t.tile_w, scratch_bytes=t.scratch_bytes,
            halo_shape=list(xp_tile.shape), actual_halo_bytes=int(xp_tile.nbytes))
        records.append(record)
        uses.append(WeightUse(
            step=step_name, weight_name=weight_name, shape=list(w.shape),
            groups=groups, role="conv", tile_id=t.tile_id,
            tile_slice=[t.oy0, t.oy1, t.ox0, t.ox1],
            positions=int(n_batch * t.tile_h * t.tile_w),
            bytes_fp32=int(w.size * 4)))
    return y, records, uses


class TiledBranchExecutor:
    """Adapt :func:`tile_conv` to the :data:`reference.ConvExecutor` protocol."""

    def __init__(self, plans: dict[str, TilePlan]):
        self.plans = plans

    def __call__(self, branch: BranchSpec, x: np.ndarray,
                 stats) -> BranchConvResult:
        x_work = apply_branch_affine(branch, x, stats)
        plan = self.plans[branch.name]
        y, records, uses = tile_conv(
            x_work, branch.weights, branch.groups, plan,
            stride=branch.stride, dilation=branch.geometry.dilation,
            padding=branch.geometry.padding, edge_mode=branch.edge_mode,
            bias=branch.bias, step=branch.name, weight_name=branch.weight_name)
        return BranchConvResult(y=y, tiles=records, weight_uses=uses)
