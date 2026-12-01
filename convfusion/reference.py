"""Exact execution of the original multi-branch network (CPU oracle path).

This is the semantics anchor: every fusion candidate and every routed artifact
is checked against :func:`execute_reference`.  It implements, without any
fusion:

* per-branch input affine (frozen or per-request statistics);
* edge extension (``zero`` / ``reflect`` / ``bias-zero``);
* cross-correlation with the branch's stride/dilation/groups/padding;
* optional post-convolution bias;
* ROI half-open output masking (ROI outside -> branch contributes exactly 0);
* the identity residual as a channel-wise copy.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .audit import TileRecord, WeightUse
from .errors import Code, StatsError
from .numeric import apply_affine, cross_correlate, cross_correlate_direct
from .spec import BranchSpec, LayerSpec, Roi, StatsBlock


@dataclass
class BranchConvResult:
    y: np.ndarray
    tiles: list[TileRecord] = field(default_factory=list)
    weight_uses: list[WeightUse] = field(default_factory=list)


ConvExecutor = Callable[[BranchSpec, np.ndarray, StatsBlock | None], BranchConvResult]


def coerce_stats(stats: StatsBlock | np.ndarray | str | None,
                 layer: LayerSpec) -> StatsBlock | None:
    """Resolve a request stats argument to a :class:`StatsBlock`."""
    if stats is None:
        return layer.frozen_stats()
    if isinstance(stats, StatsBlock):
        if stats.channels != layer.channels:
            raise StatsError(
                f"request stats has {stats.channels} channels, layer expects {layer.channels}",
                details={"code": Code.STATS_LAYOUT.value})
        return stats
    if isinstance(stats, str):
        if stats not in layer.stats:
            raise StatsError(f"unknown stats block {stats!r}; have {list(layer.stats)}",
                             details={"code": Code.STATS_MISSING.value})
        return layer.stats[stats]
    arr = np.asarray(stats, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != (layer.channels, 4):
        raise StatsError(
            f"request stats must have shape [{layer.channels}, 4], got {arr.shape}",
            details={"code": Code.STATS_LAYOUT.value})
    return StatsBlock(name="request-stats", values=arr, eps=layer.eps)


def resolve_branch_stats(branch: BranchSpec, layer: LayerSpec,
                         request_stats: StatsBlock | None) -> StatsBlock | None:
    """Pick the statistics block used by one affine branch."""
    ref = branch.geometry.input_affine
    if ref is None:
        return None
    if request_stats is not None:
        return request_stats
    block = layer.stats.get(ref)
    if block is None:
        raise StatsError(
            f"branch {branch.name!r} references missing stats {ref!r}",
            details={"code": Code.STATS_MISSING.value})
    if not layer.stats_frozen and layer.frozen_stats() is None:
        raise StatsError(
            f"normalization feeding branch {branch.name!r} is unfrozen and no per-request "
            f"statistics were supplied; a constant affine must not be invented",
            details={"code": Code.STATS_NOT_FROZEN.value, "branch": branch.name,
                     "stats_ref": ref})
    return block


def mask_roi(y: np.ndarray, roi: Roi | None) -> np.ndarray:
    """Zero the branch output outside its half-open output ROI."""
    if roi is None:
        return y
    out = np.zeros_like(y)
    ys, xs = roi.slices()
    # NumPy slicing clamps out-of-grid ranges; record nothing special here.
    out[..., ys, xs] = y[..., ys, xs]
    return out


def apply_branch_affine(branch: BranchSpec, x: np.ndarray,
                        stats: StatsBlock | None) -> np.ndarray:
    """Apply the branch's declared input affine (if any) to the valid frame."""
    if stats is not None and branch.geometry.input_affine is not None:
        scale, shift = stats.affine()
        return apply_affine(x, scale, shift)
    return np.asarray(x, dtype=np.float64)


def _whole_tensor_executor(engine: str = "vectorized") -> ConvExecutor:
    def run(branch: BranchSpec, x: np.ndarray, stats: StatsBlock | None) -> BranchConvResult:
        x_work = apply_branch_affine(branch, x, stats)
        kwargs = dict(stride=branch.stride, dilation=branch.geometry.dilation,
                      padding=branch.geometry.padding, edge_mode=branch.edge_mode,
                      bias=branch.bias)
        if engine == "direct":
            y = cross_correlate_direct(x_work, branch.weights, branch.groups, **kwargs)
        else:
            y = cross_correlate(x_work, branch.weights, branch.groups, **kwargs)
        n, oc, oh, ow = y.shape
        use = WeightUse(step=branch.name, weight_name=branch.weight_name,
                        shape=list(branch.weights.shape), groups=branch.groups,
                        role=branch.role, positions=int(n * oh * ow),
                        bytes_fp32=branch.weight_bytes(4))
        return BranchConvResult(y=y, weight_uses=[use])

    return run


@dataclass
class ReferenceResult:
    output: np.ndarray
    branch_outputs: dict[str, np.ndarray]
    raw_outputs: dict[str, np.ndarray]
    roi_map: dict[str, Roi | None]
    effective_slices: dict[str, tuple[tuple[int, int], tuple[int, int]] | None]
    stats_name: str | None
    stats_fingerprint: str | None
    weight_uses: list[WeightUse]
    tiles: list[TileRecord]

    def branch(self, name: str) -> np.ndarray:
        return self.branch_outputs[name]


def execute_reference(layer: LayerSpec, x: np.ndarray, *,
                      stats: StatsBlock | np.ndarray | str | None = None,
                      roi_map: dict[str, Roi | None] | None = None,
                      roi_profile: str | None = None,
                      engine: str = "vectorized",
                      conv_executor: ConvExecutor | None = None
                      ) -> ReferenceResult:
    """Run every original branch exactly and sum their ROI-masked outputs."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 4:
        raise ValueError(f"input must be NCHW, got {x.shape}")
    if x.shape[1] != layer.channels:
        from .errors import ArtifactInvalidError, Issue
        raise ArtifactInvalidError([Issue(
            Code.CHANNEL_COUNT_MISMATCH.value, "runtime",
            f"input has {x.shape[1]} channels, artifact/layer expects {layer.channels}",
            {"input_shape": list(x.shape)})])

    request_stats = coerce_stats(stats, layer)
    effective_roi = roi_map if roi_map is not None else layer.roi_map(roi_profile)
    executor = conv_executor or _whole_tensor_executor(engine)

    masked: dict[str, np.ndarray] = {}
    raw: dict[str, np.ndarray] = {}
    slices: dict[str, tuple[tuple[int, int], tuple[int, int]] | None] = {}
    uses: list[WeightUse] = []
    tiles: list[TileRecord] = []
    common_shape: tuple[int, ...] | None = None

    for branch in layer.branches:
        roi = effective_roi.get(branch.name)
        stats_block = resolve_branch_stats(branch, layer, request_stats)
        if branch.role == "identity":
            y_raw = x.copy()
            use = WeightUse(step=branch.name, weight_name=None, shape=[],
                            groups=branch.groups, role="identity",
                            positions=int(x.shape[0] * x.shape[-2] * x.shape[-1]))
            uses.append(use)
        else:
            result = executor(branch, x, stats_block)
            y_raw = result.y
            uses.extend(result.weight_uses)
            tiles.extend(result.tiles)

        if common_shape is None:
            common_shape = y_raw.shape
        elif y_raw.shape != common_shape:
            raise _grid_mismatch(branch.name, y_raw.shape, common_shape)

        y_masked = mask_roi(y_raw, roi)
        masked[branch.name] = y_masked
        raw[branch.name] = y_raw
        if roi is not None:
            slices[branch.name] = (
                (max(0, roi.y0), min(y_raw.shape[-2], roi.y1)),
                (max(0, roi.x0), min(y_raw.shape[-1], roi.x1)))
        else:
            slices[branch.name] = None

    output = np.zeros_like(next(iter(masked.values())))
    for y in masked.values():
        output = output + y
    stats_fp = request_stats.fingerprint() if request_stats is not None else None
    stats_name = request_stats.name if request_stats is not None else None
    return ReferenceResult(output=output, branch_outputs=masked, raw_outputs=raw,
                           roi_map=effective_roi, effective_slices=slices,
                           stats_name=stats_name, stats_fingerprint=stats_fp,
                           weight_uses=uses, tiles=tiles)


def _grid_mismatch(name: str, shape: tuple[int, ...], common: tuple[int, ...]):
    from .errors import GeometryError
    return GeometryError(
        f"branch {name!r} output shape {shape} disagrees with common grid {common}; "
        f"the multi-branch sum needs one output coordinate system",
        details={"code": Code.OUTPUT_GRID_MISMATCH.value, "branch": name,
                 "branch_shape": list(shape), "common_shape": list(common)})
