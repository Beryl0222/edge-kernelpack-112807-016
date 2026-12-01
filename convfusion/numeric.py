"""Exact NumPy cross-correlation primitives.

The sample materials define convolutions in *cross-correlation* semantics with
kernel order ``(OC, IC_per_group, KH, KW)`` (no kernel flip).  Two independent
implementations are provided:

* :func:`cross_correlate` -- vectorized sliding-window / grouped einsum path
  used by preparation and CPU inference;
* :func:`cross_correlate_direct` -- explicit nested-loop oracle used by tests and
  independent validation.

Both run in float64 internally so fusion algebra (affine folding) is verifiable
to tight tolerance.  Board sizing still accounts for float32 storage via
``dtype_itemsize`` in the device planner.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .errors import Code, GeometryError

Array = np.ndarray


# ---------------------------------------------------------------------------
# Normalization affine
# ---------------------------------------------------------------------------

def bn_affine_params(stats: Array, eps: float = 1e-5) -> tuple[Array, Array]:
    """Frozen-BN inference affine from ``[C,4]`` (mean, var, slope, offset).

    ``x_aff = slope / sqrt(var + eps) * x + (offset - slope*mean/sqrt(...))``.
    """
    stats = np.asarray(stats, dtype=np.float64)
    if stats.ndim != 2 or stats.shape[1] != 4:
        raise GeometryError(
            f"stats must have layout [C,4] (mean,variance,slope,offset), got {stats.shape}",
            details={"code": Code.STATS_LAYOUT.value})
    mean, var, slope, offset = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3]
    root = np.sqrt(var + eps)
    scale = slope / root
    shift = offset - slope * mean / root
    return scale, shift


def apply_affine(x: Array, scale: Array, shift: Array) -> Array:
    """Apply a per-channel ``scale*x + shift`` affine to an NCHW tensor."""
    x64 = np.asarray(x, dtype=np.float64)
    s = np.asarray(scale, dtype=np.float64)[None, :, None, None]
    b = np.asarray(shift, dtype=np.float64)[None, :, None, None]
    return x64 * s + b


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def conv_output_size(h: int, w: int, kh: int, kw: int,
                     stride: tuple[int, int] = (1, 1),
                     dilation: tuple[int, int] = (1, 1),
                     padding: tuple[int, int, int, int] = (0, 0, 0, 0)
                     ) -> tuple[int, int]:
    sy, sx = int(stride[0]), int(stride[1])
    dy, dx = int(dilation[0]), int(dilation[1])
    pt, pb, pl, pr = (int(v) for v in padding)
    oh = (h + pt + pb - dy * (kh - 1) - 1) // sy + 1
    ow = (w + pl + pr - dx * (kw - 1) - 1) // sx + 1
    if oh <= 0 or ow <= 0:
        raise GeometryError(
            f"convolution geometry yields non-positive output {(oh, ow)} for input "
            f"({h},{w}), kernel ({kh},{kw}), padding {padding}, dilation {dilation}, "
            f"stride {stride}",
            details={"code": Code.OUTPUT_GRID_MISMATCH.value})
    return oh, ow


def map_input_coord(out_index: int, stride: int, pad_start: int,
                    tap: int, dilation: int) -> int:
    """Map output index + kernel tap to an (unpadded) input coordinate."""
    return out_index * stride - pad_start + tap * dilation


def edge_pad(x: Array, padding: tuple[int, int, int, int], edge_mode: str) -> Array:
    """Apply branch edge extension.

    ``zero`` and ``bias-zero`` both fill the extension with zeros.  For
    ``bias-zero`` the caller applies the input affine to the *valid frame*
    first, so padded slots never receive the affine shift (the contract stated
    in README.md).  ``reflect`` mirrors the edge pixels without repeating them.
    """
    pt, pb, pl, pr = (int(v) for v in padding)
    if pt == 0 and pb == 0 and pl == 0 and pr == 0:
        return np.asarray(x, dtype=np.float64)
    if edge_mode == "reflect":
        h, w = x.shape[-2], x.shape[-1]
        if pt >= h or pb >= h or pl >= w or pr >= w:
            raise GeometryError(
                f"reflect padding {padding} too large for input spatial size ({h},{w})",
                details={"code": Code.REFLECT_PAD_TOO_LARGE.value})
        return np.pad(np.asarray(x, dtype=np.float64),
                      ((0, 0), (0, 0), (pt, pb), (pl, pr)), mode="reflect")
    if edge_mode in ("zero", "bias-zero"):
        return np.pad(np.asarray(x, dtype=np.float64),
                      ((0, 0), (0, 0), (pt, pb), (pl, pr)),
                      mode="constant", constant_values=0.0)
    raise GeometryError(f"unsupported edge_mode {edge_mode!r}",
                        details={"code": Code.EDGE_MODE_UNSUPPORTED.value})


# ---------------------------------------------------------------------------
# Vectorized cross-correlation
# ---------------------------------------------------------------------------

def correlate_padded(xp: Array, weight: Array, groups: int, *,
                     stride: tuple[int, int] = (1, 1),
                     dilation: tuple[int, int] = (1, 1),
                     bias: Array | None = None) -> Array:
    """Cross-correlate an *already edge-padded* NCHW tensor.

    The output grid covers every valid anchor of the padded tensor with the
    given stride/dilation; callers that crop a halo tile rely on the first
    ``tH x tW`` outputs aligning with their tile origins.
    """
    xp = np.asarray(xp, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    if xp.ndim != 4 or w.ndim != 4:
        raise GeometryError("inputs must be NCHW and weights OC,IC/g,KH,KW")
    n_batch, c_in, hp, wp = xp.shape
    oc, icg, kh, kw = w.shape
    if c_in != icg * groups:
        raise GeometryError(
            f"weight input channels {icg * groups} != tensor channels {c_in}",
            details={"code": Code.CHANNEL_MISMATCH.value})
    if oc % groups:
        raise GeometryError(f"OC={oc} not divisible by groups={groups}",
                            details={"code": Code.GROUPS_INVALID.value})
    ocg = oc // groups
    sy, sx = int(stride[0]), int(stride[1])
    dy, dx = int(dilation[0]), int(dilation[1])
    ke_h = dy * (kh - 1) + 1
    ke_w = dx * (kw - 1) + 1
    if hp < ke_h or wp < ke_w:
        raise GeometryError("padded tensor smaller than effective kernel span",
                            details={"code": Code.WEIGHT_SHAPE.value})
    windows = sliding_window_view(xp, (ke_h, ke_w), axis=(-2, -1))
    # windows: [N, C, anchor_h, anchor_w, ke_h, ke_w]
    anchor_h = windows.shape[2]
    anchor_w = windows.shape[3]
    oh = (anchor_h - 1) // sy + 1
    ow = (anchor_w - 1) // sx + 1
    patch = windows[:, :, 0:(oh - 1) * sy + 1:sy,
                    0:(ow - 1) * sx + 1:sx, ::dy, ::dx]
    y = np.empty((n_batch, oc, oh, ow), dtype=np.float64)
    for gi in range(groups):
        c0 = gi * icg
        o0 = gi * ocg
        p = patch[:, c0:c0 + icg]
        wg = w[o0:o0 + ocg]
        y[:, o0:o0 + ocg] = np.einsum("nchwkl,ockl->nohw", p, wg, optimize=True)
    if bias is not None:
        y += np.asarray(bias, dtype=np.float64)[None, :, None, None]
    return y


def cross_correlate(x: Array, weight: Array, groups: int, *,
                    stride: tuple[int, int] | int = 1,
                    dilation: tuple[int, int] | int = 1,
                    padding: tuple[int, int, int, int] = (0, 0, 0, 0),
                    edge_mode: str = "zero",
                    bias: Array | None = None,
                    dtype: type | np.dtype | None = np.float64) -> Array:
    """Full branch convolution: edge extension then cross-correlation.

    See module docstring for the coordinate convention.  Returns float64 by
    default; pass ``dtype=np.float32`` for a board-like numeric path.
    """
    stride = _pair_int(stride, "stride")
    dilation = _pair_int(dilation, "dilation")
    w = np.asarray(weight)
    kh, kw = int(w.shape[2]), int(w.shape[3])
    h, wdt = x.shape[-2], x.shape[-1]
    oh, ow = conv_output_size(h, wdt, kh, kw, stride, dilation, padding)
    xp = edge_pad(x, padding, edge_mode)
    y = correlate_padded(xp, w, groups, stride=stride, dilation=dilation, bias=bias)
    if y.shape[-2:] != (oh, ow):  # pragma: no cover - defensive
        raise GeometryError(f"engine output {y.shape[-2:]} != geometry {(oh, ow)}")
    if dtype is not None and np.dtype(dtype) != np.float64:
        y = y.astype(dtype)
    return y


def _pair_int(value: int | Sequence[int], name: str) -> tuple[int, int]:
    if isinstance(value, (int, np.integer)):
        return int(value), int(value)
    pair = tuple(int(v) for v in value)
    if len(pair) != 2:
        raise ValueError(f"{name} must be int or pair, got {value!r}")
    return pair


# ---------------------------------------------------------------------------
# Brute-force oracle
# ---------------------------------------------------------------------------

def cross_correlate_direct(x: Array, weight: Array, groups: int, *,
                           stride: tuple[int, int] | int = 1,
                           dilation: tuple[int, int] | int = 1,
                           padding: tuple[int, int, int, int] = (0, 0, 0, 0),
                           edge_mode: str = "zero",
                           bias: Array | None = None) -> Array:
    """Simple explicit-loop cross-correlation (independent oracle)."""
    stride = _pair_int(stride, "stride")
    dilation = _pair_int(dilation, "dilation")
    x64 = np.asarray(x, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    n_batch, c_in, h, wdt = x64.shape
    oc, icg, kh, kw = w.shape
    sy, sx = stride
    dy, dx = dilation
    pt, pb, pl, pr = padding
    oh, ow = conv_output_size(h, wdt, kh, kw, stride, dilation, padding)
    xp = edge_pad(x64, padding, edge_mode)
    ocg = oc // groups
    y = np.zeros((n_batch, oc, oh, ow), dtype=np.float64)
    for n in range(n_batch):
        for o in range(oc):
            gi = o // ocg
            c0 = gi * icg
            wb = w[o]  # [ICG, KH, KW]
            for oy in range(oh):
                for ox in range(ow):
                    acc = 0.0
                    for ci in range(icg):
                        c = c0 + ci
                        wci = wb[ci]
                        for ky in range(kh):
                            iy = oy * sy + ky * dy  # index into padded tensor
                            for kx in range(kw):
                                ix = ox * sx + kx * dx
                                acc += wci[ky, kx] * xp[n, c, iy, ix]
                    y[n, o, oy, ox] = acc
    if bias is not None:
        y += np.asarray(bias, dtype=np.float64)[None, :, None, None]
    return y


def max_abs_diff(a: Array, b: Array, mask: Array | None = None) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    d = np.abs(a - b)
    if mask is not None:
        return float(d[..., mask].max()) if np.any(mask) else 0.0
    return float(d.max())
