"""Declarative description of a multi-branch convolution layer.

The on-disk capture format (``samples/capture.json``) is one concrete way to
populate these objects; :mod:`convfusion.capture` is the loader.  Everything
here is plain data so model converters can construct specs directly.

Coordinate contract
-------------------
* Tensors are ``NCHW``.
* Kernel weights use ``(OC, IC_per_group, KH, KW)`` and are **cross-correlation**
  weights (the kernel is never flipped).
* Padding is ``(top, bottom, left, right)``.
* Output coordinate ``(oy, ox)`` of a branch with stride ``(sy, sx)``, padding
  start ``(pt, pl)`` and dilation ``(dy, dx)`` maps kernel tap ``(ky, kx)``
  to input coordinate::

      iy = oy * sy - pt + ky * dy
      ix = ox * sx - pl + kx * dx

  All branches of one layer share the same output coordinate origin; ROI ranges
  are half-open ``[y0, y1) x [x0, x1)`` in that output coordinate system.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Sequence

import numpy as np

from .errors import Code, Family, GeometryError, Issue

EDGE_MODES = ("zero", "reflect", "bias-zero")


def _pair(value: int | Sequence[int], name: str) -> tuple[int, int]:
    if isinstance(value, (int, np.integer)):
        return int(value), int(value)
    pair = tuple(int(v) for v in value)
    if len(pair) != 2:
        raise ValueError(f"{name} must be an int or a pair of ints, got {value!r}")
    return pair


@dataclass(frozen=True)
class Roi:
    """Half-open valid-output rectangle ``[y0, y1) x [x0, x1)``."""

    y0: int
    y1: int
    x0: int
    x1: int

    def __post_init__(self) -> None:
        if not (self.y0 < self.y1 and self.x0 < self.x1):
            raise GeometryError(
                f"ROI ranges must be non-empty half-open ranges, got {self.tuple()}",
                details={"code": Code.ROI_INVALID.value},
            )

    def tuple(self) -> tuple[int, int, int, int]:
        return (self.y0, self.y1, self.x0, self.x1)

    @classmethod
    def parse(cls, value: Sequence[int] | None) -> "Roi | None":
        if value is None:
            return None
        y0, y1, x0, x1 = (int(v) for v in value)
        return cls(y0, y1, x0, x1)

    def contains(self, oy: int, ox: int) -> bool:
        return self.y0 <= oy < self.y1 and self.x0 <= ox < self.x1

    def slices(self) -> tuple[slice, slice]:
        return slice(self.y0, self.y1), slice(self.x0, self.x1)

    def fingerprint(self) -> str:
        return hashlib.sha256(("roi:" + ",".join(map(str, self.tuple()))).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class ConvGeometry:
    """Spatial geometry and edge rule of one branch."""

    dilation: tuple[int, int] = (1, 1)
    padding: tuple[int, int, int, int] = (0, 0, 0, 0)  # top, bottom, left, right
    edge_mode: str = "zero"
    input_affine: str | None = None  # name of a StatsBlock applied to the branch input
    eps: float = 1e-5

    def __post_init__(self) -> None:
        dy, dx = _pair(self.dilation, "dilation")
        object.__setattr__(self, "dilation", (dy, dx))
        pad = tuple(int(v) for v in self.padding)
        if len(pad) != 4 or any(v < 0 for v in pad):
            raise ValueError("padding must be four non-negative ints (top,bottom,left,right)")
        object.__setattr__(self, "padding", pad)
        if self.edge_mode not in EDGE_MODES:
            raise GeometryError(f"unsupported edge_mode {self.edge_mode!r}",
                                details={"code": Code.EDGE_MODE_UNSUPPORTED.value})
        if min(self.dilation) < 1:
            raise ValueError("dilation must be >= 1")

    @property
    def pad_top(self) -> int:
        return self.padding[0]

    @property
    def pad_bottom(self) -> int:
        return self.padding[1]

    @property
    def pad_left(self) -> int:
        return self.padding[2]

    @property
    def pad_right(self) -> int:
        return self.padding[3]

    def output_size(self, h: int, w: int, kh: int, kw: int,
                    stride: tuple[int, int] = (1, 1)) -> tuple[int, int]:
        sy, sx = stride
        dy, dx = self.dilation
        pt, pb, pl, pr = self.padding
        oh = (h + pt + pb - dy * (kh - 1) - 1) // sy + 1
        ow = (w + pl + pr - dx * (kw - 1) - 1) // sx + 1
        return oh, ow

    def tap_offset_y(self, ky: int) -> int:
        """Offset of tap row ky relative to ``oy * stride_y``."""
        return -self.pad_top + ky * self.dilation[0]

    def tap_offset_x(self, kx: int) -> int:
        return -self.pad_left + kx * self.dilation[1]


@dataclass
class StatsBlock:
    """Per-channel normalization statistics.

    ``values`` has layout ``[C, 4]`` with columns ``(mean, variance, slope,
    offset)`` and uses ``eps`` in ``sqrt(variance + eps)``.  These are the
    frozen BN inference statistics; a request may supply a replacement block
    with the same layout after unfreezing.
    """

    name: str
    values: np.ndarray
    eps: float = 1e-5
    note: str = ""

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=np.float64)
        if self.values.ndim != 2 or self.values.shape[1] != 4:
            raise StatsLayoutError(
                f"stats {self.name!r} must have shape [C, 4] (mean,var,slope,offset), "
                f"got {self.values.shape}")

    @property
    def channels(self) -> int:
        return int(self.values.shape[0])

    def affine(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(scale, shift)`` for ``x_aff = scale * x + shift``."""
        mean = self.values[:, 0]
        var = self.values[:, 1]
        slope = self.values[:, 2]
        offset = self.values[:, 3]
        root = np.sqrt(var + self.eps)
        scale = slope / root
        shift = offset - slope * mean / root
        return scale, shift

    def fingerprint(self) -> str:
        # Identity of the statistical content (values + eps), independent of
        # the block's source name so a re-read tensor compares equal.
        payload = self.values.tobytes() + f"|eps={self.eps!r}".encode()
        return hashlib.sha256(payload).hexdigest()[:20]

    def summary(self) -> dict[str, Any]:
        scale, shift = self.affine()
        return {"name": self.name, "shape": list(self.values.shape), "eps": self.eps,
                "fingerprint": self.fingerprint(),
                "scale_min": float(scale.min()), "scale_max": float(scale.max()),
                "shift_min": float(shift.min()), "shift_max": float(shift.max())}


class StatsLayoutError(ValueError):
    pass


@dataclass
class BranchSpec:
    """One branch of the multi-branch layer."""

    name: str
    groups: int
    stride: tuple[int, int]
    edge_mode: str
    roi: Roi | None
    geometry: ConvGeometry
    weights: np.ndarray | None = None
    weight_name: str | None = None
    bias: np.ndarray | None = None
    role: str = "conv"  # "conv" | "identity"

    def __post_init__(self) -> None:
        self.stride = _pair(self.stride, "stride")
        if self.groups < 1:
            raise GeometryError(f"branch {self.name!r}: groups must be >= 1",
                                details={"code": Code.GROUPS_INVALID.value})
        if self.edge_mode != self.geometry.edge_mode:
            # Keep the two in sync when constructed through the convenience path.
            object.__setattr__(self.geometry, "edge_mode", self.edge_mode)
        if self.role == "identity":
            if self.weights is not None:
                raise GeometryError(f"identity branch {self.name!r} must not carry weights")
        else:
            if self.weights is None:
                raise GeometryError(f"conv branch {self.name!r} requires weights")
            w = np.asarray(self.weights)
            if w.ndim != 4:
                raise GeometryError(f"branch {self.name!r}: weights must be 4-D "
                                    f"[OC,IC_per_group,KH,KW], got {w.shape}",
                                    details={"code": Code.WEIGHT_SHAPE.value})
            if self.groups > 0 and w.shape[0] % self.groups:
                raise GeometryError(
                    f"branch {self.name!r}: OC={w.shape[0]} not divisible by groups={self.groups}",
                    details={"code": Code.GROUPS_INVALID.value})
            self.weights = w

    @property
    def kernel_size(self) -> tuple[int, int]:
        if self.role == "identity":
            return (1, 1)
        assert self.weights is not None
        return (int(self.weights.shape[2]), int(self.weights.shape[3]))

    @property
    def out_channels(self) -> int:
        if self.role == "identity":
            return -1  # equals layer input channels
        return int(self.weights.shape[0])  # type: ignore[union-attr]

    @property
    def in_channels(self) -> int:
        if self.role == "identity":
            return -1
        return int(self.weights.shape[1]) * self.groups  # type: ignore[union-attr]

    def weight_bytes(self, itemsize: int = 4) -> int:
        if self.weights is None:
            return 0
        return int(self.weights.size) * itemsize + (0 if self.bias is None else self.bias.size * itemsize)

    def effective_edge_mode(self) -> str:
        return self.geometry.edge_mode


@dataclass(frozen=True)
class ShapeDomain:
    """Closed integer intervals for allowed ``(height, width)``."""

    h_min: int
    h_max: int
    w_min: int
    w_max: int

    def __post_init__(self) -> None:
        if not (self.h_min <= self.h_max and self.w_min <= self.w_max):
            raise ValueError("shape domain intervals must be closed and ordered")

    def contains(self, h: int, w: int) -> bool:
        return self.h_min <= h <= self.h_max and self.w_min <= w <= self.w_max

    def shapes(self) -> list[tuple[int, int]]:
        return [(h, w) for h in range(self.h_min, self.h_max + 1)
                for w in range(self.w_min, self.w_max + 1)]

    def as_dict(self) -> dict[str, list[int]]:
        return {"height": [self.h_min, self.h_max], "width": [self.w_min, self.w_max]}


@dataclass(frozen=True)
class DeviceProfile:
    """Board/backend support domain and workspace budget.

    ``supported_groups=None`` means no group restriction (the CPU reference
    backend).  ``workspace_bytes=None`` means no per-tile scratch cap.
    """

    name: str
    supported_groups: tuple[int, ...] | None
    max_kernel_h: int | None = None
    max_kernel_w: int | None = None
    workspace_bytes: int | None = None
    weight_bytes: int | None = None
    dtype_itemsize: int = 4

    def supports_groups(self, groups: int) -> bool:
        return self.supported_groups is None or groups in self.supported_groups

    def supports_kernel(self, kh: int, kw: int) -> bool:
        return ((self.max_kernel_h is None or kh <= self.max_kernel_h)
                and (self.max_kernel_w is None or kw <= self.max_kernel_w))

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name,
                "supported_groups": None if self.supported_groups is None
                else list(self.supported_groups),
                "max_kernel": [self.max_kernel_h, self.max_kernel_w],
                "workspace_bytes": self.workspace_bytes,
                "weight_bytes": self.weight_bytes, "dtype_itemsize": self.dtype_itemsize}


@dataclass(frozen=True)
class PreservedProfile:
    """Footprint of the retained original-network (edge fallback) graph."""

    groups: tuple[int, ...]
    max_kernel: tuple[int, int]
    scratch_bytes: int

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> "PreservedProfile":
        return cls(groups=tuple(int(g) for g in doc["groups"]),
                   max_kernel=(int(doc["max_kernel"][0]), int(doc["max_kernel"][1])),
                   scratch_bytes=int(doc["scratch_bytes"]))


@dataclass
class LayerSpec:
    """The complete multi-branch layer description."""

    name: str
    branches: list[BranchSpec]
    channels: int
    out_channels: int
    shape_domain: ShapeDomain
    devices: dict[str, DeviceProfile] = field(default_factory=dict)
    preserved: PreservedProfile | None = None
    stats: dict[str, StatsBlock] = field(default_factory=dict)
    active_stats: str | None = None
    stats_frozen: bool = True
    roi_profiles: dict[str, dict[str, Roi]] = field(default_factory=dict)
    default_roi_profile: str | None = None
    eps: float = 1e-5

    def branch(self, name: str) -> BranchSpec:
        for b in self.branches:
            if b.name == name:
                return b
        raise KeyError(f"unknown branch {name!r}; have {[b.name for b in self.branches]}")

    def roi_map(self, profile: str | None = None) -> dict[str, Roi | None]:
        """Resolve the effective ROI per branch name.

        A named ``roi_profiles`` entry replaces the listed branches; branches
        absent from the profile keep their static ``BranchSpec.roi``.
        """
        result: dict[str, Roi | None] = {b.name: b.roi for b in self.branches}
        name = profile if profile is not None else self.default_roi_profile
        if name is not None:
            if name not in self.roi_profiles:
                raise KeyError(f"unknown roi profile {name!r}; have {list(self.roi_profiles)}")
            for bname, roi in self.roi_profiles[name].items():
                if bname not in result:
                    raise GeometryError(
                        f"roi profile {name!r} targets unknown branch {bname!r}",
                        details={"code": Code.ROI_INVALID.value})
                result[bname] = roi
        return result

    def frozen_stats(self) -> StatsBlock | None:
        if not self.stats_frozen or self.active_stats is None:
            return None
        return self.stats.get(self.active_stats)

    def validate(self) -> list[Issue]:
        issues: list[Issue] = []
        if not self.branches:
            issues.append(Issue(Code.WEIGHT_SHAPE.value, Family.GEOMETRY.value,
                                "layer has no branches"))
        for b in self.branches:
            if b.role == "conv" and b.in_channels > 0 and b.in_channels != self.channels:
                issues.append(Issue(Code.CHANNEL_MISMATCH.value, Family.GEOMETRY.value,
                                    f"branch {b.name!r} expects {b.in_channels} input channels, "
                                    f"layer has {self.channels}"))
            oc = b.out_channels
            if oc > 0 and oc != self.out_channels:
                issues.append(Issue(Code.CHANNEL_MISMATCH.value, Family.GEOMETRY.value,
                                    f"branch {b.name!r} outputs {oc} channels, layer has "
                                    f"{self.out_channels}"))
        return issues

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self.name.encode())
        h.update(json.dumps(self.shape_domain.as_dict(), sort_keys=True).encode())
        for b in self.branches:
            h.update(b.name.encode())
            h.update(repr(b.stride).encode())
            h.update(str(b.groups).encode())
            h.update(b.geometry.padding.__repr__().encode())
            h.update(b.geometry.dilation.__repr__().encode())
            h.update(b.geometry.edge_mode.encode())
            h.update(b.roi.fingerprint() if b.roi else b"roi-none")
            if b.weights is not None:
                h.update(b.weights.shape.__repr__().encode())
                h.update(hashlib.sha256(b.weights.tobytes()).hexdigest().encode())
        return h.hexdigest()[:20]
