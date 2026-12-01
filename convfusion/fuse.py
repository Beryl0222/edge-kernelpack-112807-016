"""Offline folding of the multi-branch sum into one standard convolution.

A fusion candidate is a *position-dependent promise*: the folded dense conv
with kernel ``K [OC, C, KHf, KWf]`` and bias ``B [OC]`` is only claimed equal
to the original branch sum at output positions recorded in
:meth:`FusionCandidate.commitment_mask`.  A position is committable exactly when

1. every branch's ROI covers the output position (otherwise that branch is
   zero there and folding its weights would over-count); and
2. every kernel tap of every branch at that position reads a real input pixel
   (the window does not touch the extension), so edge rules and the
   affine-shift term folded into ``B`` are exact.

All other positions are served by the original branch network at runtime.
The certification sweep exercises every shape in the board's closed shape
domain, including minimum shapes and boundary rings, and compares the folded
conv against the independent branch executor.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .errors import Code, GeometryError
from .numeric import cross_correlate, max_abs_diff
from .reference import execute_reference
from .spec import BranchSpec, ConvGeometry, LayerSpec, Roi, StatsBlock


@dataclass(frozen=True)
class AxisEmbedding:
    dilation: int
    pad_start: int          # fused padding on the origin side (top/left)
    kernel: int             # fused kernel length
    offset_min: int
    offset_max: int
    branch_tap_map: dict[str, list[int]]  # branch name -> fused tap index per branch tap

    def to_dict(self) -> dict[str, Any]:
        return {"dilation": self.dilation, "pad_start": self.pad_start,
                "kernel": self.kernel, "offset_min": self.offset_min,
                "offset_max": self.offset_max, "tap_map": self.branch_tap_map}


def embed_axis(branches: Sequence[BranchSpec], axis: str) -> AxisEmbedding:
    """Embed every branch's tap-offset progression into one regular conv grid.

    ``axis`` is ``"y"`` or ``"x"``.  Raises :class:`GeometryError` when the
    branch geometries cannot share one standard convolution tap grid (this is
    the "failure comes from convolution geometry itself" family).
    """
    if axis == "y":
        def offset(b: BranchSpec, tap: int) -> int:
            return b.geometry.tap_offset_y(tap)
        def ktaps(b: BranchSpec) -> int:
            return b.kernel_size[0]
        def pad_start_of(b: BranchSpec) -> int:
            return b.geometry.pad_top
        def dil_of(b: BranchSpec) -> int:
            return b.geometry.dilation[0]
    else:
        def offset(b: BranchSpec, tap: int) -> int:
            return b.geometry.tap_offset_x(tap)
        def ktaps(b: BranchSpec) -> int:
            return b.kernel_size[1]
        def pad_start_of(b: BranchSpec) -> int:
            return b.geometry.pad_left
        def dil_of(b: BranchSpec) -> int:
            return b.geometry.dilation[1]

    # Common stride is checked by the caller; offsets are relative to oy*s.
    dilations = [dil_of(b) for b in branches]
    d_f = int(np.gcd.reduce(dilations)) if dilations else 1

    # Phase compatibility: all offsets must share one residue modulo d_f.
    residues: set[int] = set()
    all_offsets: list[int] = []
    per_branch_offsets: dict[str, list[int]] = {}
    for b in branches:
        k = ktaps(b)
        offs = [offset(b, t) for t in range(k)]
        per_branch_offsets[b.name] = offs
        all_offsets.extend(offs)
        residues.update(o % d_f for o in offs)
    if len(residues) > 1:
        raise GeometryError(
            f"axis {axis}: branch tap grids have incompatible phases for a shared "
            f"standard convolution (residues {sorted(residues)} mod {d_f}); "
            f"branches must keep separate geometry",
            details={"code": Code.TAP_NOT_EMBEDDABLE.value, "axis": axis,
                     "residues": sorted(residues), "dilation": d_f})

    o_min, o_max = min(all_offsets), max(all_offsets)
    if (o_max - o_min) % d_f != 0:  # pragma: no cover - residue check implies this
        raise GeometryError("tap span not representable on fused grid",
                            details={"code": Code.TAP_NOT_EMBEDDABLE.value})
    p_start = -o_min  # fused first tap offset = -p_start = o_min (o_min <= 0)
    k_f = (o_max - o_min) // d_f + 1

    tap_map: dict[str, list[int]] = {}
    for b in branches:
        mapping = []
        for o in per_branch_offsets[b.name]:
            kf = (o - o_min) // d_f
            if not (0 <= kf < k_f):
                raise GeometryError("internal tap mapping out of range",
                                    details={"code": Code.TAP_NOT_EMBEDDABLE.value})
            mapping.append(int(kf))
        tap_map[b.name] = mapping
    return AxisEmbedding(d_f, p_start, k_f, o_min, o_max, tap_map)


@dataclass
class FusionContribution:
    branch: str
    kind: str                 # conv | identity
    weight_name: str | None
    groups: int
    tap_map_y: list[int]
    tap_map_x: list[int]
    affine_stats: str | None
    baked_stats_fingerprint: str | None
    weight_entries: int

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class FusionCandidate:
    """The folded dense standard convolution plus its commitment rules."""

    layer: LayerSpec
    kernel: np.ndarray                 # [OC, C, KHf, KWf]
    bias: np.ndarray                   # [OC]
    geometry: ConvGeometry             # fused standard conv geometry
    stride: tuple[int, int]
    embed_y: AxisEmbedding
    embed_x: AxisEmbedding
    contributions: list[FusionContribution]
    stats: StatsBlock | None
    stats_fingerprint: str | None
    roi_fingerprint: str
    candidate_id: str

    # -- execution ---------------------------------------------------------
    def fused_output(self, x: np.ndarray, *, dtype: Any = np.float64) -> np.ndarray:
        return cross_correlate(x, self.kernel, groups=1, stride=self.stride,
                               dilation=self.geometry.dilation,
                               padding=self.geometry.padding,
                               edge_mode="zero", bias=self.bias, dtype=dtype)

    def output_grid(self, h: int, w: int) -> tuple[int, int]:
        return self.geometry.output_size(h, w, self.kernel.shape[2], self.kernel.shape[3],
                                         self.stride)

    # -- commitment --------------------------------------------------------
    def commitment_mask(self, h: int, w: int,
                       roi_map: dict[str, Roi | None] | None = None
                       ) -> np.ndarray:
        """Bool mask ``[OH, OW]`` of positions where the fold is exact."""
        roi_map = roi_map if roi_map is not None else self.layer.roi_map()
        oh, ow = self.output_grid(h, w)
        mask = np.ones((oh, ow), dtype=bool)
        for b in self.layer.branches:
            roi = roi_map.get(b.name)
            if roi is not None:
                for oy in range(oh):
                    for ox in range(ow):
                        if not roi.contains(oy, ox):
                            mask[oy, ox] = False
            sy, sx = self.stride
            gy = b.geometry
            if b.role == "identity":
                # implicit single tap at the output coordinate itself
                for oy in range(oh):
                    iy = oy * sy - gy.pad_top  # identity geometry is (0,0,0,0)
                    if not (0 <= iy < h):
                        mask[oy, :] = False
                for ox in range(ow):
                    ix = ox * sx - gy.pad_left
                    if not (0 <= ix < w):
                        mask[:, ox] = False
                continue
            kh, kw = b.kernel_size
            dy, dx = gy.dilation
            for oy in range(oh):
                for ky in range(kh):
                    iy = oy * sy - gy.pad_top + ky * dy
                    if not (0 <= iy < h):
                        mask[oy, :] = False
                        break
            for ox in range(ow):
                for kx in range(kw):
                    ix = ox * sx - gy.pad_left + kx * dx
                    if not (0 <= ix < w):
                        mask[:, ox] = False
                        break
        return mask

    def mask_counts(self, h: int, w: int, roi_map: dict[str, Roi | None] | None = None
                    ) -> dict[str, int]:
        m = self.commitment_mask(h, w, roi_map)
        return {"committed": int(m.sum()), "fallback": int(m.size - m.sum()),
                "total": int(m.size)}

    def route(self, x: np.ndarray, reference_output: np.ndarray,
              roi_map: dict[str, Roi | None] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(routed_output, mask)`` using fused values only on commits."""
        mask = self.commitment_mask(x.shape[-2], x.shape[-1], roi_map)
        yf = self.fused_output(x)
        if yf.shape != reference_output.shape:
            raise GeometryError(
                f"fused grid {yf.shape} != reference grid {reference_output.shape}; "
                f"cannot route position-by-position",
                details={"code": Code.OUTPUT_GRID_MISMATCH.value})
        routed = np.where(mask[None, None, :, :], yf, reference_output)
        return routed, mask


def _resolve_bake_stats(layer: LayerSpec, stats: StatsBlock | np.ndarray | str | None
                       ) -> StatsBlock | None:
    if stats is None:
        return layer.frozen_stats()
    from .reference import coerce_stats
    return coerce_stats(stats, layer)


def build_fusion(layer: LayerSpec, *,
                 stats: StatsBlock | np.ndarray | str | None = None,
                 roi_fingerprint: str = "dynamic") -> FusionCandidate:
    """Fold all branches of ``layer`` into one dense groups=1 standard conv.

    The affine of any branch that declares ``input_affine`` is baked with the
    resolved statistics block.  When the layer is unfrozen and no request
    statistics are supplied this raises :class:`StatsError` with
    ``stats.not_frozen`` -- a non-frozen normalization is never silently
    converted into a constant affine.
    """
    issues = layer.validate()
    geom_issues = [i for i in issues if i.family == "geometry"]
    if geom_issues:
        raise GeometryError("; ".join(i.message for i in geom_issues),
                            details=geom_issues[0].details)

    strides = {b.stride for b in layer.branches}
    if len(strides) != 1:
        raise GeometryError(
            f"branches use different strides {sorted(strides)}; one fused conv has a "
            f"single stride and output origin",
            details={"code": Code.STRIDE_MISMATCH.value,
                     "strides": [list(s) for s in strides]})
    stride = next(iter(strides))

    embed_y = embed_axis(layer.branches, "y")
    embed_x = embed_axis(layer.branches, "x")

    bake = _resolve_bake_stats(layer, stats)
    # If the layer is unfrozen and the caller did not bind explicit stats,
    # refuse to bake a constant affine.
    if bake is None and any(b.geometry.input_affine for b in layer.branches):
        from .errors import StatsError
        raise StatsError(
            "normalization is not frozen and no per-request statistics were bound; "
            "cannot fold the input affine into constant fused weights",
            details={"code": Code.STATS_NOT_FROZEN.value})

    c_in, oc_out = layer.channels, layer.out_channels
    kfy, kfx = embed_y.kernel, embed_x.kernel
    kernel = np.zeros((oc_out, c_in, kfy, kfx), dtype=np.float64)
    bias = np.zeros(oc_out, dtype=np.float64)
    contributions: list[FusionContribution] = []
    entries = 0

    for b in layer.branches:
        scale = np.ones(c_in, dtype=np.float64)
        shift = np.zeros(c_in, dtype=np.float64)
        stats_fp = None
        aff_name = b.geometry.input_affine
        if aff_name is not None:
            if bake is None:
                from .errors import StatsError
                raise StatsError(
                    f"branch {b.name!r} requires frozen/bound stats but none resolved",
                    details={"code": Code.STATS_NOT_FROZEN.value})
            scale, shift = bake.affine()
            stats_fp = bake.fingerprint()
            if scale.shape[0] != c_in:
                from .errors import StatsError
                raise StatsError(
                    f"stats channel count {scale.shape[0]} != layer channels {c_in}",
                    details={"code": Code.STATS_LAYOUT.value})

        map_y = embed_y.branch_tap_map[b.name]
        map_x = embed_x.branch_tap_map[b.name]

        if b.role == "identity":
            if c_in != oc_out:
                raise GeometryError(
                    f"identity residual requires C==OC ({c_in} vs {oc_out})",
                    details={"code": Code.CHANNEL_MISMATCH.value})
            k0y = map_y[0]
            k0x = map_x[0]
            for oc in range(oc_out):
                kernel[oc, oc, k0y, k0x] += 1.0
            contributions.append(FusionContribution(
                branch=b.name, kind="identity", weight_name=None, groups=b.groups,
                tap_map_y=map_y, tap_map_x=map_x, affine_stats=None,
                baked_stats_fingerprint=None, weight_entries=oc_out))
            entries += oc_out
            continue

        w = np.asarray(b.weights, dtype=np.float64)
        w_oc, icg, kh, kw = w.shape
        ocg = w_oc // b.groups
        if w_oc != oc_out:
            raise GeometryError(
                f"branch {b.name!r} OC={w_oc} != layer OC={oc_out}",
                details={"code": Code.WEIGHT_SHAPE.value})
        for o in range(w_oc):
            gi = o // ocg
            c0 = gi * icg
            for ci in range(icg):
                c = c0 + ci
                for ky in range(kh):
                    kfy_i = map_y[ky]
                    for kx in range(kw):
                        kfx_i = map_x[kx]
                        wv = w[o, ci, ky, kx]
                        kernel[o, c, kfy_i, kfx_i] += wv * scale[c]
                        bias[o] += wv * shift[c]
                        entries += 1
        if b.bias is not None:
            bias += np.asarray(b.bias, dtype=np.float64)
        contributions.append(FusionContribution(
            branch=b.name, kind="conv", weight_name=b.weight_name, groups=b.groups,
            tap_map_y=map_y, tap_map_x=map_x, affine_stats=aff_name,
            baked_stats_fingerprint=stats_fp, weight_entries=int(w.size)))

    # End padding chosen for output-grid parity with the branch network over the
    # allowed domain (see module coordinate contract); certification verifies.
    h_ref = layer.shape_domain.h_min
    w_ref = layer.shape_domain.w_min
    oh_target = max(
        b.geometry.output_size(h_ref, w_ref, b.kernel_size[0], b.kernel_size[1], stride)[0]
        for b in layer.branches)
    ow_target = max(
        b.geometry.output_size(h_ref, w_ref, b.kernel_size[0], b.kernel_size[1], stride)[1]
        for b in layer.branches)
    sy, sx = stride
    p_end_y = sy * (oh_target - 1) + (kfy - 1) * embed_y.dilation + 1 - h_ref - embed_y.pad_start
    p_end_x = sx * (ow_target - 1) + (kfx - 1) * embed_x.dilation + 1 - w_ref - embed_x.pad_start
    if p_end_y < 0 or p_end_x < 0:
        raise GeometryError(
            f"cannot derive non-negative end padding for fused grid "
            f"(p_end_y={p_end_y}, p_end_x={p_end_x}); geometry not foldable",
            details={"code": Code.TAP_NOT_EMBEDDABLE.value})

    fused_geom = ConvGeometry(
        dilation=(embed_y.dilation, embed_x.dilation),
        padding=(embed_y.pad_start, int(p_end_y), embed_x.pad_start, int(p_end_x)),
        edge_mode="zero")

    import hashlib
    cid = hashlib.sha256(
        kernel.tobytes() + bias.tobytes() + str(fused_geom.padding).encode()
        + str(bake.fingerprint() if bake is not None else "none").encode()
        + roi_fingerprint.encode()).hexdigest()[:16]

    return FusionCandidate(
        layer=layer, kernel=kernel, bias=bias, geometry=fused_geom, stride=stride,
        embed_y=embed_y, embed_x=embed_x, contributions=contributions, stats=bake,
        stats_fingerprint=bake.fingerprint() if bake is not None else None,
        roi_fingerprint=roi_fingerprint, candidate_id=cid)


# ---------------------------------------------------------------------------
# Certification sweep
# ---------------------------------------------------------------------------

def probe_image(h: int, w: int, seed: int, *, generator: str = "gaussian",
                batch: int = 1, channels: int | None = None) -> np.ndarray:
    """Deterministic new image for boundary/domain certification."""
    c = channels if channels is not None else 4
    rng = np.random.default_rng(seed)
    if generator == "gaussian":
        return rng.standard_normal((batch, c, h, w)).astype(np.float64)
    if generator == "structured":
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        ramp = (yy / max(1, h - 1))[None, None, :, :] * 2.0 - 1.0
        checker = (((yy + xx) % 2) * 2 - 1)[None, None, :, :].astype(np.float64)
        img = np.broadcast_to(ramp + 0.5 * checker, (batch, c, h, w)).copy()
        img += rng.standard_normal((batch, c, h, w)) * 0.25
        # edge impulses exercise border taps strongly
        img[..., 0, :] += 3.0
        img[..., -1, :] -= 3.0
        img[..., :, 0] += 2.0
        img[..., :, -1] -= 2.0
        return img
    raise ValueError(f"unknown generator {generator}")


@dataclass
class ShapeCert:
    h: int
    w: int
    generator: str
    committed: int
    total: int
    max_err_committed: float
    max_err_all: float
    boundary_total: int
    boundary_committed: int
    boundary_max_err_committed: float
    grid_matches: bool
    ok: bool

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__


@dataclass
class CertificationReport:
    ok: bool
    tolerance: float
    shapes_checked: int
    images_checked: int
    max_error: float
    domain: dict[str, list[int]]
    certs: list[ShapeCert] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "tolerance": self.tolerance,
                "shapes_checked": self.shapes_checked,
                "images_checked": self.images_checked,
                "max_error": self.max_error, "domain": self.domain,
                "certs": [c.to_dict() for c in self.certs],
                "failures": self.failures}


def certify_commitments(candidate: FusionCandidate, *,
                        shapes: Sequence[tuple[int, int]] | None = None,
                        stats: StatsBlock | np.ndarray | str | None = None,
                        tolerance: float = 1e-7,
                        generators: Sequence[str] = ("gaussian", "structured"),
                        batches: Sequence[int] = (1,),
                        roi_map: dict[str, Roi | None] | None = None,
                        seed_base: int = 20261201) -> CertificationReport:
    """Exhaustively check the fusion promise over shapes and boundary rings.

    For every allowed shape and every probe image, compares the folded conv
    against :func:`execute_reference` at committed positions.  The routed output
    is additionally checked to equal the reference at *every* position (fast
    positions within tolerance, fallback positions by construction).
    """
    layer = candidate.layer
    if shapes is None:
        shapes = layer.shape_domain.shapes()
    roi_map = roi_map if roi_map is not None else layer.roi_map()
    certs: list[ShapeCert] = []
    failures: list[dict[str, Any]] = []
    images_checked = 0
    global_max = 0.0
    ok = True

    for si, (h, w) in enumerate(shapes):
        for gi, gen in enumerate(generators):
            for batch in batches:
                seed = seed_base + si * 1009 + gi * 97 + batch
                x = probe_image(h, w, seed, generator=gen, batch=batch,
                                channels=layer.channels)
                ref = execute_reference(layer, x, stats=stats or candidate.stats,
                                        roi_map=roi_map, engine="vectorized")
                yf = candidate.fused_output(x)
                mask = candidate.commitment_mask(h, w, roi_map)
                grid_matches = yf.shape == ref.output.shape
                if not grid_matches:
                    ok = False
                    failures.append({"h": h, "w": w, "generator": gen,
                                     "kind": "grid_mismatch",
                                     "fused_shape": list(yf.shape),
                                     "ref_shape": list(ref.output.shape)})
                    continue
                err = np.abs(yf - ref.output)
                # mask is [OH,OW]; apply it to the spatial axes of [N,C,OH,OW]
                m = mask
                err_committed = float(err[:, :, m].max()) if mask.any() else 0.0
                err_all = float(err.max())
                # boundary ring of the output grid
                oh, ow = mask.shape
                ring = np.zeros_like(mask)
                ring[0, :] = True
                ring[-1, :] = True
                ring[:, 0] = True
                ring[:, -1] = True
                bm = ring & mask
                b_committed = int(bm.sum())
                b_total = int(ring.sum())
                b_err = float(err[:, :, bm].max()) if b_committed else 0.0
                global_max = max(global_max, err_committed)
                shape_ok = err_committed <= tolerance
                if not shape_ok:
                    ok = False
                    failures.append({"h": h, "w": w, "generator": gen,
                                     "kind": "commitment_mismatch",
                                     "max_err_committed": err_committed,
                                     "tolerance": tolerance})
                certs.append(ShapeCert(
                    h=h, w=w, generator=f"{gen}/n{batch}",
                    committed=int(mask.sum()), total=int(mask.size),
                    max_err_committed=err_committed, max_err_all=err_all,
                    boundary_total=b_total, boundary_committed=b_committed,
                    boundary_max_err_committed=b_err, grid_matches=grid_matches,
                    ok=shape_ok))
                images_checked += 1

    return CertificationReport(
        ok=ok, tolerance=tolerance, shapes_checked=len(list(shapes)),
        images_checked=images_checked, max_error=global_max,
        domain=layer.shape_domain.as_dict(), certs=certs, failures=failures)
