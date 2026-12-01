"""Model-conversion entry point: prepare, certify and place a fused layer.

:func:`compile_layer` never hides why a candidate cannot be placed.  The
returned :class:`CompileReport` classifies the cause into exactly the three
families the converter must distinguish:

* ``geometry`` -- branch coordinates/geometries cannot form one standard conv;
* ``stats``    -- normalization is unfrozen and no per-request stats are bound,
                  so a constant affine (and hence constant fused weights) is
                  not allowed;
* ``device``   -- the target board's group/kernel support, weight page or
                  scratch workspace cannot host the artifact.

When ``allow_degrade=True`` and the direct fused placement is impossible, the
report carries an executable :class:`DegradedPlan` (retained original branches
with a budgeted tile scheme and explicit board/CPU placement per step).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .device import StepCheck, check_branch, check_fused
from .errors import Code, Family, Issue, ConvFusionError
from .fuse import (CertificationReport, FusionCandidate, build_fusion,
                   certify_commitments)
from .planner import TilePlan, plan_tiles
from .spec import DeviceProfile, LayerSpec


CPU_DEVICE = DeviceProfile(name="cpu", supported_groups=None,
                           max_kernel_h=1024, max_kernel_w=1024,
                           workspace_bytes=None, dtype_itemsize=8)


@dataclass
class DegradedPlan:
    """Correct execution scheme when the single fused artifact cannot be placed."""

    strategy: str
    description: str
    tile_plans: dict[str, TilePlan]
    placement: dict[str, str]           # branch/step name -> "board" | "cpu_host"
    unsupported: list[dict[str, Any]]
    executable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {"strategy": self.strategy, "description": self.description,
                "executable": self.executable, "placement": self.placement,
                "unsupported": self.unsupported,
                "tile_plans": {k: v.to_dict() for k, v in self.tile_plans.items()}}


@dataclass
class CompileReport:
    ok: bool
    device_name: str | None
    family: str
    code: str
    message: str
    issues: list[Issue] = field(default_factory=list)
    stats_mode: str = "none"           # frozen | bound | dynamic
    candidate: FusionCandidate | None = None
    certification: CertificationReport | None = None
    fused_check: StepCheck | None = None
    branch_checks: list[StepCheck] = field(default_factory=list)
    degraded: DegradedPlan | None = None
    tile_plans: dict[str, TilePlan] = field(default_factory=dict)

    @property
    def executable(self) -> bool:
        return self.ok or (self.degraded is not None and self.degraded.executable)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "executable_with_degradation": self.executable,
            "device": self.device_name,
            "family": self.family,
            "code": self.code,
            "message": self.message,
            "issues": [i.to_dict() for i in self.issues],
            "stats_mode": self.stats_mode,
            "candidate_id": self.candidate.candidate_id if self.candidate else None,
            "fused_kernel": list(self.candidate.kernel.shape) if self.candidate else None,
            "fused_bias": list(self.candidate.bias.shape) if self.candidate else None,
            "fused_geometry": {"dilation": list(self.candidate.geometry.dilation),
                               "padding": list(self.candidate.geometry.padding)}
            if self.candidate else None,
            "contributions": [c.to_dict() for c in self.candidate.contributions]
            if self.candidate else [],
            "certification": self.certification.to_dict() if self.certification else None,
            "fused_check": self.fused_check.to_dict() if self.fused_check else None,
            "branch_checks": [c.to_dict() for c in self.branch_checks],
            "tile_plans": {k: v.to_dict() for k, v in self.tile_plans.items()},
            "degraded": self.degraded.to_dict() if self.degraded else None,
        }


def _resolve_device(layer: LayerSpec, device: str | DeviceProfile | None
                    ) -> DeviceProfile | None:
    if device is None:
        return None
    if isinstance(device, DeviceProfile):
        return device
    if device == "cpu":
        return CPU_DEVICE
    if device in layer.devices:
        return layer.devices[device]
    raise KeyError(f"unknown device {device!r}; known: {list(layer.devices)} + 'cpu'")


def _stats_mode(layer: LayerSpec, stats: Any) -> str:
    if stats is not None:
        return "bound"
    if layer.stats_frozen and layer.active_stats is not None:
        return "frozen"
    return "dynamic"


def _retained_tile_plan(layer: LayerSpec, device: DeviceProfile, *,
                        out_h: int, out_w: int, batch: int = 1
                        ) -> tuple[dict[str, TilePlan], dict[str, str], list[dict]]:
    plans: dict[str, TilePlan] = {}
    placement: dict[str, str] = {}
    unsupported: list[dict[str, Any]] = []
    for b in layer.branches:
        if b.role == "identity":
            placement[b.name] = "board"  # channel-wise copy needs no conv unit
            continue
        ch = b.in_channels
        oc = b.out_channels
        kh, kw = b.kernel_size
        plan = plan_tiles(
            b.name, out_h=out_h, out_w=out_w, channels=ch, out_channels=oc,
            kernel=(kh, kw), stride=b.stride, dilation=b.geometry.dilation,
            budget_bytes=device.workspace_bytes, itemsize=device.dtype_itemsize,
            batch=batch)
        plans[b.name] = plan
        group_ok = device.supports_groups(b.groups)
        kernel_ok = device.supports_kernel(kh, kw)
        ws_ok = plan.feasible
        if group_ok and kernel_ok and ws_ok:
            placement[b.name] = "board"
        else:
            placement[b.name] = "cpu_host"
            unsupported.append({
                "step": b.name, "groups": b.groups, "kernel": [kh, kw],
                "group_supported": group_ok, "kernel_supported": kernel_ok,
                "workspace_ok": ws_ok,
                "min_scratch_bytes": plan.min_scratch_bytes,
                "budget_bytes": device.workspace_bytes})
    return plans, placement, unsupported


def compile_layer(layer: LayerSpec,
                  device: str | DeviceProfile | None = None, *,
                  stats: Any = None,
                  roi_profile: str | None = None,
                  allow_degrade: bool = True,
                  certify: bool = True,
                  tolerance: float = 1e-7,
                  shapes: Sequence[tuple[int, int]] | None = None,
                  batch: int = 1,
                  cert_generators: Sequence[str] = ("gaussian", "structured")
                  ) -> CompileReport:
    """Prepare and classify a fused artifact for ``layer`` on ``device``.

    ``stats`` may be a :class:`StatsBlock`, an ``[C,4]`` array or a stats name.
    When omitted the layer's frozen statistics are used if frozen; otherwise a
    dynamic/per-request plan is required.
    """
    dev = _resolve_device(layer, device)
    stats_mode = _stats_mode(layer, stats)
    roi_map = layer.roi_map(roi_profile)
    roi_fp = str(abs(hash(tuple(sorted((k, r.fingerprint() if r else "-")
                                        for k, r in roi_map.items())))))[:12]

    # ---- 1. build the folded candidate (geometry / stats families) --------
    candidate: FusionCandidate | None = None
    geometry_issue: Issue | None = None
    stats_issue: Issue | None = None
    try:
        candidate = build_fusion(layer, stats=stats, roi_fingerprint=roi_fp)
    except ConvFusionError as exc:
        issue = exc.issue()
        if exc.family == Family.GEOMETRY:
            geometry_issue = issue
        elif exc.family == Family.STATS:
            stats_issue = issue
        else:
            geometry_issue = issue

    # ---- 2. certification sweep over the allowed shape domain -------------
    cert: CertificationReport | None = None
    cert_issue: Issue | None = None
    if candidate is not None and certify:
        try:
            cert = certify_commitments(
                candidate, shapes=shapes, stats=stats if stats is not None else candidate.stats,
                tolerance=tolerance, generators=cert_generators, roi_map=roi_map)
        except ConvFusionError as exc:
            cert_issue = Issue(exc.code.value, exc.family.value,
                               f"certification could not run: {exc.message}",
                               {"certification_error": exc.to_dict()})
        if cert is not None and not cert.ok:
            cert_issue = Issue(
                Code.CERT_MISMATCH.value, Family.CERTIFICATION.value,
                f"fusion commitment failed on {len(cert.failures)} shape/image cases "
                f"(max committed error {cert.max_error:.3e}, tol {tolerance})",
                {"failures": cert.failures[:10], "max_error": cert.max_error})

    # ---- 3. device placement checks ---------------------------------------
    fused_check: StepCheck | None = None
    branch_checks: list[StepCheck] = []
    device_issues: list[Issue] = []
    tile_plans: dict[str, TilePlan] = {}
    # Reference grid size for tile accounting: largest allowed domain shape.
    h_ref, w_ref = layer.shape_domain.h_max, layer.shape_domain.w_max
    if dev is not None and candidate is not None:
        oh_f, ow_f = candidate.output_grid(h_ref, w_ref)
        fused_check = check_fused(candidate, dev, out_h=oh_f, out_w=ow_f, batch=batch)
        device_issues.extend(fused_check.issues)
        if fused_check.tile_plan is not None:
            tile_plans["fused"] = fused_check.tile_plan
    if dev is not None:
        for b in layer.branches:
            if b.role == "identity":
                continue
            oh_b, ow_b = b.geometry.output_size(
                h_ref, w_ref, b.kernel_size[0], b.kernel_size[1], b.stride)
            ch = b.in_channels
            oc = b.out_channels
            check = check_branch(b, dev, out_h=oh_b, out_w=ow_b, batch=batch)
            branch_checks.append(check)
            device_issues.extend(check.issues)
            if check.tile_plan is not None:
                tile_plans[b.name] = check.tile_plan

    # ---- 4. decide report family and optional degradation ----------------
    all_blocking: list[Issue] = []
    family = Family.OK.value
    code = Code.OK.value
    message = "fusion candidate prepared and accepted"

    if geometry_issue is not None:
        all_blocking.append(geometry_issue)
        family, code, message = Family.GEOMETRY.value, geometry_issue.code, geometry_issue.message
    elif stats_issue is not None:
        all_blocking.append(stats_issue)
        family, code, message = Family.STATS.value, stats_issue.code, stats_issue.message
    elif cert_issue is not None:
        all_blocking.append(cert_issue)
        family, code, message = Family.CERTIFICATION.value, cert_issue.code, cert_issue.message
    elif device_issues:
        all_blocking.extend(device_issues)
        # Prefer the most specific device code; all are family device.
        code = device_issues[0].code
        message = "; ".join(i.message for i in device_issues)
        family = Family.DEVICE.value

    ok = not all_blocking
    degraded: DegradedPlan | None = None
    if not ok and allow_degrade:
        # Degraded execution = retain every original branch, tiled to the
        # device workspace; steps the board cannot take are placed on CPU host
        # (this library's CPU inference path executes the plan exactly).
        budget_dev = dev or CPU_DEVICE
        oh0, ow0 = layer.shape_domain.h_max, layer.shape_domain.w_max
        plans, placement, unsupported = _retained_tile_plan(
            layer, budget_dev, out_h=oh0, out_w=ow0, batch=batch)
        if family == Family.STATS.value:
            desc = ("retain original branches with per-request statistics binding; "
                    "no constant affine is baked")
        elif family == Family.GEOMETRY.value:
            desc = ("retain original branches because their geometry cannot be folded "
                    "into one standard convolution")
        else:
            desc = ("retain original branches with budgeted tiles; unsupported steps "
                    "run on the CPU host")
        degraded = DegradedPlan(
            strategy="retain_branches_tiled", description=desc, tile_plans=plans,
            placement=placement, unsupported=unsupported, executable=True)

    return CompileReport(
        ok=ok, device_name=dev.name if dev is not None else None,
        family=family, code=code, message=message, issues=all_blocking,
        stats_mode=stats_mode, candidate=candidate, certification=cert,
        fused_check=fused_check, branch_checks=branch_checks, degraded=degraded,
        tile_plans=tile_plans)
