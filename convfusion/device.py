"""Device support-domain and workspace checks for prepared artifacts."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from .errors import Code, Family, Issue
from .fuse import FusionCandidate
from .planner import TilePlan, plan_tiles
from .spec import BranchSpec, DeviceProfile, LayerSpec


def fused_weight_bytes(candidate: FusionCandidate, itemsize: int = 4) -> int:
    return int(candidate.kernel.size * itemsize + candidate.bias.size * itemsize)


def branch_weight_bytes(branch: BranchSpec, itemsize: int = 4) -> int:
    return branch.weight_bytes(itemsize)


@dataclass
class StepCheck:
    step: str
    kind: str                      # fused | branch
    groups: int
    kernel: tuple[int, int]
    weight_bytes: int
    group_supported: bool
    kernel_supported: bool
    tile_plan: TilePlan | None = None
    scratch_max: int = 0
    workspace_ok: bool = True
    issues: list[Issue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"step": self.step, "kind": self.kind, "groups": self.groups,
                "kernel": list(self.kernel), "weight_bytes": self.weight_bytes,
                "group_supported": self.group_supported,
                "kernel_supported": self.kernel_supported,
                "scratch_max_bytes": self.scratch_max,
                "workspace_ok": self.workspace_ok,
                "tile_plan": self.tile_plan.to_dict() if self.tile_plan else None,
                "issues": [i.to_dict() for i in self.issues]}


def check_fused(candidate: FusionCandidate, device: DeviceProfile, *,
                out_h: int | None = None, out_w: int | None = None,
                batch: int = 1, tile: bool = True) -> StepCheck:
    kh, kw = candidate.kernel.shape[2], candidate.kernel.shape[3]
    wbytes = fused_weight_bytes(candidate, device.dtype_itemsize)
    group_ok = device.supports_groups(1)
    kernel_ok = device.supports_kernel(kh, kw)
    issues: list[Issue] = []
    if not group_ok:
        issues.append(Issue(
            Code.GROUP_UNSUPPORTED.value, Family.DEVICE.value,
            f"fused standard conv uses groups=1 but device {device.name!r} accepts "
            f"groups {list(device.supported_groups)}",
            {"step": "fused", "groups": 1, "supported_groups": list(device.supported_groups)}))
    if not kernel_ok:
        issues.append(Issue(
            Code.KERNEL_UNSUPPORTED.value, Family.DEVICE.value,
            f"fused kernel {(kh, kw)} exceeds device max "
            f"({device.max_kernel_h}, {device.max_kernel_w})",
            {"kernel": [kh, kw], "max_kernel": [device.max_kernel_h, device.max_kernel_w]}))
    if device.weight_bytes is not None and wbytes > device.weight_bytes:
        issues.append(Issue(
            Code.WEIGHT_BYTES_EXCEEDED.value, Family.DEVICE.value,
            f"fused weights need {wbytes} bytes but device weight page holds "
            f"{device.weight_bytes}", {"weight_bytes": wbytes, "limit": device.weight_bytes}))

    plan = None
    scratch_max = 0
    workspace_ok = True
    if tile and out_h is not None and out_w is not None:
        plan = plan_tiles(
            "fused", out_h=out_h, out_w=out_w, channels=candidate.layer.channels,
            out_channels=candidate.layer.out_channels, kernel=(kh, kw),
            stride=candidate.stride, dilation=candidate.geometry.dilation,
            budget_bytes=device.workspace_bytes, itemsize=device.dtype_itemsize,
            batch=batch)
        scratch_max = plan.max_scratch()
        workspace_ok = plan.feasible
        if not plan.feasible:
            issues.append(Issue(
                Code.WORKSPACE_EXCEEDED.value, Family.DEVICE.value,
                f"even a 1x1 fused tile needs {plan.min_scratch_bytes} scratch bytes "
                f"but device {device.name!r} accepts {device.workspace_bytes}",
                {"min_scratch_bytes": plan.min_scratch_bytes,
                 "budget_bytes": device.workspace_bytes}))
    return StepCheck("fused", "fused", 1, (kh, kw), wbytes, group_ok, kernel_ok,
                    tile_plan=plan, scratch_max=scratch_max, workspace_ok=workspace_ok,
                    issues=issues)


def check_branch(branch: BranchSpec, device: DeviceProfile, *,
                 out_h: int | None = None, out_w: int | None = None,
                 batch: int = 1, tile: bool = True) -> StepCheck:
    kh, kw = branch.kernel_size
    wbytes = branch_weight_bytes(branch, device.dtype_itemsize)
    group_ok = device.supports_groups(branch.groups)
    kernel_ok = device.supports_kernel(kh, kw)
    issues: list[Issue] = []
    if not group_ok:
        issues.append(Issue(
            Code.GROUP_UNSUPPORTED.value, Family.DEVICE.value,
            f"branch {branch.name!r} uses groups={branch.groups} but device "
            f"{device.name!r} accepts groups {list(device.supported_groups)}",
            {"step": branch.name, "groups": branch.groups,
             "supported_groups": list(device.supported_groups)}))
    if not kernel_ok:
        issues.append(Issue(
            Code.KERNEL_UNSUPPORTED.value, Family.DEVICE.value,
            f"branch {branch.name!r} kernel {(kh, kw)} exceeds device max "
            f"({device.max_kernel_h}, {device.max_kernel_w})",
            {"step": branch.name, "kernel": [kh, kw],
             "max_kernel": [device.max_kernel_h, device.max_kernel_w]}))
    plan = None
    scratch_max = 0
    workspace_ok = True
    if tile and out_h is not None and out_w is not None and branch.role == "conv":
        # Output grid size from the branch geometry at the reference shape.
        plan = plan_tiles(
            branch.name, out_h=out_h, out_w=out_w, channels=branch.in_channels
            if branch.in_channels > 0 else layer_channels_guess(branch),
            out_channels=branch.out_channels if branch.out_channels > 0 else 0,
            kernel=(kh, kw), stride=branch.stride, dilation=branch.geometry.dilation,
            budget_bytes=device.workspace_bytes, itemsize=device.dtype_itemsize,
            batch=batch)
        scratch_max = plan.max_scratch()
        workspace_ok = plan.feasible
        if not plan.feasible:
            issues.append(Issue(
                Code.WORKSPACE_EXCEEDED.value, Family.DEVICE.value,
                f"branch {branch.name!r} 1x1 tile needs {plan.min_scratch_bytes} bytes "
                f"> device workspace {device.workspace_bytes}",
                {"step": branch.name, "min_scratch_bytes": plan.min_scratch_bytes,
                 "budget_bytes": device.workspace_bytes}))
    return StepCheck(branch.name, "branch", branch.groups, (kh, kw), wbytes,
                    group_ok, kernel_ok, tile_plan=plan, scratch_max=scratch_max,
                    workspace_ok=workspace_ok, issues=issues)


def layer_channels_guess(branch: BranchSpec) -> int:
    if branch.weights is not None:
        return int(branch.weights.shape[1]) * branch.groups
    return 0


def evaluate_layer_on_device(layer: LayerSpec, candidate: FusionCandidate | None,
                            device: DeviceProfile, *,
                            out_h: int = 0, out_w: int = 0, batch: int = 1
                            ) -> list[StepCheck]:
    checks: list[StepCheck] = []
    if candidate is not None:
        checks.append(check_fused(candidate, device, out_h=out_h or None,
                                  out_w=out_w or None, batch=batch))
    for b in layer.branches:
        checks.append(check_branch(b, device, out_h=out_h or None,
                                   out_w=out_w or None, batch=batch))
    return checks


def first_family(issues: Sequence[Issue]) -> str:
    order = {Family.GEOMETRY.value: 0, Family.STATS.value: 1, Family.DEVICE.value: 2,
             Family.CERTIFICATION.value: 3}
    families = {i.family for i in issues}
    return min(families, key=lambda f: order.get(f, 9)) if families else Family.OK.value
