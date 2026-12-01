"""CPU inference runtime with per-request artifact loading and routing.

A :class:`RuntimeSession` loads one prepared product (a fused routed artifact
or a degraded tiled branch plan).  Every call validates the incoming request
against the artifact's shape domain and baked statistics before any weight is
used; a stale artifact is rejected with classified issues instead of silently
producing wrong numbers.

Execution is position-routed::

    output[p] = fused_conv[p]   if p is in the certified commitment mask
              = original branches[p] otherwise

so each output position has exactly one source value: no branch is counted
twice and no residual is dropped.  Every call produces a :class:`CallAudit`
recording the weight groups/steps actually used, the routing mask and tile
workspace.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .audit import AuditLog, CallAudit, WeightUse, now_ms
from .errors import ArtifactInvalidError, Code, Issue
from .fuse import FusionCandidate
from .planner import TiledBranchExecutor, TilePlan, plan_tiles, tile_conv
from .prepare import CompileReport, DegradedPlan
from .reference import ReferenceResult, coerce_stats, execute_reference
from .spec import LayerSpec, Roi, ShapeDomain, StatsBlock


@dataclass
class LoadedArtifact:
    artifact_id: str
    candidate: FusionCandidate
    layer: LayerSpec
    shape_domain: ShapeDomain
    stats_mode: str                 # frozen | bound
    stats_fingerprint: str | None
    device_name: str | None
    workspace_bytes: int | None
    itemsize: int

    def validate_request(self, x: np.ndarray, stats: StatsBlock | None,
                         roi_fingerprint: str) -> list[Issue]:
        issues: list[Issue] = []
        if x.ndim != 4:
            issues.append(Issue(Code.WEIGHT_SHAPE.value, "runtime",
                                f"input must be NCHW, got {x.shape}"))
            return issues
        n, c, h, w = x.shape
        if c != self.layer.channels:
            issues.append(Issue(Code.CHANNEL_COUNT_MISMATCH.value, "runtime",
                                f"input channels {c} != artifact channels "
                                f"{self.layer.channels}",
                                {"input_shape": list(x.shape)}))
        if not self.shape_domain.contains(h, w):
            issues.append(Issue(
                Code.SHAPE_OUTSIDE_DOMAIN.value, "runtime",
                f"input shape H={h},W={w} is outside the artifact's licensed domain "
                f"height {self.shape_domain.h_min}..{self.shape_domain.h_max}, "
                f"width {self.shape_domain.w_min}..{self.shape_domain.w_max}; "
                f"the loaded artifact was certified only for that domain",
                {"actual": [h, w], "domain": self.shape_domain.as_dict()}))
        if stats is not None and self.stats_fingerprint is not None:
            if stats.fingerprint() != self.stats_fingerprint:
                issues.append(Issue(
                    Code.STATS_MISMATCH.value, "runtime",
                    f"request statistics {stats.name!r} fingerprint "
                    f"{stats.fingerprint()} do not match the baked affine "
                    f"{self.stats_fingerprint}; the loaded fused weights are only "
                    f"valid for the original statistics set",
                    {"request_fp": stats.fingerprint(),
                     "baked_fp": self.stats_fingerprint, "stats_name": stats.name}))
        return issues


@dataclass
class InferenceOutcome:
    output: np.ndarray
    audit: CallAudit
    reference: ReferenceResult
    mask: np.ndarray | None
    mode: str                        # routed-fused | degraded-tiled | exact
    stats: StatsBlock | None


class RuntimeSession:
    """Holds the currently loaded product and serves inference requests."""

    def __init__(self, layer: LayerSpec, *, audit_log: AuditLog | None = None,
                 name: str = "session"):
        self.layer = layer
        self.name = name
        self.audit = audit_log or AuditLog()
        self.artifact: LoadedArtifact | None = None
        self.degraded: DegradedPlan | None = None
        self.active_roi_profile: str | None = layer.default_roi_profile

    # -- loading / switching ----------------------------------------------
    def load_report(self, report: CompileReport) -> LoadedArtifact | None:
        if report.ok and report.candidate is not None:
            dev = self.layer.devices.get(report.device_name) if report.device_name else None
            art = LoadedArtifact(
                artifact_id=report.candidate.candidate_id,
                candidate=report.candidate, layer=self.layer,
                shape_domain=self.layer.shape_domain,
                stats_mode=report.stats_mode if report.stats_mode in ("frozen", "bound")
                else "frozen",
                stats_fingerprint=report.candidate.stats_fingerprint,
                device_name=report.device_name,
                workspace_bytes=dev.workspace_bytes if dev else None,
                itemsize=dev.dtype_itemsize if dev else 4)
            self.artifact = art
            self.degraded = None
            return art
        if report.degraded is not None:
            self.degraded = report.degraded
            self.artifact = None
            return None
        raise ArtifactInvalidError([Issue(
            Code.ARTIFACT_NOT_LOADED.value, "runtime",
            "compile report has neither an accepted candidate nor a degraded plan",
            {"report": report.to_dict()})])

    def load_degraded(self, plan: DegradedPlan) -> None:
        self.degraded = plan
        self.artifact = None

    def switch_roi(self, profile_name: str | None) -> str | None:
        """Select a ``roi_profiles`` entry; it applies from the next infer."""
        if profile_name is not None and profile_name not in self.layer.roi_profiles:
            raise KeyError(f"unknown roi profile {profile_name!r}; "
                           f"have {list(self.layer.roi_profiles)}")
        self.active_roi_profile = profile_name
        return profile_name

    def _roi_map(self, roi_profile: str | None) -> dict[str, Roi | None]:
        return self.layer.roi_map(roi_profile if roi_profile is not None
                                  else self.active_roi_profile)

    def _next_seq(self) -> tuple[int, str]:
        return self.audit.new_call()

    # -- fused routed inference -------------------------------------------
    def infer(self, x: np.ndarray, *, stats: Any = None,
              image_name: str | None = None, roi_profile: str | None = None,
              tiled: bool = False, notes: list[str] | None = None
              ) -> InferenceOutcome:
        if self.artifact is None:
            if self.degraded is not None:
                return self.infer_degraded(x, stats=stats, image_name=image_name,
                                           roi_profile=roi_profile, tiled=tiled,
                                           notes=notes)
            raise ArtifactInvalidError([Issue(
                Code.ARTIFACT_NOT_LOADED.value, "runtime",
                "no artifact loaded in this session; call load_report/load_degraded first")])

        art = self.artifact
        x = np.asarray(x, dtype=np.float64)
        req_stats = coerce_stats(stats, self.layer) if stats is not None else art.candidate.stats
        roi_map = self._roi_map(roi_profile)
        roi_fp = _roi_fingerprint(roi_map)
        issues = art.validate_request(x, req_stats if stats is not None else None, roi_fp)
        # When no explicit stats were passed the baked block is authoritative.
        if stats is None:
            req_stats = art.candidate.stats
        if issues:
            raise ArtifactInvalidError(issues)

        seq, call_id = self._next_seq()
        t0 = now_ms()
        h, w = x.shape[-2], x.shape[-1]

        tile_plans: dict[str, TilePlan] = {}
        tiled_executor = None
        fused_tiles: list = []
        fused_tile_uses: list[WeightUse] = []
        if tiled and art.workspace_bytes is not None:
            for b in self.layer.branches:
                if b.role == "identity":
                    continue
                oh, ow = b.geometry.output_size(h, w, b.kernel_size[0],
                                                b.kernel_size[1], b.stride)
                tile_plans[b.name] = plan_tiles(
                    b.name, out_h=oh, out_w=ow, channels=b.in_channels,
                    out_channels=b.out_channels, kernel=b.kernel_size,
                    stride=b.stride, dilation=b.geometry.dilation,
                    budget_bytes=art.workspace_bytes, itemsize=art.itemsize,
                    batch=x.shape[0])
            tiled_executor = TiledBranchExecutor(tile_plans)

        ref = execute_reference(self.layer, x, stats=req_stats, roi_map=roi_map,
                                engine="vectorized", conv_executor=tiled_executor)

        candidate = art.candidate
        fused_weight_use = WeightUse(
            step="fused_dense", weight_name=f"fused::{art.artifact_id}",
            shape=list(candidate.kernel.shape), groups=1, role="fused",
            positions=int(x.shape[0] * candidate.output_grid(h, w)[0]
                          * candidate.output_grid(h, w)[1]),
            bytes_fp32=int(candidate.kernel.size * art.itemsize))
        if tiled and art.workspace_bytes is not None:
            ohf, owf = candidate.output_grid(h, w)
            fused_plan = plan_tiles(
                "fused", out_h=ohf, out_w=owf, channels=self.layer.channels,
                out_channels=self.layer.out_channels,
                kernel=(candidate.kernel.shape[2], candidate.kernel.shape[3]),
                stride=candidate.stride, dilation=candidate.geometry.dilation,
                budget_bytes=art.workspace_bytes, itemsize=art.itemsize,
                batch=x.shape[0])
            yf, fused_tiles, fused_tile_uses = tile_conv(
                x, candidate.kernel, 1, fused_plan, stride=candidate.stride,
                dilation=candidate.geometry.dilation,
                padding=candidate.geometry.padding, edge_mode="zero",
                bias=candidate.bias, step="fused_dense",
                weight_name=f"fused::{art.artifact_id}")
            fused_uses: list[WeightUse] = [fused_weight_use, *fused_tile_uses]
        else:
            yf = candidate.fused_output(x)
            fused_uses = [fused_weight_use]

        mask = candidate.commitment_mask(h, w, roi_map)
        if yf.shape != ref.output.shape:
            raise ArtifactInvalidError([Issue(
                Code.OUTPUT_GRID_MISMATCH.value, "runtime",
                f"fused grid {yf.shape} != reference grid {ref.output.shape}",
                {})])
        output = np.where(mask[None, None, :, :], yf, ref.output)

        fast = int(mask.sum())
        total = int(mask.size)
        audit = CallAudit(
            call_id=call_id, sequence=seq, image_name=image_name,
            image_shape=list(x.shape),
            roi_profile=roi_profile if roi_profile is not None else self.active_roi_profile,
            roi_fingerprint=roi_fp,
            stats_name=req_stats.name if req_stats is not None else None,
            stats_fingerprint=req_stats.fingerprint() if req_stats is not None else None,
            stats_mode=art.stats_mode, artifact_id=art.artifact_id,
            artifact_domain=art.shape_domain.as_dict(), output_shape=list(output.shape),
            fast_positions=fast, fallback_positions=total - fast, total_positions=total,
            routed_mask=mask.astype(int).tolist(),
            weight_uses=[*fused_uses, *ref.weight_uses],
            tiles=[*fused_tiles, *ref.tiles],
            elapsed_ms=now_ms() - t0, notes=list(notes or []))
        self.audit.add(audit)
        return InferenceOutcome(output=output, audit=audit, reference=ref, mask=mask,
                               mode="routed-fused", stats=req_stats)

    # -- degraded tiled original-network path -------------------------------
    def infer_degraded(self, x: np.ndarray, *, stats: Any = None,
                       image_name: str | None = None, roi_profile: str | None = None,
                       tiled: bool = True, notes: list[str] | None = None
                       ) -> InferenceOutcome:
        if self.degraded is None:
            raise ArtifactInvalidError([Issue(
                Code.ARTIFACT_NOT_LOADED.value, "runtime",
                "session has no degraded plan")])
        plan = self.degraded
        x = np.asarray(x, dtype=np.float64)
        req_stats = coerce_stats(stats, self.layer) if stats is not None else \
            self.layer.frozen_stats()
        roi_map = self._roi_map(roi_profile)
        roi_fp = _roi_fingerprint(roi_map)
        seq, call_id = self._next_seq()
        t0 = now_ms()
        h, w = x.shape[-2], x.shape[-1]

        per_call: dict[str, TilePlan] = {}
        if tiled:
            for b in self.layer.branches:
                if b.role == "identity":
                    continue
                old = plan.tile_plans.get(b.name)
                budget = old.budget_bytes if old is not None else None
                itemsize = old.itemsize if old is not None else 4
                oh, ow = b.geometry.output_size(h, w, b.kernel_size[0],
                                                b.kernel_size[1], b.stride)
                per_call[b.name] = plan_tiles(
                    b.name, out_h=oh, out_w=ow, channels=b.in_channels,
                    out_channels=b.out_channels, kernel=b.kernel_size,
                    stride=b.stride, dilation=b.geometry.dilation,
                    budget_bytes=budget, itemsize=itemsize, batch=1)
            executor = TiledBranchExecutor(per_call)
            ref = execute_reference(self.layer, x, stats=req_stats, roi_map=roi_map,
                                    engine="vectorized", conv_executor=executor)
        else:
            ref = execute_reference(self.layer, x, stats=req_stats, roi_map=roi_map)

        oh, ow = ref.output.shape[-2:]
        total = oh * ow
        audit = CallAudit(
            call_id=call_id, sequence=seq, image_name=image_name,
            image_shape=list(x.shape),
            roi_profile=roi_profile if roi_profile is not None else self.active_roi_profile,
            roi_fingerprint=roi_fp,
            stats_name=req_stats.name if req_stats is not None else None,
            stats_fingerprint=req_stats.fingerprint() if req_stats is not None else None,
            stats_mode="dynamic" if stats is not None else "frozen",
            artifact_id=f"degraded::{plan.strategy}",
            artifact_domain=self.layer.shape_domain.as_dict(),
            output_shape=list(ref.output.shape),
            fast_positions=0, fallback_positions=total, total_positions=total,
            routed_mask=None,
            weight_uses=list(ref.weight_uses), tiles=list(ref.tiles),
            elapsed_ms=now_ms() - t0,
            notes=[*(notes or []), f"degraded strategy={plan.strategy}",
                   f"placement={plan.placement}"])
        self.audit.add(audit)
        return InferenceOutcome(output=ref.output, audit=audit, reference=ref,
                               mask=None, mode="degraded-tiled", stats=req_stats)


def _roi_fingerprint(roi_map: dict[str, Roi | None]) -> str:
    import hashlib
    h = hashlib.sha256()
    for name in sorted(roi_map):
        r = roi_map[name]
        h.update(name.encode())
        h.update(r.fingerprint().encode() if r else b"none")
    return h.hexdigest()[:16]
