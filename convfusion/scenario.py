"""Replay the captured arrival sequence and run the acceptance checks.

This is the end-to-end evidence driver required by the task:

* replays ``samples/capture.json`` events (freeze -> compile lite -> infer the
  real and tiny images -> switch ROI -> infer -> unfreeze -> infer with current
  stats -> compile full);
* re-reads images from disk multiple times;
* verifies every call against an independent brute-force reference;
* records which weight groups/steps and tiles actually served each call;
* proves stale shape/statistics artifacts are rejected;
* runs the full shape-domain certification and tile-parity/workspace checks.

``run_scenario`` returns a serializable :class:`ScenarioReport`; the CLI
``replay``/``validate`` commands and the unit tests both use it.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .audit import AuditLog
from .capture import CaptureBundle, DEFAULT_SAMPLE_DIR, read_tensor
from .errors import ArtifactInvalidError, ConvFusionError
from .fuse import probe_image
from .numeric import cross_correlate, cross_correlate_direct
from .prepare import compile_layer
from .reference import execute_reference
from .runtime import RuntimeSession
from .spec import StatsBlock


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScenarioReport:
    ok: bool
    checks: list[Check]
    event_replay: list[dict[str, Any]]
    audits: list[dict[str, Any]]
    compile_reports: dict[str, Any]
    rejections: list[dict[str, Any]]
    certification: dict[str, Any]
    tile_workspace: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": [c.to_dict() for c in self.checks],
            "event_replay": self.event_replay,
            "audits": self.audits,
            "compile_reports": self.compile_reports,
            "rejections": self.rejections,
            "certification": self.certification,
            "tile_workspace": self.tile_workspace,
        }


def _direct_oracle(layer, x, stats=None, roi_profile=None, roi_map=None):
    return execute_reference(layer, x, stats=stats, roi_profile=roi_profile,
                             roi_map=roi_map, engine="direct")


def _try_materials_read(name: str) -> np.ndarray | None:
    try:
        import materials  # repo root on sys.path when run from /workspace
        return materials.read(name)
    except Exception:
        return None


def engine_parity_checks() -> list[Check]:
    """Vectorized vs brute-force engine on random geometries incl. groups/dilation."""
    rng = np.random.default_rng(7)
    checks: list[Check] = []
    cases = [
        dict(x_shape=(2, 4, 6, 7), w_shape=(4, 1, 3, 3), groups=4,
             stride=(1, 1), dilation=(1, 1), padding=(1, 1, 1, 1), edge="zero"),
        dict(x_shape=(1, 4, 5, 5), w_shape=(4, 4, 1, 1), groups=1,
             stride=(1, 1), dilation=(1, 1), padding=(0, 0, 0, 0), edge="zero"),
        dict(x_shape=(1, 3, 8, 8), w_shape=(6, 1, 3, 3), groups=3,
             stride=(2, 2), dilation=(1, 1), padding=(1, 1, 1, 1), edge="zero"),
        dict(x_shape=(1, 4, 7, 6), w_shape=(4, 1, 3, 3), groups=4,
             stride=(1, 1), dilation=(2, 2), padding=(2, 2, 2, 2), edge="zero"),
        dict(x_shape=(1, 4, 5, 5), w_shape=(4, 1, 3, 3), groups=4,
             stride=(1, 1), dilation=(1, 1), padding=(1, 1, 1, 1), edge="reflect"),
    ]
    for i, c in enumerate(cases):
        x = rng.standard_normal(c["x_shape"])
        w = rng.standard_normal(c["w_shape"])
        kw = dict(stride=c["stride"], dilation=c["dilation"], padding=c["padding"],
                  edge_mode=c["edge"])
        yv = cross_correlate(x, w, c["groups"], **kw)
        yd = cross_correlate_direct(x, w, c["groups"], **kw)
        err = float(np.max(np.abs(yv - yd)))
        checks.append(Check(
            f"engine-parity-{i}", err < 1e-9,
            f"{c['edge']} g={c['groups']} stride={c['stride']} dil={c['dilation']} "
            f"shapes {yv.shape} max|vec-direct|={err:.2e}",
            {"max_err": err, "output_shape": list(yv.shape)}))
    return checks


def run_scenario(sample_dir: str | Path | None = None, *,
                 write_json: str | Path | None = None) -> ScenarioReport:
    sample_dir = Path(sample_dir) if sample_dir else DEFAULT_SAMPLE_DIR
    bundle = CaptureBundle(sample_dir)
    layer = bundle.layer
    log = AuditLog()
    checks: list[Check] = []
    events: list[dict[str, Any]] = []
    rejections: list[dict[str, Any]] = []
    compile_reports: dict[str, Any] = {}
    tile_workspace: dict[str, Any] = {"calls": []}

    def record(name: str, ok: bool, detail: str = "", **data) -> bool:
        checks.append(Check(name, bool(ok), detail, data))
        return bool(ok)

    # ------------------------------------------------------------------ 0. load
    record("capture-load-and-digest",
           bundle.tensors["input"].shape == (2, 4, 5, 5)
           and bundle.tensors["tiny"].shape == (1, 4, 2, 3)
           and set(layer.devices) == {"lite", "full"},
           f"branches={[b.name for b in layer.branches]} devices={list(layer.devices)} "
           f"domain={layer.shape_domain.as_dict()}")

    # ------------------------------------------------- 1. freeze + compile lite
    layer.stats_frozen = True
    layer.active_stats = "bn_lab"
    lite = compile_layer(layer, "lite", allow_degrade=True, certify=True,
                         tolerance=1e-7)
    compile_reports["lite"] = lite.to_dict()
    cert = lite.certification
    cert_summary = {
        "ok": cert.ok if cert else None,
        "tolerance": cert.tolerance if cert else None,
        "shapes_checked": cert.shapes_checked if cert else 0,
        "images_checked": cert.images_checked if cert else 0,
        "max_error": cert.max_error if cert else None,
        "per_shape_committed": [
            {"h": c.h, "w": c.w, "gen": c.generator, "committed": c.committed,
             "total": c.total, "max_err": c.max_err_committed,
             "boundary_committed": c.boundary_committed}
            for c in (cert.certs if cert else [])],
    }
    record("lite-classified-device-failure",
           (not lite.ok) and lite.family == "device"
           and lite.code == "device.group_unsupported",
           f"family={lite.family} code={lite.code} message={lite.message}",
           issues=[i.to_dict() for i in lite.issues])
    record("lite-degraded-tiled-plan-executable",
           lite.degraded is not None and lite.degraded.executable
           and lite.degraded.strategy == "retain_branches_tiled"
           and lite.degraded.placement.get("cross") == "cpu_host"
           and lite.degraded.placement.get("spatial") == "board",
           f"placement={lite.degraded.placement if lite.degraded else None}")
    record("full-domain-certification",
           cert is not None and cert.ok and cert.max_error <= 1e-7
           and cert.shapes_checked == 36 and cert.images_checked == 72,
           f"shapes={cert.shapes_checked if cert else 0} images="
           f"{cert.images_checked if cert else 0} max_err={cert.max_error:.2e}"
           if cert else "no cert")
    tiny_cert = [c for c in cert.certs if c.h == 2 and c.w == 3 and c.generator.startswith("gaussian")]
    record("minimum-shape-has-no-fast-position",
           bool(tiny_cert) and tiny_cert[0].committed == 0,
           f"tiny(2,3) committed={tiny_cert[0].committed if tiny_cert else '?'} "
           f"(3x3 neighborhood cannot be fully in frame)")
    central = [c for c in cert.certs if c.h == 5 and c.w == 5
               and c.generator.startswith("gaussian")][0]
    record("sample-shape-commitment-is-central-3x3", central.committed == 9,
           f"(5,5) committed={central.committed} max_err={central.max_err_committed:.2e}")
    events.append({"index": 0, "event": ["freeze", "bn_lab"], "status": "applied",
                   "stats_frozen": True})
    events.append({"index": 1, "event": ["compile", "lite"],
                   "status": "rejected-with-degradation",
                   "family": lite.family, "code": lite.code,
                   "degraded_strategy": lite.degraded.strategy if lite.degraded else None})

    # ------------------------------------------- 2. lite degraded infer: input
    lite_session = RuntimeSession(layer, audit_log=log, name="lite-board-plan")
    lite_session.load_report(lite)
    x_input = bundle.fresh_read("input")  # fresh disk read #1
    out_lite_in = lite_session.infer_degraded(
        x_input, stats=None, image_name="input", tiled=True,
        notes=["capture event infer input under lite degraded tile plan"])
    oracle_in = _direct_oracle(layer, x_input, stats=layer.stats["bn_lab"])
    err_in = float(np.max(np.abs(out_lite_in.output - oracle_in.output)))
    out_lite_in.audit.oracle_max_abs_diff = err_in
    record("lite-infer-input-matches-direct-reference", err_in < 1e-8,
           f"max|tiled-degraded - direct|={err_in:.2e}")
    a_in = out_lite_in.audit
    record("lite-input-audit-weight-groups",
           set(a_in.used_weight_groups()) == {1, 4}
           and set(a_in.used_steps()) == {"spatial", "cross", "identity"},
           f"groups={a_in.used_weight_groups()} steps={a_in.used_steps()} "
           f"tile_calls={len(a_in.tiles)}")
    max_scratch_in = a_in.max_tile_scratch()
    tile_workspace["calls"].append({"call": a_in.call_id, "image": "input",
                                    "tiles": len(a_in.tiles),
                                    "max_scratch_bytes": max_scratch_in,
                                    "budget_bytes": 380,
                                    "all_within_budget": max_scratch_in <= 380})
    record("lite-input-tile-workspace-within-380", max_scratch_in <= 380 and a_in.tiles,
           f"tiles={len(a_in.tiles)} max_scratch={max_scratch_in}B budget=380B")
    # boundary regression anchor (computed independently by the direct oracle)
    anchor = float(oracle_in.output[0, 0, 0, 0])
    record("boundary-anchor-0000", abs(anchor - (-5.946393163729676)) < 1e-6,
           f"direct reference Y[0,0,0,0]={anchor:.12f} (regression -5.946393163729676)")
    events.append({"index": 2, "event": ["infer", "input"], "status": "ok-degraded-tiled",
                   "call_id": a_in.call_id, "oracle_max_abs_diff": err_in,
                   "tiles": len(a_in.tiles), "max_scratch_bytes": max_scratch_in})

    # ------------------------------------------------ 3. lite infer: tiny
    x_tiny = bundle.fresh_read("tiny")
    out_lite_tiny = lite_session.infer_degraded(
        x_tiny, stats=None, image_name="tiny", tiled=True,
        notes=["minimum licensed shape 2x3"])
    oracle_tiny = _direct_oracle(layer, x_tiny, stats=layer.stats["bn_lab"])
    err_tiny = float(np.max(np.abs(out_lite_tiny.output - oracle_tiny.output)))
    out_lite_tiny.audit.oracle_max_abs_diff = err_tiny
    a_tiny = out_lite_tiny.audit
    max_scratch_tiny = a_tiny.max_tile_scratch()
    tile_workspace["calls"].append({"call": a_tiny.call_id, "image": "tiny",
                                    "tiles": len(a_tiny.tiles),
                                    "max_scratch_bytes": max_scratch_tiny,
                                    "budget_bytes": 380,
                                    "all_within_budget": max_scratch_tiny <= 380})
    record("lite-infer-tiny-matches-direct-reference", err_tiny < 1e-8,
           f"max diff={err_tiny:.2e}; tiny uses {len(a_tiny.tiles)} tiles, "
           f"max scratch={max_scratch_tiny}B")
    record("tiny-boundary-all-fallback", a_tiny.fast_positions == 0
           and a_tiny.fallback_positions == 6,
           f"fast={a_tiny.fast_positions} fallback={a_tiny.fallback_positions}")
    events.append({"index": 3, "event": ["infer", "tiny"], "status": "ok-degraded-tiled",
                   "call_id": a_tiny.call_id, "oracle_max_abs_diff": err_tiny})

    # ------------------------------------------------ 4. switch-roi lower
    lite_session.switch_roi("lower")
    x_input_2 = bundle.fresh_read("input")  # fresh disk read #2
    out_lower = lite_session.infer_degraded(
        x_input_2, stats=None, image_name="input", roi_profile="lower", tiled=True,
        notes=["after switch-roi lower, effective from this infer"])
    oracle_lower = _direct_oracle(layer, x_input_2, stats=layer.stats["bn_lab"],
                                  roi_profile="lower")
    err_lower = float(np.max(np.abs(out_lower.output - oracle_lower.output)))
    out_lower.audit.oracle_max_abs_diff = err_lower
    a_lower = out_lower.audit
    # Under 'lower', spatial+identity ROI start at y=1 => output row y=0 is cross only.
    cross_lower_row0 = oracle_lower.branch_outputs["cross"][..., 0:1, :]
    row0 = out_lower.output[..., 0:1, :]
    row0_cross_only = float(np.max(np.abs(row0 - cross_lower_row0)))
    changed_at_top = float(np.max(np.abs(out_lower.output[..., 0:1, :]
                                         - out_lite_in.output[..., 0:1, :])))
    record("switch-roi-applies-next-infer", err_lower < 1e-8
           and row0_cross_only < 1e-10 and changed_at_top > 1e-3,
           f"lower roi fp={a_lower.roi_fingerprint} vs v0 fp={a_in.roi_fingerprint}; "
           f"row0-vs-cross={row0_cross_only:.2e}; row0 changed vs previous={changed_at_top:.4f}")
    record("roi-audit-fingerprint-changed",
           a_lower.roi_fingerprint != a_in.roi_fingerprint,
           f"v0={a_in.roi_fingerprint} lower={a_lower.roi_fingerprint}")
    events.append({"index": 4, "event": ["switch-roi", "lower"], "status": "applied"})
    events.append({"index": 5, "event": ["infer", "input"], "status": "ok-roi-lower",
                   "call_id": a_lower.call_id, "oracle_max_abs_diff": err_lower,
                   "roi_fp": a_lower.roi_fingerprint})

    # --------------------------- 5. frozen full routed artifact (fast+fallback)
    full_frozen = compile_layer(layer, "full", stats=layer.stats["bn_lab"],
                                allow_degrade=False, certify=False)
    compile_reports["full-frozen"] = full_frozen.to_dict()
    record("full-device-accepts-fused", full_frozen.ok and full_frozen.family == "ok"
           and full_frozen.candidate is not None,
           f"device=full issues={[i.code for i in full_frozen.issues]}")
    route_session = RuntimeSession(layer, audit_log=log, name="full-routed-frozen")
    route_session.load_report(full_frozen)

    x_r1 = bundle.fresh_read("input")  # fresh disk read #3
    r_in = route_session.infer(x_r1, image_name="input-routed")
    oracle_r_in = _direct_oracle(layer, x_r1, stats=layer.stats["bn_lab"])
    err_r_in = float(np.max(np.abs(r_in.output - oracle_r_in.output)))
    r_in.audit.oracle_max_abs_diff = err_r_in
    record("routed-input-matches-direct-every-position", err_r_in < 1e-7,
           f"routed vs direct max diff={err_r_in:.2e}; fast={r_in.audit.fast_positions} "
           f"fallback={r_in.audit.fallback_positions}")
    expected_central = np.zeros((5, 5), dtype=bool)
    expected_central[1:4, 1:4] = True
    mask_exact = r_in.mask is not None and np.array_equal(r_in.mask, expected_central)
    record("routed-mask-central-3x3", r_in.audit.fast_positions == 9
           and r_in.audit.fallback_positions == 16 and mask_exact,
           f"mask=\n{np.asarray(r_in.audit.routed_mask, dtype=int)}")
    groups_r = set(r_in.audit.used_weight_groups())
    record("routed-audit-uses-fused-g1-and-branch-g4",
           groups_r == {1, 4} and "fused_dense" in r_in.audit.used_steps(),
           f"groups={r_in.audit.used_weight_groups()} steps={r_in.audit.used_steps()}")

    # ----------------------- 5b. tiled routed pass on the initial ROI shape --
    r_tiled = route_session.infer(bundle.fresh_read("input"),
                                  image_name="input-routed-tiled", tiled=True)
    err_tile_route = float(np.max(np.abs(r_tiled.output - r_in.output)))
    oracle_tile = _direct_oracle(layer, bundle.fresh_read("input"),
                                 stats=layer.stats["bn_lab"])
    err_tile_oracle = float(np.max(np.abs(r_tiled.output - oracle_tile.output)))
    tile_steps = {t.step: sum(1 for x in r_tiled.audit.tiles if x.step == t.step)
                  for t in r_tiled.audit.tiles}
    tile_max = r_tiled.audit.max_tile_scratch()
    tile_workspace["calls"].append({"call": r_tiled.audit.call_id,
                                    "image": "input-routed-tiled",
                                    "tiles": len(r_tiled.audit.tiles),
                                    "tiles_by_step": tile_steps,
                                    "max_scratch_bytes": tile_max,
                                    "budget_bytes": 380,
                                    "all_within_budget": tile_max <= 380})
    record("routed-tiled-parity-and-workspace",
           err_tile_route < 1e-9 and err_tile_oracle < 1e-7
           and tile_steps.get("fused_dense", 0) > 0 and tile_max <= 380,
           f"tiled-vs-whole={err_tile_route:.2e} tiled-vs-direct={err_tile_oracle:.2e} "
           f"tiles={len(r_tiled.audit.tiles)} by_step={tile_steps} max_scratch={tile_max}B")

    r_tiny = route_session.infer(bundle.fresh_read("tiny"), image_name="tiny-routed")
    oracle_r_tiny = _direct_oracle(layer, bundle.fresh_read("tiny"),
                                   stats=layer.stats["bn_lab"])
    err_r_tiny = float(np.max(np.abs(r_tiny.output - oracle_r_tiny.output)))
    r_tiny.audit.oracle_max_abs_diff = err_r_tiny
    record("routed-tiny-all-edge-fallback",
           err_r_tiny < 1e-7 and r_tiny.audit.fast_positions == 0
           and r_tiny.audit.fallback_positions == 6,
           f"diff={err_r_tiny:.2e} fast={r_tiny.audit.fast_positions}")

    route_session.switch_roi("lower")
    r_lower = route_session.infer(bundle.fresh_read("input"), image_name="input-routed-lower",
                                   roi_profile="lower")
    oracle_r_lower = _direct_oracle(layer, bundle.fresh_read("input"),
                                    stats=layer.stats["bn_lab"], roi_profile="lower")
    err_r_lower = float(np.max(np.abs(r_lower.output - oracle_r_lower.output)))
    r_lower.audit.oracle_max_abs_diff = err_r_lower
    record("routed-lower-roi-matches-direct", err_r_lower < 1e-7
           and r_lower.audit.fast_positions == 9,
           f"diff={err_r_lower:.2e} fast={r_lower.audit.fast_positions} "
           f"roi_fp={r_lower.audit.roi_fingerprint}")

    # --------------------------------------------- 7. unfreeze + stale guards
    layer.stats_frozen = False
    layer.active_stats = None
    lab_stale = compile_layer(layer, "full", stats=layer.stats["bn_lab"],
                              allow_degrade=False, certify=False)
    stale_session = RuntimeSession(layer, audit_log=log, name="stale-lab-artifact")
    stale_session.load_report(lab_stale)
    x_cur = bundle.fresh_read("input")
    bn_cur = bundle.fresh_read("bn_current")
    stale_stats_rejection = _expect_rejection(
        lambda: stale_session.infer(x_cur, stats=bn_cur, image_name="stale-stats"),
        "stats.mismatch", rejections, "lab-artifact-with-current-stats")
    bad_hw = probe_image(8, 9, seed=11, batch=1, channels=4)
    stale_shape_rej = _expect_rejection(
        lambda: stale_session.infer(bad_hw, image_name="crop-8x9-out-of-domain"),
        "runtime.shape_outside_domain", rejections, "crop-8x9")
    bad_hw2 = probe_image(1, 3, seed=12, batch=1, channels=4)
    stale_shape_rej2 = _expect_rejection(
        lambda: stale_session.infer(bad_hw2, image_name="crop-1x3-out-of-domain"),
        "runtime.shape_outside_domain", rejections, "crop-1x3")
    record("stale-stats-artifact-rejected", stale_stats_rejection,
           "lab-baked fused artifact refuses bn_current instead of using wrong constants")
    record("stale-shape-artifact-rejected", stale_shape_rej and stale_shape_rej2,
           "out-of-domain crops (8x9 and 1x3) are rejected by the loaded artifact")
    events.append({"index": 6, "event": ["unfreeze", "bn_lab"], "status": "applied"})
    events.append({"index": 7, "event": ["infer", "input", "bn_current"],
                   "status": "stale-lab-rejected-then-rebound"})

    # --------------------------- 8. request-bound full compile + current infer
    cur_report = compile_layer(layer, "full", stats=bn_cur, allow_degrade=True,
                               certify=False)
    compile_reports["full-current"] = cur_report.to_dict()
    cur_session = RuntimeSession(layer, audit_log=log, name="full-current-stats")
    cur_session.load_report(cur_report)
    x_cur2 = bundle.fresh_read("input")
    r_cur = cur_session.infer(x_cur2, image_name="input+bn_current")
    oracle_cur = _direct_oracle(layer, x_cur2, stats=StatsBlock("bn_current", bn_cur))
    err_cur = float(np.max(np.abs(r_cur.output - oracle_cur.output)))
    r_cur.audit.oracle_max_abs_diff = err_cur
    lab_k = full_frozen.candidate.kernel
    cur_k = cur_report.candidate.kernel
    kernel_rebind_diff = float(np.max(np.abs(lab_k - cur_k)))
    record("current-stats-bound-fusion-correct", cur_report.ok and err_cur < 1e-7
           and kernel_rebind_diff > 1e-3,
           f"current-stats routed vs direct={err_cur:.2e}; fused kernel changed "
           f"max|K_lab-K_cur|={kernel_rebind_diff:.4f}")
    events.append({"index": 8, "event": ["infer", "input", "bn_current"],
                   "status": "ok-request-stats", "call_id": r_cur.audit.call_id,
                   "oracle_max_abs_diff": err_cur})

    # dynamic degraded path with per-request stats through the lite tile plan
    dyn_session = RuntimeSession(layer, audit_log=log, name="dynamic-degraded")
    dyn_session.load_degraded(lite.degraded)
    r_dyn = dyn_session.infer_degraded(bundle.fresh_read("input"), stats=bn_cur,
                                       image_name="input-current-dynamic-tiled",
                                       tiled=True)
    err_dyn = float(np.max(np.abs(r_dyn.output - oracle_cur.output)))
    r_dyn.audit.oracle_max_abs_diff = err_dyn
    record("unfrozen-degraded-tiled-with-request-stats", err_dyn < 1e-8,
           f"dynamic tiled branches with bn_current vs direct={err_dyn:.2e}; "
           f"tiles={len(r_dyn.audit.tiles)}")
    events.append({"index": 9, "event": ["compile", "full"],
                   "status": "accepted-bound-current-stats",
                   "family": cur_report.family, "code": cur_report.code})

    # --------------------------------------------- 9. repeated fresh reads
    reads = [bundle.fresh_read("input") for _ in range(3)]
    fresh_consistent = all(np.array_equal(reads[0], r) for r in reads[1:])
    mat = _try_materials_read("input")
    materials_consistent = mat is not None and np.array_equal(mat, reads[0])
    # route_session still has the 'lower' ROI active from the earlier switch.
    r_again = route_session.infer(bundle.fresh_read("input"), image_name="input-re-read")
    repeat_exact = float(np.max(np.abs(r_again.output - r_lower.output)))
    record("multiple-fresh-reads-consistent",
           fresh_consistent and materials_consistent and repeat_exact < 1e-12,
           f"3 disk re-reads equal={fresh_consistent}; materials.read agrees="
           f"{materials_consistent}; repeated lower-roi routed call max diff="
           f"{repeat_exact:.2e}")

    # ------------------------------------------------- 10. engine parity suite
    for chk in engine_parity_checks():
        checks.append(chk)
    record("engine-parity-suite", all(c.ok for c in checks if c.name.startswith("engine-parity")),
           "vectorized vs brute-force across groups/stride/dilation/reflect")

    # ------------------------------------------------------------- finalize
    all_ok = all(c.ok for c in checks)
    report = ScenarioReport(
        ok=all_ok, checks=checks, event_replay=events,
        audits=log.to_list(), compile_reports=compile_reports,
        rejections=rejections, certification=cert_summary,
        tile_workspace=tile_workspace)
    if write_json is not None:
        Path(write_json).write_text(json.dumps(report.to_dict(), ensure_ascii=False,
                                               indent=2, default=str),
                                    encoding="utf-8")
    return report


def _expect_rejection(fn, expected_code: str, rejections: list[dict], label: str) -> bool:
    try:
        fn()
    except ArtifactInvalidError as exc:
        codes = [i.code for i in exc.issues]
        entry = {"label": label, "expected": expected_code, "codes": codes,
                 "issues": [i.to_dict() for i in exc.issues]}
        rejections.append(entry)
        return expected_code in codes
    except ConvFusionError as exc:
        rejections.append({"label": label, "expected": expected_code,
                           "codes": [exc.code.value], "message": exc.message})
        return exc.code.value == expected_code
    rejections.append({"label": label, "expected": expected_code, "codes": [],
                       "message": "no rejection raised"})
    return False


def print_report(report: ScenarioReport) -> None:
    print("=" * 78)
    print("多支路卷积制备与执行 —— 采集场景回放与校验")
    print("=" * 78)
    for c in report.checks:
        mark = "PASS" if c.ok else "FAIL"
        print(f"[{mark}] {c.name}: {c.detail}")
    print("-" * 78)
    print(f"checks={len(report.checks)} passed={sum(c.ok for c in report.checks)} "
          f"failed={sum(not c.ok for c in report.checks)}")
    print(f"infer calls audited={len(report.audits)}")
    print(f"weight groups seen="
          f"{sorted({g for a in report.audits for g in a['weight_groups_used']})}")
    print(f"steps seen={sorted({s for a in report.audits for s in a['steps_used']})}")
    print(f"rejections recorded={len(report.rejections)}")
    for r in report.rejections:
        print(f"  - rejection {r['label']}: {r['codes']}")
    cert = report.certification
    print(f"certification: ok={cert['ok']} shapes={cert['shapes_checked']} "
          f"images={cert['images_checked']} max_err={cert['max_error']:.3e}")
    print("tile workspace calls:")
    for t in report.tile_workspace["calls"]:
        print(f"  - {t['image']:24s} tiles={t['tiles']:3d} "
              f"max_scratch={t['max_scratch_bytes']:4d}B budget={t['budget_bytes']}B "
              f"within={t['all_within_budget']}")
    print("=" * 78)
    print("OVERALL:", "OK" if report.ok else "FAILED")
