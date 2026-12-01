"""Acceptance tests for convfusion: coordinate semantics, fusion commitments,
classification of failures, runtime validity guards, tiling and the captured
event scenario.

Run with the project's documented command::

    python3 -m unittest discover -s tests -v
"""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from convfusion import (  # noqa: E402
    ArtifactInvalidError, AuditLog, CaptureBundle, ConvGeometry,
    RuntimeSession, ShapeDomain, StatsBlock, build_fusion,
    certify_commitments, compile_layer, cross_correlate,
    cross_correlate_direct, execute_reference, plan_tiles, tile_conv,
)
from convfusion.errors import Code  # noqa: E402
from convfusion.fuse import embed_axis  # noqa: E402
from convfusion.scenario import run_scenario  # noqa: E402
from convfusion.spec import BranchSpec, Roi  # noqa: E402

SAMPLE_DIR = REPO_ROOT / "samples"


class ConventionTest(unittest.TestCase):
    def test_cross_correlation_not_flipped(self):
        x = np.arange(1, 10, dtype=np.float64).reshape(1, 1, 3, 3)
        w = np.zeros((1, 1, 2, 2))
        w[0, 0, 0, 0] = 1.0  # top-left tap only
        y = cross_correlate(x, w, groups=1, padding=(0, 0, 0, 0))
        # Cross-correlation keeps the kernel orientation: this selects the
        # top-left 2x2 window. A flipped convolution would select [[5,6],[8,9]].
        np.testing.assert_allclose(y[0, 0], [[1, 2], [4, 5]])
        yd = cross_correlate_direct(x, w, groups=1)
        np.testing.assert_allclose(y, yd)

    def test_output_size_and_coordinate_mapping(self):
        from convfusion.numeric import conv_output_size, map_input_coord
        self.assertEqual(conv_output_size(5, 5, 3, 3, (1, 1), (1, 1),
                                          (1, 1, 1, 1)), (5, 5))
        self.assertEqual(conv_output_size(6, 7, 3, 3, (2, 2), (1, 1),
                                          (1, 1, 1, 1)), (3, 4))
        # output oy=1, stride2, top pad1, tap ky=2, dilation2 -> 1*2-1+4=5
        self.assertEqual(map_input_coord(1, 2, 1, 2, 2), 5)

    def test_reflect_padding_matches_numpy_convention(self):
        col = np.arange(5, dtype=np.float64).reshape(1, 1, 5, 1)
        w = np.ones((1, 1, 3, 1))
        y = cross_correlate(col, w, 1, padding=(1, 1, 0, 0), edge_mode="reflect")
        # np.pad reflect length-5 pad1 -> [1,0,1,2,3,4,3]
        np.testing.assert_allclose(y[0, 0, :, 0], [1 + 0 + 1, 0 + 1 + 2,
                                                   1 + 2 + 3, 2 + 3 + 4,
                                                   3 + 4 + 3])

    def test_bias_zero_shift_does_not_leak_outside_frame(self):
        # 3x3 frame, all-one 3x3 kernel, scale=1 shift=2, bias-zero pad 1.
        x = np.ones((1, 1, 3, 3))
        stats = StatsBlock("t", np.array([[0.0, 1.0, 1.0, 2.0]]), eps=0.0)
        scale, shift = stats.affine()
        self.assertAlmostEqual(float(scale[0]), 1.0)
        self.assertAlmostEqual(float(shift[0]), 2.0)
        xa = x * scale[None, :, None, None] + shift[None, :, None, None]
        w = np.ones((1, 1, 3, 3))
        y = cross_correlate(xa, w, 1, padding=(1, 1, 1, 1), edge_mode="bias-zero")
        # Corner (0,0): only the 2x2 in-frame taps contribute; each real pixel
        # is 1+2=3; out-of-frame slots are fixed zero (not 2).
        self.assertAlmostEqual(float(y[0, 0, 0, 0]), 4 * 3.0)
        # Center (1,1): all 9 taps in frame -> 9 * 3 = 27.
        self.assertAlmostEqual(float(y[0, 0, 1, 1]), 9 * 3.0)

    def test_vectorized_engine_matches_direct_random(self):
        rng = np.random.default_rng(11)
        for groups, xshape, wshape, kw in [
            (4, (2, 4, 6, 6), (4, 1, 3, 3), dict(padding=(1, 1, 1, 1))),
            (1, (1, 4, 5, 7), (4, 4, 1, 1), dict(padding=(0, 0, 0, 0))),
            (3, (1, 6, 8, 8), (6, 2, 3, 3),
             dict(stride=(2, 2), padding=(1, 1, 1, 1))),
            (4, (1, 4, 7, 5), (4, 1, 3, 3),
             dict(dilation=(2, 2), padding=(2, 2, 2, 2))),
        ]:
            x = rng.standard_normal(xshape)
            w = rng.standard_normal(wshape)
            yv = cross_correlate(x, w, groups, **kw)
            yd = cross_correlate_direct(x, w, groups, **kw)
            self.assertLess(float(np.max(np.abs(yv - yd))), 1e-9)


class CaptureFixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = CaptureBundle(SAMPLE_DIR)
        cls.layer = cls.bundle.layer

    def test_protocol_loads(self):
        self.assertEqual([b.name for b in self.layer.branches],
                         ["spatial", "cross", "identity"])
        spatial = self.layer.branch("spatial")
        cross = self.layer.branch("cross")
        self.assertEqual(spatial.weights.shape, (4, 1, 3, 3))
        self.assertEqual(spatial.groups, 4)
        self.assertEqual(cross.weights.shape, (4, 4, 1, 1))
        self.assertEqual(cross.groups, 1)
        self.assertIsNone(self.layer.branch("identity").weights)
        self.assertEqual(self.layer.shape_domain.shapes()[0], (2, 3))
        self.assertEqual(self.layer.shape_domain.shapes()[-1], (7, 8))
        self.assertEqual(self.layer.devices["lite"].supported_groups, (4,))
        self.assertEqual(self.layer.devices["full"].supported_groups, (1, 4))
        self.assertEqual(self.layer.devices["lite"].workspace_bytes, 380)
        self.assertIn("lower", self.layer.roi_profiles)

    def test_fresh_reads_are_stable(self):
        a = self.bundle.fresh_read("input")
        b = self.bundle.fresh_read("input")
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.dtype, np.float32)


class FusionCommitmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = CaptureBundle(SAMPLE_DIR)
        cls.layer = cls.bundle.layer
        cls.x = cls.bundle.tensors["input"].astype(np.float64)
        cls.tiny = cls.bundle.tensors["tiny"].astype(np.float64)
        cls.cand = build_fusion(cls.layer, stats=cls.layer.stats["bn_lab"])

    def test_fused_kernel_encodes_all_branches(self):
        self.assertEqual(self.cand.kernel.shape, (4, 4, 3, 3))
        self.assertEqual(self.cand.bias.shape, (4,))
        # cross 1x1 + identity land at the fused center tap (1,1)
        wpoint = self.bundle.tensors["point"].astype(np.float64)
        center = self.cand.kernel[:, :, 1, 1].copy()
        for oc in range(4):
            # cross weights plus identity on the matching channel
            self.assertAlmostEqual(center[oc, oc],
                                   wpoint[oc, oc, 0, 0] + 1.0
                                   + self.bundle.tensors["depth"][oc, 0, 1, 1]
                                   * self.layer.stats["bn_lab"].affine()[0][oc],
                                   places=10)

    def test_commitment_mask_sample_is_central_3x3(self):
        roi_map = self.layer.roi_map()
        mask = self.cand.commitment_mask(5, 5, roi_map)
        expected = np.zeros((5, 5), dtype=bool)
        expected[1:4, 1:4] = True
        np.testing.assert_array_equal(mask, expected)
        self.assertEqual(int(mask.sum()), 9)

    def test_routed_output_matches_direct_reference(self):
        ref = execute_reference(self.layer, self.x,
                                stats=self.layer.stats["bn_lab"], engine="direct")
        yf = self.cand.fused_output(self.x)
        mask = self.cand.commitment_mask(5, 5)
        routed = np.where(mask[None, None], yf, ref.output)
        self.assertLess(float(np.max(np.abs(routed - ref.output))), 1e-10)
        # The folded fast values alone agree on committed positions only.
        self.assertLess(float(np.abs(yf - ref.output)[:, :, mask].max()), 1e-10)
        # Boundary corner is served by the original path and matches the
        # recorded regression value.
        self.assertAlmostEqual(float(ref.output[0, 0, 0, 0]),
                               -5.946393163729676, places=6)
        self.assertNotAlmostEqual(float(yf[0, 0, 0, 0]),
                                  float(ref.output[0, 0, 0, 0]), places=2)

    def test_tiny_shape_has_no_committed_position(self):
        ref = execute_reference(self.layer, self.tiny,
                                stats=self.layer.stats["bn_lab"], engine="direct")
        mask = self.cand.commitment_mask(2, 3)
        self.assertEqual(int(mask.sum()), 0)
        yf = self.cand.fused_output(self.tiny)
        routed = np.where(mask[None, None], yf, ref.output)
        np.testing.assert_allclose(routed, ref.output)

    def test_certification_covers_every_licensed_shape_and_boundary(self):
        report = certify_commitments(self.cand,
                                     shapes=self.layer.shape_domain.shapes(),
                                     generators=("gaussian",), tolerance=1e-7)
        self.assertTrue(report.ok, msg=report.failures)
        self.assertEqual(report.shapes_checked, 36)
        self.assertLessEqual(report.max_error, 1e-7)
        by_shape = {(c.h, c.w): c for c in report.certs}
        self.assertEqual(by_shape[(2, 3)].committed, 0)
        # Static ROI [0,4)x[0,5) clips the pure geometry region at (7,8):
        # full-window rows 1..5 intersect ROI rows 0..3 -> 3 rows;
        # full-window cols 1..6 intersect ROI cols 0..4 -> 4 cols => 12.
        self.assertEqual(by_shape[(7, 8)].committed, 12)
        # Without any ROI the geometry-only commitment covers 5 rows x 6 cols.
        no_roi = {b.name: None for b in self.layer.branches}
        geo = certify_commitments(self.cand, shapes=[(7, 8)],
                                 generators=("gaussian",), tolerance=1e-7,
                                 roi_map=no_roi)
        self.assertTrue(geo.ok)
        self.assertEqual(geo.certs[0].committed, 5 * 6)
        # every shape exercises boundary ring positions
        self.assertTrue(all(c.boundary_total > 0 for c in report.certs))

    def test_lower_roi_makes_top_row_cross_only(self):
        ref0 = execute_reference(self.layer, self.x,
                                 stats=self.layer.stats["bn_lab"],
                                 roi_profile=None, engine="direct")
        refL = execute_reference(self.layer, self.x,
                                 stats=self.layer.stats["bn_lab"],
                                 roi_profile="lower", engine="direct")
        np.testing.assert_allclose(refL.branch_outputs["cross"][..., 0:1, :],
                                   refL.output[..., 0:1, :])
        self.assertGreater(float(np.max(np.abs(
            ref0.output[..., 0:1, :] - refL.output[..., 0:1, :]))), 1e-3)
        # lower ROI on the 5x5 still leaves the same central commitment region
        mask = self.cand.commitment_mask(5, 5, self.layer.roi_map("lower"))
        self.assertEqual(int(mask.sum()), 9)

    def test_current_stats_rebind_changes_weights(self):
        cur = StatsBlock("bn_current", self.bundle.tensors["bn_current"])
        cand_cur = build_fusion(self.layer, stats=cur)
        self.assertGreater(float(np.max(np.abs(self.cand.kernel - cand_cur.kernel))), 1e-3)
        ref_cur = execute_reference(self.layer, self.x, stats=cur, engine="direct")
        mask = cand_cur.commitment_mask(5, 5)
        routed = np.where(mask[None, None], cand_cur.fused_output(self.x), ref_cur.output)
        self.assertLess(float(np.max(np.abs(routed - ref_cur.output))), 1e-10)


class CompilerClassificationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = CaptureBundle(SAMPLE_DIR)
        cls.layer = cls.bundle.layer

    def test_lite_is_device_rejection_with_degraded_tiles(self):
        report = compile_layer(self.layer, "lite", allow_degrade=True, certify=False)
        self.assertFalse(report.ok)
        self.assertEqual(report.family, "device")
        self.assertEqual(report.code, Code.GROUP_UNSUPPORTED.value)
        self.assertIsNotNone(report.degraded)
        self.assertTrue(report.degraded.executable)
        self.assertEqual(report.degraded.placement["cross"], "cpu_host")
        self.assertEqual(report.degraded.placement["spatial"], "board")
        self.assertIn("spatial", report.degraded.tile_plans)
        self.assertTrue(all(t.max_scratch() <= 380
                            for t in report.degraded.tile_plans.values()))

    def test_full_accepts_fused_artifact(self):
        report = compile_layer(self.layer, "full",
                               stats=self.layer.stats["bn_lab"],
                               allow_degrade=False, certify=False)
        self.assertTrue(report.ok, msg=report.message)
        self.assertEqual(report.family, "ok")
        self.assertIsNotNone(report.candidate)
        self.assertEqual(report.fused_check.issues, [])

    def test_geometry_stride_mismatch_is_geometry_family(self):
        layer = copy.deepcopy(self.layer)
        layer.branches[0].stride = (2, 2)  # spatial now strides differently
        report = compile_layer(layer, "full", allow_degrade=True, certify=False)
        self.assertFalse(report.ok)
        self.assertEqual(report.family, "geometry")
        self.assertEqual(report.code, Code.STRIDE_MISMATCH.value)
        self.assertIsNotNone(report.degraded)  # retain-branch fallback still executable

    def test_tap_grid_incompatibility_is_geometry_family(self):
        layer = copy.deepcopy(self.layer)
        # Force incompatible tap phases between the depthwise 3x3 (d=2,pad=1)
        # and the 1x1 cross branch on a d=2 grid with zero padding.
        layer.branch("spatial").geometry = ConvGeometry(
            dilation=(2, 2), padding=(1, 1, 1, 1), edge_mode="bias-zero",
            input_affine="bn_lab")
        layer.branch("cross").geometry = ConvGeometry(
            dilation=(2, 2), padding=(0, 0, 0, 0), edge_mode="zero")
        layer.branch("identity").geometry = ConvGeometry(
            dilation=(2, 2), padding=(0, 0, 0, 0), edge_mode="zero")
        with self.assertRaises(Exception):
            embed_axis(layer.branches, "y")
        report = compile_layer(layer, "cpu", allow_degrade=True, certify=False)
        self.assertEqual(report.family, "geometry")
        self.assertEqual(report.code, Code.TAP_NOT_EMBEDDABLE.value)

    def test_unfrozen_stats_without_binding_is_stats_family(self):
        layer = copy.deepcopy(self.layer)
        layer.stats_frozen = False
        layer.active_stats = None
        report = compile_layer(layer, "full", allow_degrade=True, certify=False)
        self.assertFalse(report.ok)
        self.assertEqual(report.family, "stats")
        self.assertEqual(report.code, Code.STATS_NOT_FROZEN.value)
        self.assertIsNotNone(report.degraded)
        with self.assertRaises(Exception):
            build_fusion(layer)

    def test_unknown_device_raises(self):
        with self.assertRaises(KeyError):
            compile_layer(self.layer, "mystery-board", certify=False)


class RuntimeGuardAndAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = CaptureBundle(SAMPLE_DIR)
        cls.layer = cls.bundle.layer
        cls.x = cls.bundle.tensors["input"]

    def _frozen_session(self):
        report = compile_layer(self.layer, "full",
                               stats=self.layer.stats["bn_lab"],
                               allow_degrade=False, certify=False)
        session = RuntimeSession(self.layer, audit_log=AuditLog())
        session.load_report(report)
        return session

    def test_stats_mismatch_rejected_before_execution(self):
        session = self._frozen_session()
        cur = self.bundle.tensors["bn_current"]
        with self.assertRaises(ArtifactInvalidError) as ctx:
            session.infer(self.x, stats=cur, image_name="bad-stats")
        codes = [i.code for i in ctx.exception.issues]
        self.assertIn(Code.STATS_MISMATCH.value, codes)
        self.assertEqual(len(session.audit.calls), 0)  # rejected call not audited

    def test_shape_domain_guard(self):
        session = self._frozen_session()
        for shape in [(1, 4, 8, 9), (1, 4, 1, 3), (3, 4, 5, 2)]:
            with self.subTest(shape=shape):
                x = np.random.default_rng(0).standard_normal(shape)
                with self.assertRaises(ArtifactInvalidError) as ctx:
                    session.infer(x, image_name="crop")
                self.assertIn(Code.SHAPE_OUTSIDE_DOMAIN.value,
                              [i.code for i in ctx.exception.issues])

    def test_happy_call_audits_weight_groups_and_mask(self):
        session = self._frozen_session()
        out = session.infer(self.x, image_name="input")
        self.assertEqual(out.mode, "routed-fused")
        audit = out.audit
        self.assertEqual(audit.fast_positions, 9)
        self.assertEqual(audit.fallback_positions, 16)
        self.assertEqual(set(audit.used_weight_groups()), {1, 4})
        self.assertIn("fused_dense", audit.used_steps())
        self.assertIn("spatial", audit.used_steps())
        self.assertIn("cross", audit.used_steps())
        self.assertIn("identity", audit.used_steps())
        # output equals the direct reference everywhere
        ref = execute_reference(self.layer, self.x,
                                stats=self.layer.stats["bn_lab"], engine="direct")
        self.assertLess(float(np.max(np.abs(out.output - ref.output))), 1e-10)

    def test_roi_switch_takes_effect_next_call(self):
        session = self._frozen_session()
        before = session.infer(self.x, image_name="v0")
        session.switch_roi("lower")
        after = session.infer(self.x, image_name="lower")
        self.assertNotEqual(before.audit.roi_fingerprint, after.audit.roi_fingerprint)
        ref_lower = execute_reference(self.layer, self.x,
                                      stats=self.layer.stats["bn_lab"],
                                      roi_profile="lower", engine="direct")
        self.assertLess(float(np.max(np.abs(after.output - ref_lower.output))), 1e-10)


class TilingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = CaptureBundle(SAMPLE_DIR)
        cls.layer = cls.bundle.layer
        cls.cand = build_fusion(cls.layer, stats=cls.layer.stats["bn_lab"])
        cls.x = cls.bundle.tensors["input"].astype(np.float64)

    def test_tiled_conv_matches_whole_and_respects_budget(self):
        h, w = 5, 5
        plan = plan_tiles("fused", out_h=h, out_w=w, channels=4, out_channels=4,
                          kernel=(3, 3), stride=(1, 1), dilation=(1, 1),
                          budget_bytes=380, itemsize=4, batch=1)
        self.assertTrue(plan.feasible)
        self.assertLessEqual(plan.max_scratch(), 380)
        y_tiled, records, uses = tile_conv(
            self.x, self.cand.kernel, 1, plan, stride=(1, 1), dilation=(1, 1),
            padding=self.cand.geometry.padding, edge_mode="zero",
            bias=self.cand.bias, step="fused_dense")
        y_whole = self.cand.fused_output(self.x)
        self.assertLess(float(np.max(np.abs(y_tiled - y_whole))), 1e-12)
        self.assertEqual(len(records), plan.tile_count)
        self.assertTrue(all(r.scratch_bytes <= 380 for r in records))
        self.assertTrue(all(u.tile_id for u in uses))
        # tiles partition the output grid exactly once
        covered = np.zeros((h, w), dtype=int)
        for t in plan.tiles:
            covered[t.oy0:t.oy1, t.ox0:t.ox1] += 1
        self.assertTrue(np.all(covered == 1))

    def test_tiny_budget_makes_plan_infeasible(self):
        plan = plan_tiles("fused", out_h=2, out_w=3, channels=4, out_channels=4,
                          kernel=(3, 3), budget_bytes=10, itemsize=4)
        self.assertFalse(plan.feasible)
        self.assertGreater(plan.min_scratch_bytes, 10)

    def test_tiled_reflect_branch_parity(self):
        b = self.layer.branch("spatial")
        x = self.x  # 2x4x5x5
        plan = plan_tiles("spatial", out_h=5, out_w=5, channels=4, out_channels=4,
                          kernel=(3, 3), budget_bytes=10_000, itemsize=4, batch=1)
        y_tiled, records, _ = tile_conv(
            x, b.weights.astype(np.float64), 4, plan, stride=b.stride,
            dilation=b.geometry.dilation, padding=b.geometry.padding,
            edge_mode="reflect", bias=None, step="spatial")
        y_whole = cross_correlate(x, b.weights, 4, stride=b.stride,
                                  dilation=b.geometry.dilation,
                                  padding=b.geometry.padding,
                                  edge_mode="reflect")
        self.assertLess(float(np.max(np.abs(y_tiled - y_whole))), 1e-12)
        self.assertTrue(records)


class ScenarioEndToEndTest(unittest.TestCase):
    def test_full_scenario_report_is_green(self):
        report = run_scenario(SAMPLE_DIR)
        failed = [c.name for c in report.checks if not c.ok]
        self.assertEqual(failed, [], msg=f"failed checks: {failed}")
        self.assertTrue(report.ok)
        # the event sequence produced audited calls and classified rejections
        self.assertGreaterEqual(len(report.audits), 10)
        codes = {code for r in report.rejections for code in r["codes"]}
        self.assertIn(Code.STATS_MISMATCH.value, codes)
        self.assertIn(Code.SHAPE_OUTSIDE_DOMAIN.value, codes)
        self.assertTrue(report.certification["ok"])
        self.assertEqual(report.certification["shapes_checked"], 36)
        # every recorded tile workspace stayed within the board scratch budget
        for call in report.tile_workspace["calls"]:
            self.assertTrue(call["all_within_budget"], call)


if __name__ == "__main__":
    unittest.main(verbosity=2)
