"""convfusion — prepare, certify and execute multi-branch convolution layers.

Public entry points
-------------------
* :func:`convfusion.compile_layer` — converter API: fold branches, certify the
  per-position commitments over the allowed shape domain, and classify
  geometry / stats / device failures with optional tiled degradation.
* :class:`convfusion.RuntimeSession` — CPU inference runtime with per-request
  artifact validity checks and position-routed fast-fused / original-fallback
  execution plus call audits.
* :func:`convfusion.execute_reference` — exact original-branch CPU reference.
* :func:`convfusion.build_fusion`, :func:`convfusion.certify_commitments` —
  lower-level folding and full-domain certification.
* :func:`convfusion.load_capture_layer` — load the ``samples/capture.json``
  fixture protocol.

The package only depends on NumPy.
"""
from __future__ import annotations

from .audit import AuditLog, CallAudit, TileRecord, WeightUse
from .capture import (CaptureBundle, build_layer_from_capture, load_all_tensors,
                     load_manifest, read_tensor)
from .device import (StepCheck, check_branch, check_fused,
                     evaluate_layer_on_device, fused_weight_bytes)
from .errors import (ArtifactInvalidError, CertificationError, Code,
                     ConvFusionError, DeviceFitError, Family, GeometryError,
                     Issue, StatsError)
from .fuse import (AxisEmbedding, CertificationReport, FusionCandidate,
                   FusionContribution, ShapeCert, build_fusion,
                   certify_commitments, embed_axis, probe_image)
from .numeric import (apply_affine, bn_affine_params, conv_output_size,
                      cross_correlate, cross_correlate_direct, edge_pad,
                      map_input_coord, max_abs_diff)
from .planner import Tile, TilePlan, TiledBranchExecutor, plan_tiles, tile_conv
from .prepare import CPU_DEVICE, CompileReport, DegradedPlan, compile_layer
from .reference import (ReferenceResult, execute_reference, coerce_stats,
                        mask_roi)
from .runtime import InferenceOutcome, LoadedArtifact, RuntimeSession
from .spec import (BranchSpec, ConvGeometry, DeviceProfile, LayerSpec,
                   PreservedProfile, Roi, ShapeDomain, StatsBlock)

__version__ = "1.0.0"

__all__ = [
    # spec
    "BranchSpec", "ConvGeometry", "DeviceProfile", "LayerSpec",
    "PreservedProfile", "Roi", "ShapeDomain", "StatsBlock",
    # errors
    "Code", "Family", "Issue", "ConvFusionError", "GeometryError",
    "StatsError", "DeviceFitError", "ArtifactInvalidError", "CertificationError",
    # numeric
    "bn_affine_params", "apply_affine", "conv_output_size", "map_input_coord",
    "edge_pad", "cross_correlate", "cross_correlate_direct", "max_abs_diff",
    # reference
    "execute_reference", "coerce_stats", "mask_roi", "ReferenceResult",
    # fusion
    "build_fusion", "certify_commitments", "FusionCandidate", "FusionContribution",
    "AxisEmbedding", "CertificationReport", "ShapeCert", "embed_axis", "probe_image",
    # device / tiling
    "check_fused", "check_branch", "evaluate_layer_on_device", "fused_weight_bytes",
    "StepCheck", "TilePlan", "Tile", "TiledBranchExecutor", "plan_tiles", "tile_conv",
    # compiler
    "compile_layer", "CompileReport", "DegradedPlan", "CPU_DEVICE",
    # runtime / audit
    "RuntimeSession", "LoadedArtifact", "InferenceOutcome", "AuditLog",
    "CallAudit", "WeightUse", "TileRecord",
    # capture
    "CaptureBundle", "build_layer_from_capture", "load_manifest",
    "load_all_tensors", "read_tensor",
    "load_capture_layer",
]


def load_capture_layer(sample_dir: str | None = None):
    """Convenience: load the shipped capture fixture into a :class:`LayerSpec`."""
    bundle = CaptureBundle(sample_dir) if sample_dir else CaptureBundle()
    return bundle.layer, bundle
