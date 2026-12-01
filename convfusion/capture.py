"""Load the offline capture protocol (``samples/capture.json``) into specs.

The loader mirrors :mod:`materials` (which only reads and verifies tensors) but
builds the full :class:`~convfusion.spec.LayerSpec` used by preparation and
execution.  Tensor payloads are verified against their recorded sha256 before
use, and every read is a fresh file read so callers can re-read "new images".
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .spec import (BranchSpec, ConvGeometry, DeviceProfile, LayerSpec,
                   PreservedProfile, Roi, ShapeDomain, StatsBlock)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLE_DIR = REPO_ROOT / "samples"


def read_tensor(name: str, directory: Path | str = DEFAULT_SAMPLE_DIR) -> np.ndarray:
    """Read one tensor JSON and verify shape/dtype/payload digest."""
    directory = Path(directory)
    doc = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    payload = json.dumps(doc["values"], separators=(",", ":"), allow_nan=False).encode("ascii")
    digest = hashlib.sha256(payload).hexdigest()
    if digest != doc["sha256"]:
        raise ValueError(f"tensor {name!r} payload digest mismatch")
    value = np.asarray(doc["values"], dtype=doc["dtype"])
    if tuple(value.shape) != tuple(doc["shape"]):
        raise ValueError(f"tensor {name!r} shape {value.shape} != recorded {doc['shape']}")
    return value


def load_manifest(sample_dir: Path | str = DEFAULT_SAMPLE_DIR) -> dict[str, Any]:
    return json.loads((Path(sample_dir) / "capture.json").read_text(encoding="utf-8"))


def load_all_tensors(manifest: dict[str, Any],
                     sample_dir: Path | str = DEFAULT_SAMPLE_DIR) -> dict[str, np.ndarray]:
    return {name: read_tensor(name, sample_dir) for name in manifest["tensors"]}


def build_layer_from_capture(manifest: dict[str, Any],
                             tensors: dict[str, np.ndarray] | None = None,
                             *, sample_dir: Path | str = DEFAULT_SAMPLE_DIR,
                             stats_frozen: bool = True,
                             active_stats: str = "bn_lab") -> LayerSpec:
    """Construct the LayerSpec described by a capture manifest."""
    if tensors is None:
        tensors = load_all_tensors(manifest, sample_dir)

    branches: list[BranchSpec] = []
    for row in manifest["branches"]:
        name, weights_name, groups, stride, edge_mode, roi_list = row
        geom_doc = manifest["geometry"][name]
        geometry = ConvGeometry(
            dilation=tuple(geom_doc.get("dilation", (1, 1))),
            padding=tuple(geom_doc.get("padding", (0, 0, 0, 0))),
            edge_mode=edge_mode,
            input_affine=geom_doc.get("input_affine"),
            eps=geom_doc.get("eps", 1e-5))
        weights = tensors[weights_name] if weights_name is not None else None
        role = "identity" if weights_name is None and name == "identity" else "conv"
        # Generic fallback: a branch with no weights is an identity residual.
        if weights is None:
            role = "identity"
        roi = Roi.parse(roi_list)
        branches.append(BranchSpec(
            name=name, weights=weights, groups=int(groups),
            stride=(int(stride), int(stride)), edge_mode=edge_mode, roi=roi,
            geometry=geometry, weight_name=weights_name, role=role))

    h_interval = tuple(manifest["deploy_shape"][0])
    w_interval = tuple(manifest["deploy_shape"][1])
    domain = ShapeDomain(int(h_interval[0]), int(h_interval[1]),
                         int(w_interval[0]), int(w_interval[1]))

    preserved = PreservedProfile.from_dict(manifest["preserved"])
    devices: dict[str, DeviceProfile] = {}
    for dev_name, groups in manifest["devices"].items():
        devices[dev_name] = DeviceProfile(
            name=dev_name, supported_groups=tuple(int(g) for g in groups),
            max_kernel_h=int(preserved.max_kernel[0]),
            max_kernel_w=int(preserved.max_kernel[1]),
            workspace_bytes=int(preserved.scratch_bytes),
            dtype_itemsize=4)

    stats: dict[str, StatsBlock] = {}
    for tname, arr in tensors.items():
        if arr.ndim == 2 and arr.shape[1] == 4 and tname.startswith("bn"):
            stats[tname] = StatsBlock(name=tname, values=arr, eps=1e-5)

    roi_profiles: dict[str, dict[str, Roi]] = {}
    for profile_name, profile in manifest.get("roi_profiles", {}).items():
        roi_profiles[profile_name] = {
            bname: Roi.parse(rng) for bname, rng in profile.items()}

    channels = int(tensors["input"].shape[1])
    out_channels = int(tensors["point"].shape[0])

    return LayerSpec(
        name="capture-multi-branch-layer", branches=branches, channels=channels,
        out_channels=out_channels, shape_domain=domain, devices=devices,
        preserved=preserved, stats=stats, active_stats=active_stats,
        stats_frozen=stats_frozen, roi_profiles=roi_profiles,
        default_roi_profile=None, eps=1e-5)


class CaptureBundle:
    def __init__(self, sample_dir: Path | str = DEFAULT_SAMPLE_DIR):
        self.sample_dir = Path(sample_dir)
        self.manifest = load_manifest(self.sample_dir)
        self.tensors = load_all_tensors(self.manifest, self.sample_dir)
        self.layer = build_layer_from_capture(
            self.manifest, self.tensors, sample_dir=self.sample_dir)

    def fresh_read(self, name: str) -> np.ndarray:
        """Re-read a tensor from disk (used by repeated-image validation)."""
        return read_tensor(name, self.sample_dir)
