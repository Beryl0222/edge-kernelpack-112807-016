"""Typed failures for convolution preparation and execution.

Every rejection carries a stable ``code`` and a ``family`` so a model
converter can distinguish geometry problems from unfrozen statistics and
board capacity/support problems.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Family(str, Enum):
    OK = "ok"
    GEOMETRY = "geometry"
    STATS = "stats"
    DEVICE = "device"
    RUNTIME = "runtime"
    CERTIFICATION = "certification"


class Code(str, Enum):
    OK = "ok"
    # geometry itself cannot be expressed as one coordinate-consistent conv
    STRIDE_MISMATCH = "geometry.stride_mismatch"
    TAP_NOT_EMBEDDABLE = "geometry.tap_not_embeddable"
    WEIGHT_SHAPE = "geometry.weight_shape"
    GROUPS_INVALID = "geometry.groups_invalid"
    CHANNEL_MISMATCH = "geometry.channel_mismatch"
    ROI_INVALID = "geometry.roi_invalid"
    EDGE_MODE_UNSUPPORTED = "geometry.edge_mode_unsupported"
    REFLECT_PAD_TOO_LARGE = "geometry.reflect_pad_too_large"
    OUTPUT_GRID_MISMATCH = "geometry.output_grid_mismatch"
    # normalization state
    STATS_NOT_FROZEN = "stats.not_frozen"
    STATS_MISSING = "stats.missing"
    STATS_MISMATCH = "stats.mismatch"
    STATS_LAYOUT = "stats.layout"
    # target board support / capacity
    GROUP_UNSUPPORTED = "device.group_unsupported"
    KERNEL_UNSUPPORTED = "device.kernel_unsupported"
    WORKSPACE_EXCEEDED = "device.workspace_exceeded"
    WEIGHT_BYTES_EXCEEDED = "device.weight_bytes_exceeded"
    # runtime artifact validity
    SHAPE_OUTSIDE_DOMAIN = "runtime.shape_outside_domain"
    CHANNEL_COUNT_MISMATCH = "runtime.channel_count_mismatch"
    ROI_VERSION_MISMATCH = "runtime.roi_version_mismatch"
    ARTIFACT_NOT_LOADED = "runtime.artifact_not_loaded"
    # evidence
    CERT_MISMATCH = "certification.mismatch"


@dataclass(frozen=True)
class Issue:
    """One machine-readable rejection/validation finding."""

    code: str
    family: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "family": self.family, "message": self.message,
                "details": self.details}


class ConvFusionError(Exception):
    """Base class for expected, classified failures."""

    code: Code = Code.OK
    family: Family = Family.OK

    def __init__(self, message: str = "", *, details: dict[str, Any] | None = None,
                 code: Code | str | None = None):
        super().__init__(message or self.code.value)
        self.message = message or self.code.value
        self.details = details or {}
        if code is not None:
            self.code = code if isinstance(code, Code) else Code(code)
        elif "code" in self.details:
            try:
                self.code = Code(self.details["code"])
            except ValueError:
                pass

    def issue(self) -> Issue:
        return Issue(self.code.value, self.family.value, self.message, dict(self.details))

    def to_dict(self) -> dict[str, Any]:
        return self.issue().to_dict()


class GeometryError(ConvFusionError):
    family = Family.GEOMETRY


class StatsError(ConvFusionError):
    family = Family.STATS


class DeviceFitError(ConvFusionError):
    family = Family.DEVICE


class ArtifactInvalidError(ConvFusionError):
    family = Family.RUNTIME

    def __init__(self, issues: list[Issue], message: str = "artifact request is invalid"):
        self.issues = issues
        codes = [i.code for i in issues]
        super().__init__(message + ": " + ",".join(codes),
                         details={"issues": [i.to_dict() for i in issues]})
        self.code = Code(codes[0]) if codes else Code.SHAPE_OUTSIDE_DOMAIN

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code.value, "family": self.family.value,
                "message": self.message, "details": self.details}


class CertificationError(ConvFusionError):
    family = Family.CERTIFICATION
    code = Code.CERT_MISMATCH
