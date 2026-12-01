"""Audit records that make every inference call inspectable.

The validation requirement is to check, for each call and each newly read
image, *which weight group actually served each output position*, the boundary
values and the tiled workspace.  These records are the evidence trail.
"""
from __future__ import annotations

import dataclasses
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class WeightUse:
    """One convolution weight set actually evaluated during a call."""

    step: str
    weight_name: str | None
    shape: list[int]
    groups: int
    role: str = "conv"
    tile_id: str | None = None
    tile_slice: list[int] | None = None  # [oy0, oy1, ox0, ox1]
    positions: int = 0                   # output positions in this tile/call
    bytes_fp32: int = 0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class TileRecord:
    """One executed output tile and its accounted workspace."""

    step: str
    tile_id: str
    out_slice: list[int]                 # [oy0, oy1, ox0, ox1] on the output grid
    tile_h: int
    tile_w: int
    scratch_bytes: int                   # accounted board-target scratch (float32)
    halo_shape: list[int] | None = None   # [C, halo_h, halo_w]
    actual_halo_bytes: int | None = None  # real NumPy halo buffer in the CPU run
    weight_uses: list[WeightUse] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        return d


@dataclass
class CallAudit:
    """Full evidence for one ``infer`` call."""

    call_id: str
    sequence: int
    image_name: str | None
    image_shape: list[int]
    roi_profile: str | None
    roi_fingerprint: str
    stats_name: str | None
    stats_fingerprint: str | None
    stats_mode: str                      # frozen | bound | dynamic
    artifact_id: str | None
    artifact_domain: dict[str, list[int]] | None
    output_shape: list[int]
    fast_positions: int = 0
    fallback_positions: int = 0
    total_positions: int = 0
    routed_mask: list[list[int]] | None = None  # 1 = fused fast, 0 = original fallback
    weight_uses: list[WeightUse] = field(default_factory=list)
    tiles: list[TileRecord] = field(default_factory=list)
    oracle_max_abs_diff: float | None = None
    elapsed_ms: float = 0.0
    notes: list[str] = field(default_factory=list)

    def used_weight_groups(self) -> list[int]:
        seen: list[int] = []
        for u in self.weight_uses:
            if u.groups not in seen:
                seen.append(u.groups)
        return seen

    def used_steps(self) -> list[str]:
        seen: list[str] = []
        for u in self.weight_uses:
            if u.step not in seen:
                seen.append(u.step)
        return seen

    def max_tile_scratch(self) -> int:
        return max((t.scratch_bytes for t in self.tiles), default=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "sequence": self.sequence,
            "image_name": self.image_name,
            "image_shape": self.image_shape,
            "roi_profile": self.roi_profile,
            "roi_fingerprint": self.roi_fingerprint,
            "stats_name": self.stats_name,
            "stats_fingerprint": self.stats_fingerprint,
            "stats_mode": self.stats_mode,
            "artifact_id": self.artifact_id,
            "artifact_domain": self.artifact_domain,
            "output_shape": self.output_shape,
            "fast_positions": self.fast_positions,
            "fallback_positions": self.fallback_positions,
            "total_positions": self.total_positions,
            "routed_mask": self.routed_mask,
            "weight_groups_used": self.used_weight_groups(),
            "steps_used": self.used_steps(),
            "weight_uses": [u.to_dict() for u in self.weight_uses],
            "tiles": [t.to_dict() for t in self.tiles],
            "max_tile_scratch_bytes": self.max_tile_scratch(),
            "oracle_max_abs_diff": self.oracle_max_abs_diff,
            "elapsed_ms": self.elapsed_ms,
            "notes": self.notes,
        }


class AuditLog:
    """Collects :class:`CallAudit` records for a session/run."""

    def __init__(self) -> None:
        self.calls: list[CallAudit] = []
        self._seq = 0

    def next_id(self) -> str:
        self._seq += 1
        return f"call-{self._seq:03d}-{uuid.uuid4().hex[:8]}"

    def new_call(self) -> tuple[int, str]:
        """Return a globally monotonic ``(sequence, call_id)`` pair."""
        self._seq += 1
        return self._seq, f"call-{self._seq:03d}-{uuid.uuid4().hex[:8]}"

    def add(self, audit: CallAudit) -> CallAudit:
        self.calls.append(audit)
        return audit

    def to_list(self) -> list[dict[str, Any]]:
        return [c.to_dict() for c in self.calls]

    def summary(self) -> dict[str, Any]:
        return {
            "calls": len(self.calls),
            "by_image": {c.image_name or "?": c.sequence for c in self.calls},
            "weight_groups_seen": sorted({g for c in self.calls for g in c.used_weight_groups()}),
            "steps_seen": sorted({s for c in self.calls for s in c.used_steps()}),
            "max_tile_scratch_bytes": max((c.max_tile_scratch() for c in self.calls), default=0),
        }


def now_ms() -> float:
    return time.perf_counter() * 1000.0
