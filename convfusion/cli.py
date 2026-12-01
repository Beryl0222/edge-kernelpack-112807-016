"""Command line interface for convfusion.

Examples
--------
python3 -m convfusion inspect
python3 -m convfusion compile --device lite
python3 -m convfusion compile --device full --stats bn_current --json /tmp/full.json
python3 -m convfusion replay
python3 -m convfusion validate --json validation_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .capture import CaptureBundle, DEFAULT_SAMPLE_DIR
from .prepare import compile_layer
from .scenario import print_report, run_scenario


def _cmd_inspect(args: argparse.Namespace) -> int:
    bundle = CaptureBundle(args.sample_dir or DEFAULT_SAMPLE_DIR)
    layer = bundle.layer
    print(f"layer: {layer.name}")
    print(f"channels={layer.channels} out_channels={layer.out_channels}")
    print(f"shape domain: H[{layer.shape_domain.h_min},{layer.shape_domain.h_max}] "
          f"W[{layer.shape_domain.w_min},{layer.shape_domain.w_max}] "
          f"({len(layer.shape_domain.shapes())} licensed shapes)")
    print(f"devices: " + ", ".join(
        f"{n}(groups={d.supported_groups},max_kernel={d.max_kernel_h}x{d.max_kernel_w},"
        f"workspace={d.workspace_bytes}B)" for n, d in layer.devices.items()))
    if layer.preserved:
        print(f"preserved fallback footprint: groups={layer.preserved.groups} "
              f"max_kernel={layer.preserved.max_kernel} scratch={layer.preserved.scratch_bytes}B")
    print("branches:")
    for b in layer.branches:
        g = b.geometry
        wshape = None if b.weights is None else list(b.weights.shape)
        print(f"  - {b.name:9s} role={b.role:8s} weights={b.weight_name} shape={wshape} "
              f"groups={b.groups} stride={b.stride} edge={b.edge_mode:9s} "
              f"dilation={g.dilation} padding={g.padding} affine={g.input_affine} "
              f"roi={b.roi.tuple() if b.roi else None}")
    print("stats blocks:")
    for name, st in layer.stats.items():
        print(f"  - {name}: {st.summary()}")
    print("roi profiles:", list(layer.roi_profiles))
    for pname, prof in layer.roi_profiles.items():
        print(f"  * {pname}: " + ", ".join(f"{k}={r.tuple()}" for k, r in prof.items()))
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    bundle = CaptureBundle(args.sample_dir or DEFAULT_SAMPLE_DIR)
    layer = bundle.layer
    stats = None
    if args.stats:
        if args.stats in layer.stats:
            stats = layer.stats[args.stats]
        else:
            import numpy as np
            from .capture import read_tensor
            stats = read_tensor(args.stats, args.sample_dir or DEFAULT_SAMPLE_DIR)
    report = compile_layer(
        layer, args.device, stats=stats, allow_degrade=not args.no_degrade,
        certify=not args.no_certify, tolerance=args.tolerance)
    doc = report.to_dict()
    if args.json:
        Path(args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=2,
                                              default=str), encoding="utf-8")
        print(f"wrote {args.json}")
    print(json.dumps({k: v for k, v in doc.items()
                      if k not in ("certification", "branch_checks", "fused_check",
                                    "degraded", "tile_plans", "contributions")},
                     ensure_ascii=False, indent=2, default=str))
    if report.certification:
        c = report.certification
        print(f"certification ok={c.ok} shapes={c.shapes_checked} "
              f"images={c.images_checked} max_err={c.max_error:.3e}")
    if report.degraded:
        print(f"degraded plan: {report.degraded.strategy} -> "
              f"placement={report.degraded.placement}")
    print("RESULT:", "ACCEPTED" if report.ok else
          f"REJECTED family={report.family} code={report.code} "
          f"(degraded executable={report.executable})")
    return 0 if report.ok or report.executable else 2


def _cmd_replay(args: argparse.Namespace) -> int:
    report = run_scenario(args.sample_dir or DEFAULT_SAMPLE_DIR,
                         write_json=args.json)
    print_report(report)
    if args.json:
        print(f"full JSON report: {args.json}")
    return 0 if report.ok else 1


def _cmd_validate(args: argparse.Namespace) -> int:
    report = run_scenario(args.sample_dir or DEFAULT_SAMPLE_DIR,
                          write_json=args.json or "validation_report.json")
    print_report(report)
    out = args.json or "validation_report.json"
    print(f"validation JSON written to {out}")
    return 0 if report.ok else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="convfusion",
                                description="Multi-branch convolution fusion preparation "
                                            "and CPU execution with boundary commitments.")
    p.add_argument("--sample-dir", default=None, help="directory containing capture.json")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("inspect", help="print parsed capture protocol")

    pc = sub.add_parser("compile", help="compile a layer for a device profile")
    pc.add_argument("--device", default="full", help="device name in capture or cpu")
    pc.add_argument("--stats", default=None, help="stats block name or tensor file name")
    pc.add_argument("--no-degrade", action="store_true", help="do not produce degraded plan")
    pc.add_argument("--no-certify", action="store_true", help="skip domain sweep")
    pc.add_argument("--tolerance", type=float, default=1e-7)
    pc.add_argument("--json", default=None, help="write full report JSON")
    pc.set_defaults(func=_cmd_compile)

    pr = sub.add_parser("replay", help="replay capture events with audits")
    pr.add_argument("--json", default=None, help="write scenario JSON")
    pr.set_defaults(func=_cmd_replay)

    pv = sub.add_parser("validate", help="run full acceptance validation")
    pv.add_argument("--json", default=None, help="write validation JSON path")
    pv.set_defaults(func=_cmd_validate)

    pi = sub.choices["inspect"]
    pi.set_defaults(func=_cmd_inspect)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
