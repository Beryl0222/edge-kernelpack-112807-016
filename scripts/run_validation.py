#!/usr/bin/env python3
"""Run the convfusion acceptance validation against samples/capture.json.

Usage:
    python3 scripts/run_validation.py [report.json]

The script re-reads the shipped images multiple times, replays the captured
event sequence, checks every call against the independent brute-force
reference, verifies the full shape-domain fusion certification and the tiled
workspace accounting, and writes a JSON audit report.  Exit code is 0 only
when every check passes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from convfusion.scenario import print_report, run_scenario  # noqa: E402


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "validation_report.json"
    report = run_scenario(REPO_ROOT / "samples", write_json=out)
    print_report(report)
    print(f"JSON audit report: {out}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
