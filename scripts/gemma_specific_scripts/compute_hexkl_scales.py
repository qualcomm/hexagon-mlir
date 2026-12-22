#!/usr/bin/env python3
"""
Parse an x86-io run.log and compute per-function activation scales for HexKL.

For each @__outlined_generic_N function with f32 ret0 values, collects the
first/last printed values, computes max(abs), and sets:

    scale = max_abs / 512.0

so that after dividing the activation by `scale`, the HMX f16 accumulator
result stays below 512 — 128× below f16 max (~65504), giving safe headroom.

Functions whose ret0 dtype is not f32, or whose computed scale would be ≤ 1.0
(output already fits comfortably in f16), are omitted from the output.

Usage:
    python compute_hexkl_scales.py <run.log> <out_scales.json>
"""

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

# Matches lines like:
#   [x86-io] @__outlined_generic_144 ret0 first 130 (f32): 215557 -317850 ...
#   [x86-io] @__outlined_generic_144 ret0 last 130 (f32): 50784 -194 ...
_LINE_RE = re.compile(r"\[x86-io\] @(\S+) ret\d+ (?:first|last) \d+ \((\w+)\): (.+)")


def parse_scales(log_path: Path) -> dict[str, float]:
    max_abs: dict[str, float] = defaultdict(float)
    seen_non_f32: set[str] = set()

    with open(log_path, "r", errors="replace") as f:
        for line in f:
            m = _LINE_RE.search(line)
            if not m:
                continue
            func_name, dtype, values_str = m.group(1), m.group(2), m.group(3)

            if dtype != "f32":
                seen_non_f32.add(func_name)
                continue

            for tok in values_str.split():
                try:
                    v = float(tok)
                    if math.isfinite(v):
                        max_abs[func_name] = max(max_abs[func_name], abs(v))
                except ValueError:
                    pass

    scales: dict[str, float] = {}
    for func, ma in sorted(max_abs.items()):
        if func in seen_non_f32:
            continue
        scale = ma / 512.0
        if scale > 1.0:
            scales[func] = scale

    return scales


def main() -> None:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <run.log> <out_scales.json>", file=sys.stderr)
        sys.exit(1)

    log_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])

    scales = parse_scales(log_path)
    out_path.write_text(json.dumps(scales, indent=2, sort_keys=True) + "\n")

    print(f"Wrote {len(scales)} scale entries to {out_path}")
    for func, s in sorted(scales.items()):
        print(f"  {func}: {s:.4f}  (max_abs={s*512:.2f})")


if __name__ == "__main__":
    main()
