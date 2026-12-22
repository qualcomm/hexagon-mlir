#!/usr/bin/env python3
"""
Parse [memref-print] sections from a logcat.txt and collect the value range
(min, max, mean) observed for each input arg of each __outlined_generic_N.

Only the FIRST invocation of each function is used — we just want a
representative sample to seed a random number generator, not statistics.

Output: JSON written to stdout (or --out FILE).

Format:
{
  "__outlined_generic_0": {
    "arg0": {"min": -1.2, "max":  1.5, "dtype": "f32"},
    "arg1": {"min":  0.0, "max": 32.0, "dtype": "f32"}
  },
  ...
}
"""

import argparse
import json
import math
import re
import sys


# ── regex patterns ────────────────────────────────────────────────────────────
_MEMREF_TAG  = re.compile(r'\[memref-print\]\s+(.*)')
_ARG_HEADER  = re.compile(r'@(\S+)\s+arg(\d+)\s+(first|last)\s+\d+\s+values:')
_META_LINE   = re.compile(r'@(\S+)\s+(?:arg|ret)\d+\s+(?:ptr=|shape=|strides=|rank=|offset=)')
_VALUE_LINE  = re.compile(r'^\s*\[(\d+)\]\s+(\S+)')


def _is_generic(name: str) -> bool:
    return '__outlined_generic_' in name or 'outlined_generic_' in name


def _safe_float(s: str):
    try:
        return float(s)
    except ValueError:
        return None


def collect_ranges(logcat_path: str) -> dict:
    """
    Returns dict[func_name][arg_idx_str] = {"min": float, "max": float, "mean": float, "sample": [first 10 values]}
    Only the first call per function is recorded.
    """
    done: set[str] = set()        # functions whose first call has been fully recorded
    pending: dict  = {}           # func_name -> {arg_idx: [values]}
    active_func: str | None = None
    active_arg:  int | None = None

    results: dict = {}

    def _finish(fname: str):
        nonlocal active_func, active_arg
        if fname in pending and fname not in done:
            args = pending[fname]
            entry = {}
            for aidx, vals in sorted(args.items()):
                finite = [v for v in vals if v is not None and math.isfinite(v)]
                if not finite:
                    entry[f"arg{aidx}"] = {"min": 0.0, "max": 1.0, "mean": 0.0, "sample": []}
                    continue
                mn, mx = min(finite), max(finite)
                mean   = sum(finite) / len(finite)
                entry[f"arg{aidx}"] = {
                    "min":    mn,
                    "max":    mx,
                    "mean":   mean,
                    "sample": finite[:10],
                }
            results[fname] = entry
            done.add(fname)
        if fname in pending:
            del pending[fname]
        active_func = None
        active_arg  = None

    with open(logcat_path, errors='replace') as fh:
        for raw_line in fh:
            m = _MEMREF_TAG.search(raw_line)
            if m is None:
                continue
            content = m.group(1)

            # arg header (first N values / last N values)
            ah = _ARG_HEADER.match(content)
            if ah:
                fname, aidx = ah.group(1), int(ah.group(2))
                if not _is_generic(fname):
                    if active_func and active_func not in done:
                        _finish(active_func)
                    active_func = None
                    continue
                if fname in done:
                    # already have this function's first call — skip
                    active_func = fname
                    active_arg  = None
                    continue
                if active_func != fname:
                    # new function — start fresh entry
                    if active_func and active_func not in done:
                        _finish(active_func)
                    active_func = fname
                    if fname not in pending:
                        pending[fname] = {}
                active_arg = aidx
                if aidx not in pending[fname]:
                    pending[fname][aidx] = []
                continue

            # value line
            if active_func and active_func not in done and active_arg is not None:
                vl = _VALUE_LINE.match(content)
                if vl:
                    v = _safe_float(vl.group(2))
                    pending[active_func][active_arg].append(v)
                    continue

            # metadata line (ptr=, shape=, strides=, rank=, offset=) — skip silently
            if _META_LINE.match(content):
                continue

            # any other @FUNC line → current section ends
            if content.startswith('@'):
                if active_func and active_func not in done:
                    _finish(active_func)
                active_func = None
                active_arg  = None

    if active_func and active_func not in done:
        _finish(active_func)

    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('logcat', help='Path to logcat.txt')
    ap.add_argument('--out', default=None, help='Output JSON file (default: stdout)')
    ap.add_argument(
        '--max-fn', type=int, default=None,
        help='Only collect the first N outlined-generic indices (e.g. 20 for _0.._19)')
    args = ap.parse_args()

    print(f"[*] Parsing {args.logcat} …", file=sys.stderr)
    ranges = collect_ranges(args.logcat)

    if args.max_fn is not None:
        def _idx(name):
            m = re.search(r'_(\d+)$', name)
            return int(m.group(1)) if m else 999999
        ranges = {k: v for k, v in ranges.items() if _idx(k) < args.max_fn}

    print(f"[*] Collected ranges for {len(ranges)} functions.", file=sys.stderr)

    text = json.dumps(ranges, indent=2)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(text)
        print(f"[*] Written to {args.out}", file=sys.stderr)
    else:
        print(text)


if __name__ == '__main__':
    main()
