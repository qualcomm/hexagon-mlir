#!/usr/bin/env python3
"""Compare logits from a reference output.raw and a DSP _mlir_ciface_main_o0.raw.

The reference is the plain-float32 ref_output.raw shipped with the model in the deps
directory; the DSP file has a structured header (dtype_id u32 | rank i64 | dims i64*rank | data).

Usage:
  # Auto-resolve ref from the deps dir (--deps-dir or $GEMMA_DEPS_DIR):
  python3 compare_logits.py --deps-dir DIR <dsp_o0.raw>

  # Auto-find the most recent _mlir_ciface_main_o0.raw inside a work dir:
  python3 compare_logits.py --work-dir /path/to/work/exp_XX

  # Override the deps / reference:
  python3 compare_logits.py --deps-dir /other/deps <dsp_o0.raw>

  # Explicit two-file form (original interface still works):
  python3 compare_logits.py <ref_output.raw> <dsp_o0.raw>

Defaults: seq_len=128 (left-padded length for the France query), batch_size=1.
vocab_size is inferred from file size / (batch * seq_len).
By default only the last token's logits (position seq_len-1) are compared since that is
what drives next-token. For left-padded inputs pass --attention-mask MASK.npy (binary,
shape (batch, seq_len)) or --active-token-count N (trailing active positions): the last
active position is then compared, together with an active-position cosine similarity
that excludes the padding.
"""

import argparse
import os
import struct
import sys
from pathlib import Path

import numpy as np

DEFAULT_DEPS_DIR = os.environ.get("GEMMA_DEPS_DIR", "")


def find_latest_o0_raw(work_dir: Path) -> Path:
    """Return the most recently modified _mlir_ciface_main_o0.raw under work_dir."""
    candidates = sorted(work_dir.rglob("_mlir_ciface_main_o0.raw"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        sys.exit(f"No _mlir_ciface_main_o0.raw found under {work_dir}")
    chosen = candidates[-1]
    print(f"Auto-selected DSP raw: {chosen}", flush=True)
    return chosen




# ── parsers ───────────────────────────────────────────────────────────────────

def load_x86_raw(path: str, batch: int, seq_len: int) -> np.ndarray:
    """Plain float32 binary, shape (batch, seq_len, vocab); vocab inferred from file size."""
    data = np.fromfile(path, dtype=np.float32)
    if data.size % (batch * seq_len) != 0:
        sys.exit(f"File size {data.size} floats not divisible by batch={batch} * seq_len={seq_len}")
    vocab = data.size // (batch * seq_len)
    return data.reshape(batch, seq_len, vocab)


def load_dsp_raw(path: str) -> np.ndarray:
    """Structured header: dtype_id(u32) | rank(i64) | dims(rank×i64) | float32 data."""
    DTYPE_MAP = {
        0: np.bool_,
        1: np.float16,
        2: np.float32,
        3: np.float64,
        4: np.int8,
        5: np.int16,
        6: np.int32,
        7: np.int64,
        8: np.uint8,
        9: np.uint16,
        10: np.uint32,
        11: np.float32,  # bfloat16 not used; treat as f32
    }
    with open(path, "rb") as f:
        dtype_id = struct.unpack("I", f.read(4))[0]
        rank = struct.unpack("q", f.read(8))[0]
        shape = [struct.unpack("q", f.read(8))[0] for _ in range(rank)]
        data = f.read()
    dtype = DTYPE_MAP.get(dtype_id, np.float32)
    arr = np.frombuffer(data, dtype=dtype).copy()
    return arr.reshape(shape).astype(np.float32)


# ── metrics ───────────────────────────────────────────────────────────────────

def relative_error_avg(ref: np.ndarray, new: np.ndarray) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        per_elem = np.where(ref != 0, np.abs(ref - new) / np.abs(ref), np.nan)
    return float(100.0 * np.nanmean(per_elem))


def relative_error_sum(ref: np.ndarray, new: np.ndarray) -> float:
    denom = np.sum(np.abs(ref))
    return float("nan") if denom == 0 else float(100.0 * np.sum(np.abs(ref - new)) / denom)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    # FP64 accumulation for large logit arrays.
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else float("nan")


def active_token_mask(batch: int, seq_len: int, mask_path=None, count=None):
    """Return a (batch, seq_len) bool mask of active positions, or None."""
    if mask_path is None and count is None:
        return None
    if mask_path is not None:
        mask = np.load(mask_path, allow_pickle=False)
        if batch == 1 and mask.shape == (seq_len,):
            mask = mask.reshape(1, seq_len)
        if mask.shape != (batch, seq_len) or not np.isin(mask, [0, 1]).all():
            raise ValueError("attention mask must be binary with shape (batch, seq_len)")
        mask = mask.astype(bool)
    else:
        if not 1 <= count <= seq_len:
            raise ValueError("active-token-count must be between 1 and seq-len")
        mask = np.zeros((batch, seq_len), dtype=bool)
        mask[:, -count:] = True
    if not mask.any(axis=1).all():
        raise ValueError("each batch must contain at least one active token")
    return mask


def top_k_agreement(ref: np.ndarray, new: np.ndarray, k: int = 10) -> float:
    """Fraction of top-k tokens (by ref) that also appear in top-k of new."""
    ref_top = set(np.argsort(ref)[-k:])
    new_top = set(np.argsort(new)[-k:])
    return len(ref_top & new_top) / k


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    # Positional args are both optional to support single-arg and zero-arg (--work-dir) modes.
    parser.add_argument("positional", nargs="*", metavar="RAW_FILE",
                        help="One or two .raw files.  "
                             "If one: treated as DSP raw (ref auto-loaded from --deps-dir).  "
                             "If two: first=reference (plain f32), second=DSP (structured header).")
    parser.add_argument("--deps-dir", default=DEFAULT_DEPS_DIR, metavar="DIR",
                        help="deps directory containing ref_output.raw "
                             "(default: %(default)s)")
    parser.add_argument("--work-dir", default=None, metavar="DIR",
                        help="work directory to search for the most recent "
                             "_mlir_ciface_main_o0.raw (alternative to passing dsp_raw directly)")
    # seq_len=128: left-padded sequence length for the France query in the Gemma StableHLO test
    parser.add_argument("--seq-len",    type=int, default=128,    metavar="N")
    parser.add_argument("--batch-size", type=int, default=1,      metavar="B")
    parser.add_argument("--top-k",      type=int, default=20,     metavar="K",
                        help="show top-K tokens from each and worst-K logit diffs")
    active = parser.add_mutually_exclusive_group()
    active.add_argument("--attention-mask", metavar="MASK.npy",
                        help="binary NumPy attention mask; 1 marks an active input position")
    active.add_argument("--active-token-count", type=int, metavar="N",
                        help="number of trailing active positions, only for left-padded inputs")
    args = parser.parse_args()
    try:
        mask = active_token_mask(args.batch_size, args.seq_len,
                                 args.attention_mask, args.active_token_count)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    deps_dir = Path(args.deps_dir)
    if len(args.positional) < 2 and not args.deps_dir:
        parser.error("pass a reference file, or set --deps-dir / $GEMMA_DEPS_DIR")

    # Resolve DSP raw path
    if args.work_dir is not None:
        if len(args.positional) > 1:
            sys.exit("Cannot combine --work-dir with two positional RAW_FILE arguments.")
        dsp_raw_path = str(find_latest_o0_raw(Path(args.work_dir)))
        x86_raw_path = args.positional[0] if args.positional else str(deps_dir / "ref_output.raw")
    elif len(args.positional) == 2:
        x86_raw_path, dsp_raw_path = args.positional
    elif len(args.positional) == 1:
        dsp_raw_path = args.positional[0]
        x86_raw_path = str(deps_dir / "ref_output.raw")
    else:
        sys.exit("Provide at least one positional RAW_FILE or use --work-dir.")

    ref_label = "ref" if x86_raw_path == str(deps_dir / "ref_output.raw") else "x86"
    print(f"Reference ({ref_label}): {x86_raw_path}", flush=True)
    print(f"DSP raw  : {dsp_raw_path}", flush=True)

    print("Loading reference raw ...", flush=True)
    x86 = load_x86_raw(x86_raw_path, args.batch_size, args.seq_len)
    print(f"  shape: {x86.shape}  dtype: {x86.dtype}")

    print("Loading DSP raw ...", flush=True)
    dsp = load_dsp_raw(dsp_raw_path)
    print(f"  shape: {dsp.shape}  dtype: {dsp.dtype}")

    # Reshape DSP to match reference if needed
    if dsp.shape != x86.shape:
        try:
            dsp = dsp.reshape(x86.shape)
            print(f"  reshaped DSP to {dsp.shape}")
        except ValueError as e:
            sys.exit(f"Shape mismatch and cannot reshape: ref={x86.shape} dsp={dsp.shape}: {e}")

    # Compare last-token logits (the token that drives next-token prediction)
    for b in range(args.batch_size):
        last_position = int(np.flatnonzero(mask[b])[-1]) if mask is not None else args.seq_len - 1
        ref_last = x86[b, last_position, :]   # x86 is reference
        new_last = dsp[b, last_position, :]

        print(f"\n{'='*70}")
        print(f"Batch {b}  —  last-token logits (position {last_position})")
        print(f"{'='*70}")
        if mask is not None:
            print(f"  active positions : {int(mask[b].sum())}")
            print(f"  active-token cosine similarity: {cosine_similarity(x86[b, mask[b]], dsp[b, mask[b]]):.8f}")
        else:
            print("  active-token comparison skipped: supply --attention-mask or --active-token-count")
        print(f"  ref argmax token : {int(ref_last.argmax())}  (logit {ref_last.max():.4f})")
        print(f"  DSP argmax token : {int(new_last.argmax())}  (logit {new_last.max():.4f})")
        print(f"  cosine similarity: {cosine_similarity(ref_last, new_last):.8f}")
        print(f"  avg rel err  (%) : {relative_error_avg(ref_last, new_last):.6f}")
        print(f"  sum rel err  (%) : {relative_error_sum(ref_last, new_last):.6f}")
        print(f"  max abs diff     : {float(np.max(np.abs(ref_last - new_last))):.6f}")
        print(f"  mean abs diff    : {float(np.mean(np.abs(ref_last - new_last))):.6f}")
        print(f"  top-{args.top_k} agreement : {top_k_agreement(ref_last, new_last, args.top_k):.2f}")

        k = args.top_k
        ref_topk_idx = np.argsort(ref_last)[-k:][::-1]
        new_topk_idx = np.argsort(new_last)[-k:][::-1]

        print(f"\n  Top-{k} tokens by ref:")
        for rank_i, tid in enumerate(ref_topk_idx):
            print(f"    {rank_i+1:>3}.  {tid:>8}  {ref_last[tid]:>8.4f}")
        print(f"\n  Top-{k} tokens by DSP:")
        for rank_i, tid in enumerate(new_topk_idx):
            print(f"    {rank_i+1:>3}.  {tid:>8}  {new_last[tid]:>8.4f}")

        print(f"\n  Worst-{k} logit differences (by abs diff):")
        print(f"  {'rank':>4}  {'token':>8}  {'ref':>12}  {'dsp':>12}  {'abs diff':>12}  {'rel err%':>10}")
        print(f"  {'-'*4}  {'-'*8}  {'-'*12}  {'-'*12}  {'-'*12}  {'-'*10}")
        worst_idx = np.argsort(np.abs(ref_last - new_last))[-k:][::-1]
        for rank_i, tok in enumerate(worst_idx):
            rel = (abs(ref_last[tok] - new_last[tok]) / abs(ref_last[tok]) * 100
                   if ref_last[tok] != 0 else float("nan"))
            print(f"  {rank_i+1:>4}  {tok:>8}  {ref_last[tok]:>12.4f}  {new_last[tok]:>12.4f}"
                  f"  {abs(ref_last[tok]-new_last[tok]):>12.4f}  {rel:>10.2f}")

    # ── sequence summary (active positions only when a mask is given) ──────────
    print(f"\n{'='*70}")
    if mask is not None:
        print("Active-position summary (batch 0, padding excluded)")
        ref_all, new_all = x86[0][mask[0]].ravel(), dsp[0][mask[0]].ravel()
    else:
        print("Full-sequence summary (all positions, batch 0)")
        ref_all, new_all = x86[0].ravel(), dsp[0].ravel()
    print(f"{'='*70}")
    print(f"  avg rel err  (%) : {relative_error_avg(ref_all, new_all):.6f}")
    print(f"  sum rel err  (%) : {relative_error_sum(ref_all, new_all):.6f}")
    print(f"  max abs diff     : {float(np.max(np.abs(ref_all - new_all))):.6f}")
    print(f"  mean abs diff    : {float(np.mean(np.abs(ref_all - new_all))):.6f}")
    print(f"  cosine sim (flat): {cosine_similarity(ref_all, new_all):.8f}")


if __name__ == "__main__":
    main()
