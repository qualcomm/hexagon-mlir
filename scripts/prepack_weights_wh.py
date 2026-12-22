#!/usr/bin/env python3
"""Pack immutable weights into a replacement WH archive, when it's safe to do so. Works for safetensors weight files.

The compiler selects legal weight uses, rewrites their entry arguments, and emits a packing plan. This script follows said plan; it does not match matmuls
or rewrite IR itself. With --linalg and --bindings, it invokes the preparation pass first. With --mapping, it uses an existing compiler plan.

The output keeps all source tensor names. Selected tensors contain WH bytes;
other tensors stay row-major. The prepared IR and the replacement archive must
be used together, since an unchanged shape does not imply unchanged byte order.
The manifest records source, plan, and output hashes for cache validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import subprocess
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file


FORMAT = "hexkl_wh_v3"
PACKER_VERSION = 3
RUNTIME_ALIGNMENT = 128
LAYOUT_F16 = "hexkl_wh"
LAYOUT_I8 = "hexkl_wh_i8_v1"


def prepare_inputs(
    linalg: Path,
    bindings: Path,
    output: Path,
    *,
    optimizer: str = "linalg-hexagon-opt",
    prepared_ir: Path | None = None,
) -> None:
    """Emit prepared IR and a packing plan from entry-argument weight bindings."""
    prepared_ir = prepared_ir or output.with_suffix(".mlir")
    if len({p.resolve() for p in (linalg, bindings, output, prepared_ir)}) != 4:
        raise ValueError("source IR, bindings, plan and prepared IR must be distinct")
    # MLIR parses pass options as whitespace-separated key=value pairs.
    if any(character.isspace() for p in (bindings, output) for character in str(p)):
        raise ValueError("bindings and packing plan paths must not contain whitespace")
    output.parent.mkdir(parents=True, exist_ok=True)
    prepared_ir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            optimizer,
            str(linalg),
            f"--prepare-hexkl-prepacked-inputs=weight-bindings={bindings} plan-output={output}",
            "-o",
            str(prepared_ir),
        ],
        check=True,
    )
    plan = json.loads(output.read_text())
    plan["prepared_ir_sha256"] = sha256_file(prepared_ir)
    output.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _reorder_wh(data: np.ndarray) -> np.ndarray:
    k, n = data.shape
    if not k or not n or k % 32 or n % 32:
        raise ValueError("WH requires nonzero K and N divisible by 32")
    # Input is logical row-major [K, N]. WH groups 32 columns and interleaves
    # each pair of K rows: [N tile][K row pair][column][row within the pair].
    # Materialize the transpose before restoring the descriptor shape. The
    # final reshape preserves WH byte order; it does not restore row-major data.
    return np.ascontiguousarray(
        data.reshape(k // 2, 2, n // 32, 32).transpose(2, 0, 3, 1)
    ).reshape(data.shape)


def pack_wh_f16(data: np.ndarray) -> np.ndarray:
    """Convert supported floating-point weights to FP16, then reorder to WH."""
    if data.ndim != 2 or data.dtype not in (np.dtype("float16"), np.dtype("float32")):
        raise ValueError("WH requires rank-2 float16 or float32 data")
    return _reorder_wh(np.asarray(data, dtype=np.float16))


def pack_wh_i8(data: np.ndarray) -> np.ndarray:
    """Reorder signed INT8 bytes to WH without quantization or FP16 conversion."""
    if data.ndim != 2 or data.dtype != np.dtype("int8"):
        raise ValueError("int8 WH requires rank-2 int8 data")
    return _reorder_wh(data)


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _load_mapping(path: Path) -> dict[str, Any]:
    """Validate the compiler plan before changing any archive tensor bytes."""
    mapping = json.loads(path.read_text())
    if mapping.get("format") != "hexkl_wh_mapping_v3":
        raise ValueError("unsupported mapping format")
    entries = mapping.get("tensors")
    if not isinstance(entries, list):
        raise ValueError("mapping must contain a tensors list")
    seen: set[str] = set()
    for entry in entries:
        name = entry.get("tensor_name")
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("mapping tensor names must be unique non-empty strings")
        if not isinstance(entry.get("function_symbol"), str):
            raise ValueError(f"missing function_symbol for {name}")
        if type(entry.get("argument_index")) is not int or entry["argument_index"] < 0:
            raise ValueError(f"invalid argument_index for {name}")
        if entry.get("uses") != ["rhs"]:
            raise ValueError(f"mapping must prove RHS-only use for {name}")
        if entry.get("layout") not in (LAYOUT_F16, LAYOUT_I8):
            raise ValueError(f"unsupported packed layout for {name}")
        if entry.get("source_transform") not in (
            None,
            "identity",
            "transpose_2d",
            "sitofp_transpose_2d",
        ):
            raise ValueError(f"unsupported source transform for {name}")
        # Packed bytes replace the original entry slot; no extra argument is
        # added; weight size stays same or goes down. The launcher must retain the compiler's argument numbering.
        binding = entry.get("binding")
        packed_index = entry.get("packed_argument_index")
        if type(packed_index) is not int:
            raise ValueError(f"invalid packed_argument_index for {name}")
        if binding == "replace":
            if entry["argument_index"] != packed_index:
                raise ValueError(
                    f"compiler plan requires same-slot replacement for {name}"
                )
        elif binding == "append":
            # The original tensor stays in its slot (row-major, for its other
            # readers); the packed copy is an extra entry argument.
            packed_name = entry.get("packed_tensor_name")
            if (
                not isinstance(packed_name, str)
                or not packed_name
                or packed_name in seen
                or packed_name == name
            ):
                raise ValueError(f"invalid packed_tensor_name for {name}")
            if packed_index == entry["argument_index"] or entry.get(
                "shared_gather", False
            ):
                raise ValueError(f"invalid append binding for {name}")
            if (
                entry.get("original_dtype") != "float32"
                or entry["layout"] != LAYOUT_F16
            ):
                raise ValueError(f"append binding requires FP32 -> FP16 for {name}")
            seen.add(packed_name)
        else:
            raise ValueError(f"unsupported binding {binding!r} for {name}")
        for field in ("original_shape", "logical_shape", "stored_shape"):
            shape = entry.get(field)
            if (
                not isinstance(shape, list)
                or len(shape) != 2
                or any(type(size) is not int or size <= 0 for size in shape)
            ):
                raise ValueError(f"invalid {field} for {name}")
        shared_gather = entry.get("shared_gather", False)
        if type(shared_gather) is not bool or (
            shared_gather
            and entry.get("original_dtype")
            != ("int8" if entry["layout"] == LAYOUT_I8 else "float16")
        ):
            raise ValueError(
                f"shared gather requires unchanged source dtype for {name}"
            )
        # INT8 and shared-gather paths retain the original descriptor shape.
        # Other FP16 paths use the logical matmul shape after source transforms.
        expected_shape = entry[
            (
                "original_shape"
                if entry["layout"] == LAYOUT_I8 or shared_gather
                else "logical_shape"
            )
        ]
        if entry["stored_shape"] != expected_shape:
            raise ValueError(f"stored shape does not match the descriptor for {name}")
        expected_dtype = "int8" if entry["layout"] == LAYOUT_I8 else "float16"
        if entry.get("stored_dtype") != expected_dtype:
            raise ValueError(f"invalid stored_dtype for {name}")
        seen.add(name)
    return mapping


def _alignment(offset: int) -> int:
    if offset == 0:
        return 0
    return offset & -offset


def _existing_manifest_check(path: Path, source_hash: str) -> None:
    if not path.exists():
        return
    old = json.loads(path.read_text())
    if old.get("format") != FORMAT or old.get("source_sha256") != source_hash:
        raise ValueError("existing manifest has a different format or source hash")


def pack(
    weights: Path, output: Path, manifest_path: Path, mapping_path: Path
) -> dict[str, Any]:
    """Build or reuse a complete replacement archive and its checked manifest."""
    if (
        len(
            {
                weights.resolve(),
                output.resolve(),
                manifest_path.resolve(),
                mapping_path.resolve(),
            }
        )
        != 4
    ):
        raise ValueError("source, output, manifest and mapping paths must be distinct")
    source_hash = sha256_file(weights)
    mapping = _load_mapping(mapping_path)
    packing_fields = dict(mapping)
    # Prepared IR is tentative, not packed-byte identity. An IR-only change
    # must not force repacking when source bytes and packing fields are equal.
    packing_fields.pop("prepared_ir_sha256", None)
    mapping_hash = sha256_bytes(canonical_json(packing_fields))
    _existing_manifest_check(manifest_path, source_hash)
    cache_key = sha256_bytes(
        (source_hash + FORMAT + mapping_hash + str(PACKER_VERSION)).encode()
    )
    if output.is_file() and manifest_path.is_file():
        cached = json.loads(manifest_path.read_text())
        # Accept older cache keys that included the recorded prepared-IR hash.
        # Both key formats still require the current archive's checksum to match.
        legacy_fields = dict(packing_fields)
        if cached.get("prepared_ir_sha256") is not None:
            legacy_fields["prepared_ir_sha256"] = cached["prepared_ir_sha256"]
        legacy_key = sha256_bytes(
            (
                source_hash
                + FORMAT
                + sha256_bytes(canonical_json(legacy_fields))
                + str(PACKER_VERSION)
            ).encode()
        )
        if (
            cached.get("format") == FORMAT
            and cached.get("cache_key") in (cache_key, legacy_key)
            and cached.get("output_sha256") == sha256_file(output)
        ):
            return cached

    tensors = load_file(str(weights))
    selected = {
        entry["tensor_name"]: entry
        for entry in mapping["tensors"]
        if entry["binding"] == "replace"
    }
    appended = [entry for entry in mapping["tensors"] if entry["binding"] == "append"]
    missing = sorted(
        (set(selected) | {entry["tensor_name"] for entry in appended}) - set(tensors)
    )
    if missing:
        raise ValueError("mapping names not found in weights: " + ", ".join(missing))

    packed: dict[str, np.ndarray] = {}
    entries: list[dict[str, Any]] = []
    # Keep unselected weights too, so the output can replace the source archive
    # without changing lookup of tensors that still use row-major storage.
    for name in sorted(tensors):
        tensor = np.ascontiguousarray(tensors[name])
        logical_shape = list(tensor.shape)
        spec = selected.get(name)
        layout = "row_major"
        packed_layout = spec["layout"] if spec else None
        if spec is not None:
            if list(tensor.shape) != spec["original_shape"] or (
                str(tensor.dtype) != spec["original_dtype"]
            ):
                raise ValueError(
                    f"source shape or dtype differs from compiler plan for {name}"
                )
            # Apply the orientation proved by the compiler before WH packing.
            # sitofp_transpose_2d does not cast INT8 storage here; the packed
            # layout selects the byte dtype and the compiler handles conversion.
            if spec.get("source_transform") in ("transpose_2d", "sitofp_transpose_2d"):
                tensor = np.ascontiguousarray(tensor.T)
            logical_shape = list(tensor.shape)
            if logical_shape != spec["logical_shape"]:
                raise ValueError(f"logical shape differs from compiler plan for {name}")
            if packed_layout == LAYOUT_I8:
                tensor = pack_wh_i8(tensor).reshape(spec["stored_shape"])
            else:
                tensor = pack_wh_f16(tensor).reshape(spec["stored_shape"])
            layout = packed_layout
        packed[name] = tensor
        entries.append(
            {
                "tensor_name": name,
                "function_symbol": spec["function_symbol"] if spec else None,
                "argument_index": spec["argument_index"] if spec else None,
                "packed_argument_index": (
                    spec.get("packed_argument_index") if spec else None
                ),
                "original_shape": list(tensors[name].shape),
                "original_dtype": str(tensors[name].dtype),
                "logical_shape": logical_shape,
                "stored_shape": list(tensor.shape),
                "stored_dtype": str(tensor.dtype),
                "source_transform": spec.get("source_transform") if spec else None,
                "layout": layout,
                "byte_offset": None,
                "byte_size": int(tensor.nbytes),
                "file_offset_alignment": None,
                "required_runtime_alignment": (
                    RUNTIME_ALIGNMENT if layout in (LAYOUT_F16, LAYOUT_I8) else 1
                ),
            }
        )

    # Appended packed copies: the source stays row-major under its own name;
    # the packed FP16 copy is stored under packed_tensor_name and feeds the
    # extra entry argument at packed_argument_index.
    for spec in appended:
        source = np.ascontiguousarray(tensors[spec["tensor_name"]])
        if list(source.shape) != spec["original_shape"] or (
            str(source.dtype) != spec["original_dtype"]
        ):
            raise ValueError(
                "source shape or dtype differs from compiler plan for "
                + spec["tensor_name"]
            )
        if spec.get("source_transform") in ("transpose_2d", "sitofp_transpose_2d"):
            source = np.ascontiguousarray(source.T)
        if list(source.shape) != spec["logical_shape"]:
            raise ValueError(
                "logical shape differs from compiler plan for " + spec["tensor_name"]
            )
        tensor = pack_wh_f16(source).reshape(spec["stored_shape"])
        name = spec["packed_tensor_name"]
        packed[name] = tensor
        entries.append(
            {
                "tensor_name": name,
                "function_symbol": spec["function_symbol"],
                "argument_index": None,
                "packed_argument_index": spec["packed_argument_index"],
                "original_shape": list(source.shape),
                "original_dtype": str(source.dtype),
                "logical_shape": list(source.shape),
                "stored_shape": list(tensor.shape),
                "stored_dtype": str(tensor.dtype),
                "source_transform": spec.get("source_transform"),
                "layout": spec["layout"],
                "byte_offset": None,
                "byte_size": int(tensor.nbytes),
                "file_offset_alignment": None,
                "required_runtime_alignment": RUNTIME_ALIGNMENT,
            }
        )

    # safetensors computes offsets. Save first, then read them back to record
    # the file offsets separately from the runtime pointer contract.
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=output.name + ".", dir=output.parent)
    os.close(fd)
    try:
        save_file(packed, temp_name, metadata={"hexkl_format": FORMAT})
        with open(temp_name, "rb") as stream:
            os.fsync(stream.fileno())
            header_len = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(header_len))
        by_name = {entry["tensor_name"]: entry for entry in entries}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            begin, _ = info["data_offsets"]
            entry = by_name[name]
            entry["byte_offset"] = 8 + header_len + begin
            entry["file_offset_alignment"] = _alignment(entry["byte_offset"])
        output_hash = sha256_file(Path(temp_name))
        os.replace(temp_name, output)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    manifest = {
        "format": FORMAT,
        "source_sha256": source_hash,
        "output_sha256": output_hash,
        "mapping_sha256": mapping_hash,
        "compiler_format_version": 1,
        "runtime_format_version": 1,
        "packer_version": PACKER_VERSION,
        "cache_key": cache_key,
        "functions": mapping["functions"],
        "prepared_ir_sha256": mapping.get("prepared_ir_sha256"),
        "tensors": entries,
    }
    _atomic_write(
        manifest_path, (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mapping", type=Path)
    parser.add_argument("--linalg", type=Path)
    parser.add_argument("--bindings", type=Path, help="hexkl_weight_bindings_v1 JSON")
    parser.add_argument("--prepared-ir", type=Path)
    parser.add_argument("--optimizer", default="linalg-hexagon-opt")
    args = parser.parse_args()
    if args.linalg is not None:
        if args.bindings is None:
            parser.error("--bindings is required with --linalg")
        mapping = args.mapping or args.output.parent / "wh_mapping.json"
        prepared_ir = args.prepared_ir or args.output.parent / "prepared.mlir"
        paths = [
            args.weights,
            args.output,
            args.manifest,
            args.linalg,
            args.bindings,
            mapping,
            prepared_ir,
        ]
        if len({path.resolve() for path in paths}) != len(paths):
            parser.error("source and output paths must be distinct")
        prepare_inputs(
            args.linalg,
            args.bindings,
            mapping,
            optimizer=args.optimizer,
            prepared_ir=prepared_ir,
        )
    else:
        if args.mapping is None:
            parser.error("provide --linalg and --bindings, or an existing --mapping")
        if args.bindings is not None or args.prepared_ir is not None:
            parser.error("--bindings and --prepared-ir require --linalg")
        mapping = args.mapping
    manifest = pack(args.weights, args.output, args.manifest, mapping)
    print(
        json.dumps({"format": manifest["format"], "cache_key": manifest["cache_key"]})
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
