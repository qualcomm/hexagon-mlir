"""Host tests for WH bytes, artifact contracts, and mapping safety."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest
from safetensors.numpy import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepack_weights_wh as packer
import run_gemma


def reference_wh(matrix):
    k, n = matrix.shape
    # Independent scalar description of the HexKL WH row-pair ordering.
    values = [
        matrix[row + within, col + lane]
        for col in range(0, n, 32)
        for row in range(0, k, 2)
        for lane in range(32)
        for within in range(2)
    ]
    return np.asarray(values, dtype=matrix.dtype).reshape(matrix.shape)


@pytest.mark.parametrize("dtype", [np.int8, np.float16])
def test_nonzero_wh_order(dtype):
    shape = (64, 96)
    matrix = (np.arange(np.prod(shape)).reshape(shape) % 256 - 128).astype(dtype)
    if dtype == np.int8:
        actual = packer.pack_wh_i8(matrix)
        np.testing.assert_array_equal(actual, reference_wh(matrix))
        np.testing.assert_array_equal(
            actual.astype(np.float16), packer.pack_wh_f16(matrix.astype(np.float16))
        )
    else:
        actual = packer.pack_wh_f16(matrix)
        np.testing.assert_array_equal(actual, reference_wh(matrix.astype(np.float16)))
    assert actual.flags.c_contiguous


@pytest.mark.parametrize(
    "matrix",
    [
        np.zeros((0, 32), dtype=np.int8),
        np.zeros((33, 32), dtype=np.int8),
        np.zeros((32, 32), dtype=np.uint8),
    ],
)
def test_invalid_int8_storage(matrix):
    with pytest.raises(ValueError):
        packer.pack_wh_i8(matrix)


def inputs(tmp_path, layout):
    source = tmp_path / "weights.safetensors"
    mapping = tmp_path / "mapping.json"
    dtype = np.int8 if layout == packer.LAYOUT_I8 else np.float32
    matrix = (np.arange(64 * 32).reshape(64, 32) % 256 - 128).astype(dtype)
    tensors = {
        "weight": matrix,
        "scale": np.array([0.25, 0.5], dtype=np.float32),
        "embedding": np.arange(16 * 4, dtype=np.int8).reshape(16, 4),
    }
    save_file(tensors, str(source))
    entry = dict(
        tensor_name="weight",
        function_symbol="main",
        argument_index=0,
        packed_argument_index=0,
        binding="replace",
        original_shape=[64, 32],
        original_dtype=str(matrix.dtype),
        logical_shape=[32, 64],
        stored_shape=[64, 32] if layout == packer.LAYOUT_I8 else [32, 64],
        stored_dtype="int8" if layout == packer.LAYOUT_I8 else "float16",
        uses=["rhs"],
        layout=layout,
        source_transform=(
            "sitofp_transpose_2d" if layout == packer.LAYOUT_I8 else "transpose_2d"
        ),
    )
    functions = [
        {
            "function_symbol": "main",
            "argument_count": 3,
            "inputs": [
                {"argument_index": 0, "source": "packed", "tensor_name": "weight"},
                {"argument_index": 1, "source": "original"},
                {"argument_index": 2, "source": "original"},
            ],
        }
    ]
    mapping.write_text(
        json.dumps(
            dict(format="hexkl_wh_mapping_v3", tensors=[entry], functions=functions)
        )
    )
    return source, mapping, tensors


@pytest.mark.parametrize(
    "layout,transpose",
    [(packer.LAYOUT_F16, True), (packer.LAYOUT_I8, True), (packer.LAYOUT_I8, False)],
)
def test_artifact_shapes_scales_and_cache(tmp_path, monkeypatch, layout, transpose):
    source, mapping, tensors = inputs(tmp_path, layout)
    if not transpose:
        spec = json.loads(mapping.read_text())
        spec["tensors"][0]["source_transform"] = None
        spec["tensors"][0]["logical_shape"] = [64, 32]
        mapping.write_text(json.dumps(spec))
    original = source.read_bytes()
    output = tmp_path / "new" / "weights_wh.safetensors"
    manifest = tmp_path / "new" / "weights_wh.json"
    report = packer.pack(source, output, manifest, mapping)
    result = load_file(str(output))
    logical = tensors["weight"].T if transpose else tensors["weight"]
    expected = reference_wh(
        logical.astype(np.int8 if layout == packer.LAYOUT_I8 else np.float16)
    )
    if layout == packer.LAYOUT_I8:
        expected = expected.reshape(tensors["weight"].shape)
        assert result["weight"].nbytes == tensors["weight"].nbytes
    np.testing.assert_array_equal(result["weight"], expected)
    for name in ("scale", "embedding"):
        np.testing.assert_array_equal(result[name], tensors[name])
    assert set(result) == set(tensors)
    assert source.read_bytes() == original
    entry = next(row for row in report["tensors"] if row["tensor_name"] == "weight")
    assert entry["layout"] == layout
    assert entry["logical_shape"] == list(logical.shape)
    assert entry["byte_size"] == result["weight"].nbytes
    assert report["output_sha256"] == packer.sha256_bytes(output.read_bytes())
    with monkeypatch.context() as patch:
        for function in ("pack_wh_i8", "pack_wh_f16"):
            patch.setattr(packer, function, lambda *_: pytest.fail("cache repacked"))
        assert packer.pack(source, output, manifest, mapping) == report
    # A damaged cached file must be rebuilt, not silently reused.
    output.write_bytes(output.read_bytes() + b"damaged")
    assert packer.pack(source, output, manifest, mapping) == report


@pytest.mark.parametrize(
    "field,value",
    [("format", "unknown"), ("layout", "unknown"), ("source_transform", "unknown")],
)
def test_unknown_mapping_contract_rejected(tmp_path, field, value):
    source, mapping, _ = inputs(tmp_path, packer.LAYOUT_I8)
    data = json.loads(mapping.read_text())
    if field == "format":
        data[field] = value
    else:
        data["tensors"][0][field] = value
    mapping.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unsupported"):
        packer.pack(
            source, tmp_path / "packed.safetensors", tmp_path / "manifest.json", mapping
        )


def test_source_overwrite_rejected(tmp_path):
    source, mapping, _ = inputs(tmp_path, packer.LAYOUT_I8)
    before = source.read_bytes()
    with pytest.raises(ValueError, match="distinct"):
        packer.pack(source, source, tmp_path / "manifest.json", mapping)
    assert source.read_bytes() == before


@pytest.mark.parametrize("layout", [packer.LAYOUT_F16, packer.LAYOUT_I8])
def test_plan_rejects_source_mismatch_and_appended_slots(tmp_path, layout):
    source, mapping, _ = inputs(tmp_path, layout)
    spec = json.loads(mapping.read_text())
    entry = spec["tensors"][0]
    entry["packed_argument_index"] = 3
    mapping.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="same-slot replacement"):
        packer.pack(
            source, tmp_path / "bad.safetensors", tmp_path / "bad.json", mapping
        )
    entry["packed_argument_index"] = 0
    entry["original_shape"] = [32, 64]
    if layout == packer.LAYOUT_I8:
        entry["stored_shape"] = [32, 64]
    mapping.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="source shape or dtype"):
        packer.pack(
            source, tmp_path / "bad.safetensors", tmp_path / "bad.json", mapping
        )
    assert not (tmp_path / "bad.safetensors").exists()


@pytest.mark.parametrize("layout", [packer.LAYOUT_F16, packer.LAYOUT_I8])
def test_shared_gather_storage_and_indices(tmp_path, layout):
    source, mapping, tensors = inputs(tmp_path, layout)
    spec = json.loads(mapping.read_text())
    entry = spec["tensors"][0]
    entry.update(shared_gather=True, stored_shape=entry["original_shape"])
    if layout == packer.LAYOUT_F16:
        tensors["weight"] = tensors["weight"].astype(np.float16)
        entry["original_dtype"] = "float16"
        save_file(tensors, str(source))
    mapping.write_text(json.dumps(spec))
    output = tmp_path / "shared.safetensors"
    packer.pack(source, output, tmp_path / "shared.json", mapping)
    packed = load_file(str(output))["weight"]
    assert packed.shape == tensors["weight"].shape
    assert packed.dtype == tensors["weight"].dtype
    k, n = entry["logical_shape"]
    wh = packed.reshape(n // 32, k // 2, 32, 2)
    for row in range(n):
        for col in range(k):
            assert (
                wh[row >> 5, col >> 1, row & 31, col & 1] == tensors["weight"][row, col]
            )
    entry["original_dtype"] = "float32"
    mapping.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="unchanged source dtype"):
        packer.pack(source, output, tmp_path / "shared.json", mapping)


def test_one_command_delegates_selection_and_entry_adaptation(tmp_path):
    import os
    import subprocess

    optimizer = os.environ.get("HEXKL_OPT")
    if not optimizer:
        pytest.skip("set HEXKL_OPT to test the compiler/host contract")
    linalg = tmp_path / "model.mlir"
    linalg.write_text(
        """func.func @main(%a: tensor<32x32xf32>, %w: tensor<64x32xf32>, %token: i32) -> tensor<32x64xf32> {
  %eb = tensor.empty() : tensor<32x64xf32>
  %rhs = linalg.transpose ins(%w : tensor<64x32xf32>) outs(%eb : tensor<32x64xf32>) permutation = [1, 0]
  %ec = tensor.empty() : tensor<32x64xf32>
  %r = linalg.matmul ins(%a, %rhs : tensor<32x32xf32>, tensor<32x64xf32>) outs(%ec : tensor<32x64xf32>) -> tensor<32x64xf32>
  return %r : tensor<32x64xf32>
}
"""
    )
    bindings = tmp_path / "bindings.json"
    bindings.write_text(
        json.dumps(
            {
                "format": "hexkl_weight_bindings_v1",
                "weights": [
                    {
                        "function_symbol": "main",
                        "argument_index": 1,
                        "tensor_name": "weight",
                    }
                ],
            }
        )
    )
    weights = tmp_path / "weights.safetensors"
    source = (np.arange(64 * 32).reshape(64, 32) % 257 - 128).astype(np.float32)
    save_file({"weight": source}, str(weights))
    output, prepared, packed = (
        tmp_path / name for name in ("plan.json", "prepared.mlir", "packed.safetensors")
    )
    subprocess.run(
        [
            sys.executable,
            str(Path(packer.__file__)),
            "--weights",
            str(weights),
            "--output",
            str(packed),
            "--manifest",
            str(tmp_path / "manifest.json"),
            "--linalg",
            str(linalg),
            "--bindings",
            str(bindings),
            "--mapping",
            str(output),
            "--prepared-ir",
            str(prepared),
            "--optimizer",
            optimizer,
        ],
        check=True,
    )
    plan = json.loads(output.read_text())
    assert len(plan["tensors"]) == 1
    assert plan["tensors"][0]["packed_argument_index"] == 1
    assert plan["functions"][0]["argument_count"] == 3
    assert plan["prepared_ir_sha256"] == packer.sha256_bytes(prepared.read_bytes())
    assert "linalg.transpose" not in prepared.read_text()
    assert 'rhs_prepacked_layout = "hexkl_wh"' in prepared.read_text()
    assert "hexkl.prepacked.wh" not in prepared.read_text()
    np.testing.assert_array_equal(
        load_file(str(packed))["weight"], reference_wh(source.T.astype(np.float16))
    )


@pytest.mark.parametrize("flag", ["--prepack", "--prepack-weights"])
def test_launcher_prepack_contract_and_cache(tmp_path, monkeypatch, flag):
    monkeypatch.setenv("HEXKL_OPT", "test-optimizer")
    weights, mapping, tensors = inputs(tmp_path, packer.LAYOUT_F16)
    original = weights.read_bytes()
    (tmp_path / "gemma.linalg").write_text("source IR")
    (tmp_path / "weights_metadata.json").write_text(
        json.dumps({"names": ["weight"], "kept_var_idx": [0]})
    )
    out = tmp_path / "run"
    arguments = [
        "--gemma-root",
        str(tmp_path),
        "--out-dir",
        str(out),
        "--skip-run",
        "--enable-hexkl",
        flag,
    ]

    def prepare(linalg, bindings, plan, *, optimizer, prepared_ir):
        assert linalg.read_text() == "source IR"
        assert json.loads(bindings.read_text())["weights"] == [
            {"function_symbol": "main", "argument_index": 0, "tensor_name": "weight"}
        ]
        plan.parent.mkdir(parents=True, exist_ok=True)
        plan.write_bytes(mapping.read_bytes())
        prepared_ir.write_text("compiler-prepared IR")

    def compile_model(args, options_path, options):
        assert args.linalg.read_text() == "compiler-prepared IR"
        assert args.weights == tmp_path / "weights_wh.safetensors"
        assert load_file(str(args.weights))["weight"].dtype == np.float16
        args.obj.write_bytes(b"compiled packed model")

    monkeypatch.setattr(packer, "prepare_inputs", prepare)
    monkeypatch.setattr(run_gemma, "run_compile", compile_model)
    assert run_gemma.main(arguments) == 0
    assert weights.read_bytes() == original
    np.testing.assert_array_equal(
        load_file(str(tmp_path / "weights_wh.safetensors"))["weight"],
        reference_wh(tensors["weight"].T.astype(np.float16)),
    )
    monkeypatch.setattr(
        run_gemma, "run_compile", lambda *_: pytest.fail("cache recompiled")
    )
    monkeypatch.setattr(packer, "pack_wh_f16", lambda *_: pytest.fail("cache repacked"))
    assert run_gemma.main(arguments + ["--skip-compile"]) == 0
    with pytest.raises(ValueError, match="Packed build changed"):
        run_gemma.main(
            arguments + ["--skip-compile", "--hexkl-runtime-reuse-schedule", "legacy"]
        )
    with pytest.raises(ValueError, match="requires --prepack"):
        run_gemma.main(arguments[:-1] + ["--skip-compile"])


def test_launcher_prepack_directory_requires_flag(tmp_path):
    with pytest.raises(ValueError, match="--prepack-dir requires --prepack"):
        run_gemma.main(
            [
                "--gemma-root",
                str(tmp_path),
                "--skip-run",
                "--prepack-dir",
                str(tmp_path),
            ]
        )
