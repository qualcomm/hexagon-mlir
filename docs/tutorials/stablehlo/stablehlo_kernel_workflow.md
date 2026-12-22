# StableHLO Kernel Workflow

This tutorial starts after completing [StableHLO setup](setup.md). It uses
hand-authored StableHLO as the input.

```text
StableHLO.mlir -> jaxlib StableHLO-to-Linalg -> Hexagon object -> device
```

## Run the included examples

The examples are intentionally small and focus on common ML kernels:

| Example | StableHLO fixture | Pytest launcher | C++ wrapper | Operation |
| --- | --- | --- | --- | --- |
| Elementwise add | [`elementwise_add.mlir`](../../../test/python/mlir/stablehlo/add/elementwise_add.mlir) | [`test_elementwise_add.py`](../../../test/python/mlir/stablehlo/add/test_elementwise_add.py) | [`wrapper.cpp`](../../../test/python/mlir/stablehlo/add/wrapper.cpp) | `stablehlo.add`, `8x16xf32` |
| Softmax | [`softmax.mlir`](../../../test/python/mlir/stablehlo/softmax/softmax.mlir) | [`test_softmax.py`](../../../test/python/mlir/stablehlo/softmax/test_softmax.py) | [`wrapper.cpp`](../../../test/python/mlir/stablehlo/softmax/wrapper.cpp) | Row-wise reduce, broadcast, exponential, and divide; `8x16xf32` |
| RMS norm | [`rms_norm.mlir`](../../../test/python/mlir/stablehlo/rms_norm/rms_norm.mlir) | [`test_rms_norm.py`](../../../test/python/mlir/stablehlo/rms_norm/test_rms_norm.py) | [`wrapper.cpp`](../../../test/python/mlir/stablehlo/rms_norm/wrapper.cpp) | Row-wise square/reduce/scale/sqrt/divide; `8x32xf32` |

These three tests are skipped by default. From the repository root, set
the opt-in variable and run any (or all) of the tests:

```bash
export HEXAGON_MLIR_STABLEHLO_TESTS=1
pytest -sv \
  test/python/mlir/stablehlo/add/test_elementwise_add.py \
  test/python/mlir/stablehlo/softmax/test_softmax.py \
  test/python/mlir/stablehlo/rms_norm/test_rms_norm.py
```

## Write a custom StableHLO test

Create a directory under `test/python/mlir/stablehlo/`, for example:

```text
test/python/mlir/stablehlo/my_add/
  my_add.mlir
  test_my_add.py
  wrapper.cpp
```

Write your StableHLO kernel as a public function with static I/O shapes. The
function name will also be used by the C++ wrapper. As an example, here's
a binary elementwise add:

```mlir
module {
  func.func public @my_add(
      %lhs: tensor<8x16xf32>, %rhs: tensor<8x16xf32>) -> tensor<8x16xf32> {
    %sum = stablehlo.add %lhs, %rhs : tensor<8x16xf32>
    return %sum : tensor<8x16xf32>
  }
}
```

### Add a python launcher

The python launcher drives compilation and runs the program on device.

The helper `lower_stablehlo_to_linalg()` in
`scripts/gemma_specific_scripts/gemma_torch_xla_export/stablehlo_to_linalg.py`
handles lowering StableHLO IR to Linalg. Use it in the python test launcher as
follows:

```python
linalg_path = lower_stablehlo_to_linalg(
    STABLEHLO_FIXTURE, tmp_path / "linalg.mlir"
)
```

Next, add the call to lower the Linalg to a hexagon object and run. Set
`func_name` to your StableHLO function name without the `@`. You may also
set optimization or debug flags through the `options` dict. See
[hexagon_options.py](../../../qcom_hexagon_backend/backend/hexagon_options.py)
for the available compiler options.

```python
options = {key: str(value) for key, value in HexagonOptions().__dict__.items()}
MLIRHexagonLauncher.run_mlir_with_custom_cpp_wrapper(
    str(linalg_path),
    str(CPP_WRAPPER),
    True,
    options,
    func_name="my_add",
)
```

### Write the C++ wrapper

The C++ wrapper:
 - Creates and initializes the input tensors
 - Calls the compiled kernel
 - Compares the kernel output to the computed reference

The signature for your kernel is automatically generated based on your definition.
You must provide and call a matching declaration. The declaration must be written with:
 - The linkage and type `extern "C" void`
 - The prefix `_mlir_ciface_`
   - If our StableHLO function is named `@my_add`, the C-interface name must be `_mlir_ciface_my_add`
 - The outputs and inputs defined as [MemRefDescriptors](https://mlir.llvm.org/doxygen/classmlir_1_1MemRefDescriptor.html)
   - The output arguments must come first, followed by the inputs

See the following example, where each argument is `tensor<8x16xf32>`:

```cpp
extern "C" void _mlir_ciface_my_add(
    MemRefDescriptor<float, 2> *result,
    MemRefDescriptor<float, 2> *lhs,
    MemRefDescriptor<float, 2> *rhs);
```

The `Tensor<T, N>` helper owns the test buffers. Its shape initializer is
`{{sizes}, {strides}, alignment}` followed by a `MemType`. The below examples
(`lhs` and `rhs`) are 2 contiguous row-major matrices:

```cpp
Tensor<float, 2> lhs({{8, 16}, {16, 1}, 128}, MemType::HEAP);
Tensor<float, 2> rhs({{8, 16}, {16, 1}, 128}, MemType::HEAP);
```

Call `toMemRefDesc()` on each tensor to get the `MemRefDescriptor` expected by your kernel.
Uninitialized tensors can pass default-constructed descriptors:

```cpp
MemRefDescriptor<float, 2> *lhs_desc = lhs.toMemRefDesc();
MemRefDescriptor<float, 2> *rhs_desc = rhs.toMemRefDesc();
MemRefDescriptor<float, 2> result{};
// Initialize the input buffers.
initialize_inputs(*lhs_desc, *rhs_desc);
```

Then, add the kernel call. `benchmark_time_us` averages the runtime over `ITERS` iterations:

```cpp
#define ITERS 5
const uint64_t elapsed_us = benchmark_time_us(
    ITERS, [&]() { _mlir_ciface_elementwise_add(&result, lhs_desc, rhs_desc); });

```

Finally, save the test report so the launcher is able to capture and display the output:
```cpp
TestReport report("my_add", elapsed_us, "us",
                    passed ? Result::Pass : Result::Fail);
report.save();
```

See the three examples for a complete view of how to set up these test files.

### Run your test

Run your test with the opt-in variable:

```bash
HEXAGON_MLIR_STABLEHLO_TESTS=1 pytest -sv \
  test/python/mlir/stablehlo/my_add/test_my_add.py
```