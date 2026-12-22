# Installing and Validating a Prebuilt Hexagon-MLIR Wheel

Use this document to install and validate a Hexagon-MLIR `.whl`. To build a wheel from source, see `docs/wheel_build.md` instead.

## 1. Install the Wheel

We recommend a clean environment so the installed wheel is not mixed with an editable/source checkout.

Given that the wheel location is found at `$HEXAGON_MLIR_WHL`, install it with:

```bash
python -m pip install $HEXAGON_MLIR_WHL
```

To explicitly install the CPU PyTorch wheel dependency with hexagon-mlir, run:

```bash
python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  $HEXAGON_MLIR_WHL
```

Now, verify that Python imports Triton from the expected wheel/venv:

```bash
python - <<'PY'
import triton
print("triton module:", triton.__file__)
print("triton version:", triton.__version__)
print("hexagon build metadata:", triton.get_hexagon_mlir_build_metadata())
PY
```

The build metadata should include the `HEXAGON_TOOLS_VERSION`, `HEXAGON_ARCH_VERSION`, and `HEXAGON_SDK_VERSION` values captured when the wheel was built.

## 2. Set Runtime Environment Variables

The wheel bundles the Hexagon-MLIR Python package, Triton plugin, `triton-shared-opt`, Hexagon MLIR tools, and runtime objects. It still needs the external Qualcomm toolchain/SDK paths available at runtime.

Set the Hexagon toolchain/SDK variables to match the environment used to build the wheel. The following example values are the default (taken from `scripts/set_local_env.sh`). Adjust them if your wheel was built with different dependencies.

```bash
# BASE_DIR is the directory containing HEXAGON_TOOLS/, HEXAGON_SDK/ and HEXKL_DIR/
# created by scripts/build_hexagon_mlir.sh (the parent of the repository).
export HEXAGON_TOOLS_VERSION=19.0.02
export HEXAGON_TOOLS=$BASE_DIR/HEXAGON_TOOLS/Tools
export HEXAGON_ARCH_VERSION=75
export HEXAGON_SDK_VERSION=6.6.0.0
export HEXAGON_SDK_ROOT=$BASE_DIR/HEXAGON_SDK/Hexagon_SDK/$HEXAGON_SDK_VERSION
export HEXKL_ROOT=$BASE_DIR/HEXKL_DIR/hexkl_addon
```

Make sure `adb` is available on your `PATH`.

## 3. Run the Validation Test

Set the Android environment variables for your device:

```bash
export ANDROID_HOST=<android-host>
export ANDROID_SERIAL=<android-serial>
```

From the project root, run:

```bash
pytest -s --tb=short test/python/triton/test_sum.py
```

## Quick Troubleshooting

- If `ImportError: cannot import name 'getenv' from 'triton._C.libtriton' (unknown location)`, run `unset PYTHONPATH` and reinstall the wheel. This prevents the Triton install from shadowing a pre-existing source tree.
- If `TRITON_SHARED_OPT_PATH is not set`, verify the installed wheel is being imported. The wheel should find packaged `triton-shared-opt` automatically.
- If `<NEEDED_ENV_VAR> variable needed in the environment!`, verify that all the environment variables specified in [(2)](#2-set-runtime-environment-variables) are set and resolve to a real path.
- If SDK libraries are missing, confirm `HEXAGON_SDK_ROOT`, `HEXAGON_SDK_VERSION`, and `HEXAGON_ARCH_VERSION` match the wheel build metadata.
- If `adb` cannot see the device, verify `ANDROID_HOST` and `ANDROID_SERIAL` are both set