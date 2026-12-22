# Building the Hexagon-MLIR Wheel

Use this document to produce a distributable Hexagon-MLIR `.whl` from source. To install a pre-built wheel, see `docs/wheel_install.md` instead.

## Build Environment

Before building, make sure the following environment variables are set. `scripts/set_local_env.sh` provides project defaults:

```bash
# BASE_DIR is the directory containing HEXAGON_TOOLS/, HEXAGON_SDK/ and HEXKL_DIR/
# created by scripts/build_hexagon_mlir.sh (the parent of the repository).
export HEXAGON_TOOLS_VERSION=19.0.02
export HEXAGON_TOOLS=$BASE_DIR/HEXAGON_TOOLS/Tools
export HEXAGON_ARCH_VERSION=75
export HEXAGON_SDK_VERSION=6.6.0.0
export HEXAGON_SDK_ROOT=$BASE_DIR/HEXAGON_SDK/Hexagon_SDK/$HEXAGON_SDK_VERSION
```

## Build Command

From the project root, build the wheel with the default upstream LLVM:

```bash
./local_build.sh --wheel
```

To choose a different LLVM source, use the LLVM options supported by typical use of `local_build.sh`

```bash
./local_build.sh --wheel --downstream-llvm
./local_build.sh --wheel -p /path/to/llvm/install
```

## Build Output

The expected output is a wheel such as:

```bash
triton/build/dist/hexagon_mlir-*.whl
```

The wheel build also stages intermediate artifacts under `triton/build/`. So, removing `triton/build/` also cleans a wheel build.