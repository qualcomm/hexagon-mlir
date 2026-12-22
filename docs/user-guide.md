# Hexagon-MLIR User Guide

## Table of Contents

- [Introduction](#introduction)
- [Prerequisites](#prerequisites)
  - [System Requirements](#system-requirements)
  - [Required Permissions](#required-permissions)
- [Setup](#setup)
  - [System Packages](#system-packages)
  - [Python Setup](#python-setup)
  - [Set Hexagon architecture](#set-hexagon-architecture)
- [Building Hexagon-MLIR Compiler](#building-hexagon-mlir-compiler)
  - [Clone Repository](#clone-repository)
  - [Software Dependencies](#software-dependencies)
    - [Install Python Packages](#install-python-packages)
    - [Install Hexagon SDK and Tools](#install-hexagon-sdk-and-tools)
    - [Build Verified LLVM](#build-verified-llvm)
    - [Setup Host Toolchain LLVM](#setup-host-toolchain-llvm)
    - [Build Hexagon-MLIR](#build-hexagon-mlir)
    - [Set Environment Variables for Testing](#set-environment-variables-for-testing)
- [Verify the Setup](#verify-the-setup)
  - [Step 1: Verify Build Tools](#step-1-verify-build-tools)
  - [Step 2: Run LIT Tests](#step-2-run-lit-tests)
  - [Step 3: Run Triton Test](#step-3-run-triton-test)
  - [Step 4: Run PyTorch Test](#step-4-run-pytorch-test)
- [Additional Resources](#additional-resources)
  - [MLIR Resources](#mlir-resources)
  - [Triton Resources](#triton-resources)

## Introduction
This user guide provides instructions for setting up and installing Qualcomm Hexagon-MLIR compiler,
 and executing end-to-end tests on Qualcomm Hexagon NPUs.

## Prerequisites
### System Requirements
- **Operating System**: Ubuntu 22.04 (recommended)
- **Python Version**: Python >=3.12 (required)
- **Hardware**: Qualcomm Hexagon NPU (tested architectures - v73, v75, v79)
- **Device Access**: Access to Qualcomm Hexagon NPU enabled device

### Required Permissions
- Root/sudo access for system package installation
- Device access permissions for Hexagon NPU hardware
- Network access for downloading dependencies

## Setup

### System Packages
The following system packages are required:
```bash
# Essential build tools
sudo add-apt-repository ppa:ubuntu-toolchain-r/test
sudo apt-get update
sudo apt-get upgrade
sudo apt-get dist-upgrade

sudo apt-get install -y build-essential cmake ninja-build git wget curl
sudo apt-get install -y python3-dev python3-pip python3-venv
sudo apt-get install -y clang-format

# C++ compiler setup
sudo apt-get install -y g++-9 libstdc++-12-dev
```

### Python Setup
Set up a Python >=3.12 environment for your selected workflow (e.g. using [conda](https://anaconda.org/anaconda/conda)):
```bash
mkdir -p ./miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ./miniconda3/miniconda.sh
bash ./miniconda3/miniconda.sh -b -u -p ./miniconda3
rm -rf ./miniconda3/miniconda.sh
./miniconda3/bin/conda init bash
conda create --name main python=3.12
conda activate main
```

### Set Hexagon architecture
Set the Hexagon architecture version according to your target device.
For example, if you are targeting v75,
```
export HEXAGON_ARCH_VERSION=75
```

## Building Hexagon-MLIR Compiler
###  Clone Repository
```bash
# Clone the main repository with submodules
git clone https://github.com/qualcomm/hexagon-mlir.git --recurse-submodules
cd hexagon-mlir
export HEXAGON_MLIR_ROOT=$PWD
export TRITON_ROOT=$HEXAGON_MLIR_ROOT/triton
```

### Software Dependencies
- **Python Packages**:
  - [`hexagon-mlir-requirements.txt`](../ci/hexagon-mlir-requirements.txt)
  - [`torch-requirements.txt`](../ci/torch-requirements.txt) (only for Torch-MLIR workflows)
  - [`stablehlo-requirements.txt`](../ci/stablehlo-requirements-pub.txt) (only for StableHLO workflows)
- **Hexagon SDK**: Version 6.6.0.0
- **Hexagon Tools**: Version 19.0.02
- **LLVM/MLIR**: Custom build for Hexagon target
- **Host Toolchain**: clang+llvm-13.0.1
- **(Optional) Hexagon Kernel Library**: Version 1.0.0-beta2 (hexkl-1.0-beta.2)

Set up steps follow the above order:

### Install Python Packages

Install the universal Hexagon-MLIR dependencies. Then, install the dependencies
for your chosen workflow:

```bash
pip install -r ci/hexagon-mlir-requirements.txt
```

For Torch-MLIR:

```bash
pip install -r ci/torch-requirements.txt
```

For StableHLO:

```bash
pip install -r ci/stablehlo-requirements-pub.txt
```

### Install Hexagon SDK and Tools
Skip the download/install steps if you already have access to:
- Hexagon SDK 6.6.0.0
- Hexagon Tools 19.0.02
- (Optional) Hexagon Kernel Library 1.0.0-beta2 (hexkl-1.0-beta.2)

#### QPM For Internal (to Qualcomm) Developers 
1. Join [hexagonsdk.users](https://lists.qualcomm.com/ListManager?match=eq&field=default&query=hexagonsdk.users)
2. Download and install QPM from [an internal source](https://qpm.qualcomm.com/#/main/tools/details/QPM3)

#### QPM For External (to Qualcomm) Developers
Download and install QPM from [here](https://softwarecenter.qualcomm.com/catalog/item/QPM3).
<!-- TODO: Add an installation option (once we find one) that doesn't require QPM credentials -->

#### Download and Install via QPM
Install Hexagon SDK 6.6.0.0:
```bash
# Login and activate license
qpm-cli --login
qpm-cli --license-activate hexagonsdk6.x
# Set SDK_INSTALL_PATH to your desired install location
qpm-cli --extract hexagonsdk6.x --version 6.6.0.0 --path $SDK_INSTALL_PATH
```
Install Hexagon Tools 19.0.02 (open access, no QPM needed):
```bash
# Set TOOLS_INSTALL_PATH to your desired install location
mkdir -p $TOOLS_INSTALL_PATH && cd $TOOLS_INSTALL_PATH
wget https://softwarecenter.qualcomm.com/api/download/software/tools/Hexagon_open_access/Linux/Debian/19.0.02/Hexagon_open_access.Core.19.0.02.Linux-Any.tar.gz
tar -xzf Hexagon_open_access.Core.19.0.02.Linux-Any.tar.gz
```

#### Configure Hexagon Dependencies
```bash
# If skipping the download steps, see above for how SDK_INSTALL_PATH and TOOLS_INSTALL_PATH must be set
# Run SDK setup script (setting HEXAGON_SDK_ROOT)
source $SDK_INSTALL_PATH/setup_sdk_env.source
# Set tools path
export HEXAGON_TOOLS=$TOOLS_INSTALL_PATH/Tools
# Optional: download and extract HexKL (hexkl-1.0-beta.2)
wget https://softwarecenter.qualcomm.com/api/download/software/tools/Hexagon_KL/Linux/Debian/1.0.0-beta2/hexkl-1.0-beta.2.zip
unzip -q hexkl-1.0-beta.2.zip
# Set HEXKL_ROOT to the HexKL(Hexagon kernel library) installation path
export HEXKL_ROOT=<HEXKL_INSTALL_PATH>/hexkl_addon
```

### Build Verified LLVM
```bash
# scripts/build_hexagon_mlir.sh clones and builds LLVM (Hexagon backend, lld, clang)
# at the SHA verified for hexagon-mlir (triton/cmake/llvm-hash.txt) and installs it
# to ../LLVM_DIR/llvm-project/build/install. scripts/set_local_env.sh exports it as LLVM_DIR.
bash scripts/build_hexagon_mlir.sh
```

### Setup Host Toolchain LLVM
Download and install host toolchain:
```bash
wget https://github.com/llvm/llvm-project/releases/download/llvmorg-13.0.1/clang+llvm-13.0.1-x86_64-linux-gnu-ubuntu-18.04.tar.xz
tar -xf clang+llvm-13.0.1-x86_64-linux-gnu-ubuntu-18.04.tar.xz
export HOST_TOOLCHAIN=$(pwd)/clang+llvm-13.0.1-x86_64-linux-gnu-ubuntu-18.04
export PATH=$HOST_TOOLCHAIN/bin:$PATH
```

###  Build Hexagon-MLIR
```bash
# Build the Hexagon-MLIR backend
cd $TRITON_ROOT
TRITON_HOME=$HEXAGON_MLIR_ROOT/.. \
TRITON_PLUGIN_DIRS="$HEXAGON_MLIR_ROOT/triton_shared;$HEXAGON_MLIR_ROOT/qcom_hexagon_backend" \
TRITON_BUILD_WITH_CLANG_LLD=1 \
TRITON_BUILD_WITH_CCACHE=true \
LLVM_INCLUDE_DIRS=$LLVM_INSTALL_DIR/include \
LLVM_LIBRARY_DIR=$LLVM_INSTALL_DIR/lib \
LLVM_SYSPATH=$LLVM_INSTALL_DIR \
pip install -e . --no-build-isolation --verbose
cd $HEXAGON_MLIR_ROOT
# This builds:
# - Triton with Hexagon backend
# - linalg-hexagon-opt, linalg-hexagon-translate, triton-shared-opt
# - Python bindings
```

### Set Environment Variables for Testing
```bash
export TRITON_SHARED_OPT_PATH=$TRITON_ROOT/build/cmake.linux-x86_64-cpython-3.12/third_party/triton_shared/tools/triton-shared-opt/triton-shared-opt
export PATH=$TRITON_ROOT/build/cmake.linux-x86_64-cpython-3.12/third_party/qcom_hexagon_backend/bin/:$TRITON_ROOT/build/cmake.linux-x86_64-cpython-3.12/third_party/triton_shared/tools/triton-shared-opt:$PATH
export PYTHONPATH=$TRITON_ROOT/python:$HEXAGON_MLIR_ROOT:$PYTHONPATH
```

## Verify the Setup
### Step 1: Verify Build Tools
Check that the build was successful by locating key tools:
```bash
# Find the main developer tool
find . -name linalg-hexagon-opt
# Expected output: ./triton/build/cmake.linux-x86_64-cpython-3.12/third_party/qcom_hexagon_backend/bin/linalg-hexagon-opt

# Verify tool is accessible
which linalg-hexagon-opt
```

### Step 2: Run LIT Tests
```bash
lit triton/build/cmake.linux-x86_64-cpython-3.12/third_party/qcom_hexagon_backend/test/
```

### Step 3: Run Triton Test
If you have access to a Qualcomm NPU device, please set the variables ANDROID_HOST and ANDROID_SERIAL to the host name and hexagon device number.
 You can then run an end-to-end compilation and execution flow using the following command:
```bash
# Compile and execute a simple Triton kernel
pytest -sv test/python/triton/test_vec_add.py
```

### Step 4: Run PyTorch Test
There are more details under docs/tutorials/torch-mlir, but treat the following as a cheatsheet to run an end-to-end PyTorch test:
```bash
# Compile and execute PyTorch Softmax test
pytest -sv test/python/torch-mlir/test_softmax_torch.py
```

### Input Transfer

Generated launchers use up to four size-balanced ADB workers for input sets of
at least 64 MiB. Smaller sets and runtime files use serial ADB. No device helper
is needed. All workers finish before DSP execution; a transfer failure stops
the launch. Destination filenames must be unique. A failed transfer can leave
partial files; the complete input set is not an atomic transaction.

#### Internal-Use Rsync Transfer

This opt-in experiment is for internal use. External distribution is not approved.

Host rsync runs on the PC; Android rsync runs on the handset. They use the same
transfer protocol but different executable formats and system libraries. A
Linux PC binary, including Linux AArch64, cannot replace an Android binary.
Build the handset executable with the Android NDK for Android AArch64.
Both executables must support zstd and must be installed separately.
The default paths are `/usr/bin/rsync` on the host and `/data/local/tmp/rsync`
on Android. `HEXAGON_RSYNC` and `HEXAGON_ANDROID_RSYNC` override these paths.

DevCompute machines normally have rsync preinstalled, but `PATH` can select
an older version. Check `command -v rsync` and `rsync --version`; also check
`/usr/bin/rsync --version` before installing anything. Our host had version
3.0.9 on `PATH` and version 3.2.7 with zstd at `/usr/bin/rsync`.
On Ubuntu or Debian,
install the system package if it is missing:

```bash
sudo apt-get update
sudo apt-get install rsync
/usr/bin/rsync --version
```

The version output must list `zstd`. A newer version without zstd support is
not sufficient. For other Linux distributions, use their rsync package. For
a source build, follow [upstream rsync's installation instructions](https://github.com/RsyncProject/rsync/blob/master/INSTALL.md),
including the zstd and xxHash development libraries. Set `HEXAGON_RSYNC` if
the executable is not installed at `/usr/bin/rsync`.

The following standalone build uses upstream release archives. It does not
need an IREE checkout, Bazel, or a compiler-plugin build. Install the
[Android NDK](https://developer.android.com/ndk/downloads) and set
`ANDROID_NDK_HOME` to its absolute directory path. The host needs `curl`, `tar`, `make`,
`sha256sum`, and a POSIX shell. This example targets Android AArch64, API 28:

```bash
set -euo pipefail
: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to the installed NDK}"
WORK="${WORK:-$(mktemp -d)}"
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)
cd "$WORK"
TC="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64"
CC="$TC/bin/aarch64-linux-android28-clang"
CXX="$TC/bin/aarch64-linux-android28-clang++"
AR="$TC/bin/llvm-ar"

curl -fLO https://github.com/RsyncProject/rsync/releases/download/v3.5.1/rsync-3.5.1.tar.gz
curl -fLO https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz
curl -fL https://github.com/Cyan4973/xxHash/archive/refs/tags/v0.8.3.tar.gz -o xxhash-0.8.3.tar.gz
sha256sum -c <<'SHA256'
c55f9c9dc10fb8bec397b399a0fdded53cc9a2d8e30891bb0d63724d25c37bef  rsync-3.5.1.tar.gz
eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3  zstd-1.5.7.tar.gz
aae608dfe8213dfd05d909a57718ef82f30722c392344583d3f39050c7f29a80  xxhash-0.8.3.tar.gz
SHA256
for archive in rsync-3.5.1.tar.gz zstd-1.5.7.tar.gz xxhash-0.8.3.tar.gz; do
  tar -xf "$archive"
done
mkdir -p "$WORK/include" "$WORK/lib"
make -C zstd-1.5.7/lib -j4 libzstd.a CC="$CC" AR="$AR"
cp zstd-1.5.7/lib/libzstd.a "$WORK/lib/"
cp zstd-1.5.7/lib/zstd.h zstd-1.5.7/lib/zstd_errors.h xxHash-0.8.3/xxhash.h "$WORK/include/"
"$CC" -O2 -c xxHash-0.8.3/xxhash.c -o xxhash.o
"$AR" rcs "$WORK/lib/libxxhash.a" xxhash.o
cd rsync-3.5.1
CC="$CC" CXX="$CXX" AR="$AR" CPPFLAGS="-I$WORK/include" LDFLAGS="-L$WORK/lib" \
  ./configure --host=aarch64-linux-android --with-included-zlib --with-included-popt \
  --disable-md2man --disable-openssl --disable-lz4 --disable-idn \
  --disable-iconv --disable-locale --disable-acl-support --disable-xattr-support
grep -q '^#define SUPPORT_ZSTD 1' config.h
grep -q '^#define SUPPORT_XXHASH 1' config.h
make -j4 rsync
cp rsync "$WORK/rsync-android"
printf 'Android executable: %s/rsync-android\n' "$WORK"
```

This builds zstd and xxHash into rsync. It disables optional desktop features
that are not needed for plain input-file transfers. It was tested with NDK
28.2.13676358 on an Android AArch64 handset, including a 64 MiB transfer and
an unchanged-file repeat. All independently pulled files matched their sources.
These are functional checks, not new full-model benchmarks.
Another approved Android build is also usable if its version output lists `zstd`.

On an owned handset, deploy `$WORK/rsync-android` from the build above.
This build needs only Android's system `libc.so` and `libdl.so`; no extra
`libc++_shared.so` or IREE runtime bundle is needed:

```bash
adb -H "$ANDROID_HOST" -s "$ANDROID_SERIAL" push "$WORK/rsync-android" /data/local/tmp/rsync
adb -H "$ANDROID_HOST" -s "$ANDROID_SERIAL" shell chmod 700 /data/local/tmp/rsync
adb -H "$ANDROID_HOST" -s "$ANDROID_SERIAL" shell \
  'LD_LIBRARY_PATH=/data/local/tmp /data/local/tmp/rsync --version'
```

Confirm that the Android output also lists `zstd`. Create and own the input
destination directory, then use the standalone command:

```bash
adb -H "$ANDROID_HOST" -s "$ANDROID_SERIAL" shell mkdir -p /data/local/tmp/model-inputs
python qcom_hexagon_backend/backend/fast_transfer.py --fast-transfer \
  --destination /data/local/tmp/model-inputs weights/*.bin
```

Set `ANDROID_HOST` and `ANDROID_SERIAL`, or pass `--host` and `--serial`.
For generated launchers, set `HEXAGON_FAST_TRANSFER=1`. Input sets below
64 MiB retain the default ADB path; larger sets use up to four rsync streams
with zstd level 1 and checksum checks. Runtime files still use ADB. All streams
finish before DSP execution, and a failed stream prevents launch.
This option does not install rsync or change DSP input loading.
Unchanged-file reuse requires the same destination and retained input files.
The executor normally removes its run directory after execution; the fast-transfer
option does not change that cleanup policy.
No rsync source or binary is included. Review licensing before distributing a
deployment bundle. Inputs must remain unchanged during transfer.
Rsync uses temporary files and rename; overwriting an existing file can need
additional free storage up to that file's size.

## Additional Resources

### MLIR Resources
- [MLIR Documentation](https://mlir.llvm.org/) - MLIR project documentation
- [MLIR Dialects](https://mlir.llvm.org/docs/Dialects/) - Available MLIR dialects

### Triton Resources
- [OpenAI Triton](https://github.com/openai/triton) - Main Triton repository
- [Triton Language Reference](https://triton-lang.org/main/python-api/triton.language.html) - Language documentation
- [Triton Tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html) - Learning resources
- [Triton-Shared Middle Layer](https://github.com/facebookincubator/triton-shared) - Triton to Linalg toolchain


