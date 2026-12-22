# StableHLO + Hexagon-MLIR Setup

Complete the general [Hexagon-MLIR User Guide](../../user-guide.md), selecting the StableHLO/Gemma
requirements in [Python package setup](../../user-guide.md#install-python-packages).

## Environment setup

If running from a fresh terminal, activate the environment and source the
project setup:

```bash
conda activate main
cd /path/to/your/hexagon-mlir
source scripts/set_local_env.sh
```

If importing `torch_xla` reports that `libpython3.12.so` cannot be found, add
the active Python installation's library directory to `LD_LIBRARY_PATH`:

```bash
PYTHON_LIBDIR=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'), end='')")
export LD_LIBRARY_PATH="${PYTHON_LIBDIR}:${LD_LIBRARY_PATH}"
```

Set the environment variables for your local device before running the examples:

```bash
export ANDROID_HOST=<device-host-address>
export ANDROID_SERIAL=<device-serial>
```

## Choose a workflow

- To export and run Gemma3 300M from a Torch checkpoint, follow the [Torch checkpoint workflow](torch_checkpoint_workflow.md).
- To run the StableHLO kernel examples or write and test your own kernel, follow the [StableHLO kernel workflow](stablehlo_kernel_workflow.md).
