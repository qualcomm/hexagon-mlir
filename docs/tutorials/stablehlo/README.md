# StableHLO Tutorials

These tutorials cover the StableHLO-to-Linalg-to-Hexagon-MLIR workflow. Start
with the shared setup, then follow either the model-checkpoint path or the
hand-authored-kernel path.

## Workflows

1. [Setup](setup.md) — Python 3.12 dependencies, Hexagon-MLIR build, and device configuration.
2. [Torch checkpoint workflow](torch_checkpoint_workflow.md) — export Gemma3 300M from a PyTorch checkpoint, pack weights, and run on device; includes large-model support and a Gemma2 2B demo.
3. [StableHLO kernel workflow](stablehlo_kernel_workflow.md) — run the elementwise-add, softmax, and RMS norm examples, then build your own kernel test from StableHLO.
4. [HexKL scales](hexkl_scales.md) — optional activation-scale generation for models whose matmul values exceed the FP16 range.
