# ===- compiler.py ----------------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

import functools
import os
import re
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any, no_type_check

from triton._C.libtriton import ir, passes, qcom_hexagon_backend  # type: ignore
from triton.backends.compiler import BaseBackend, GPUTarget

# Temporary measure to compile .so for HTP without calling the Triton driver
from triton.backends.qcom_hexagon_backend import knobs
from triton.backends.qcom_hexagon_backend.hexagon_executor import HexagonExecutor
from triton.backends.qcom_hexagon_backend.utils import (
    PackedMetadata,
    parse_return_types,
)

from .hexagon_options import HexagonOptions

# This file is part of a small subset of python files that uses some type-annotations
# and it passes type-verification with mypy (a type checker).
# To typecheck this set of files, do:
# mypy compiler.py hexagon_executor.py hexagon_launcher_base.py torch_mlir_hexagon_launcher.py triton_hexagon_launcher.py --follow-untyped-imports --check-untyped-defs


# Triton signature dtype string -> natural element alignment in bytes.
# A leading "*" denotes a pointer; we use the pointee's element size, which is
# the safe lower bound on a pointer's divisibility (the C alignment of any T*).
_DTYPE_BYTE_SIZES: dict[str, int] = {
    "i1": 1,
    "u1": 1,
    "i8": 1,
    "u8": 1,
    "i16": 2,
    "u16": 2,
    "fp16": 2,
    "bf16": 2,
    "i32": 4,
    "u32": 4,
    "fp32": 4,
    "i64": 8,
    "u64": 8,
    "fp64": 8,
}


def _natural_alignment_for_dtype(dtype) -> int:
    if isinstance(dtype, str):
        s = dtype.lstrip("*")
        if s in _DTYPE_BYTE_SIZES:
            return _DTYPE_BYTE_SIZES[s]
    # No reliable dtype info -> fall back to the lowest-common-denominator
    # divisibility (1 byte) so we never overstate alignment.
    return 1


# Upstream Triton per-tensor element limit.  raise_max_tensor_numel.patch lifts
# it so that MLIR-level NSP sharding can take whole matrices as single blocks;
# every other kernel keeps the upstream limit.
UPSTREAM_MAX_TENSOR_NUMEL = 1048576

_TENSOR_SHAPE_RE = re.compile(r"tensor<((?:\d+x)+)")


def check_tensor_numel(mod, opt) -> None:
    """Reject tensors above the upstream limit."""
    for match in _TENSOR_SHAPE_RE.finditer(str(mod)):
        numel = 1
        for dim in match.group(1).rstrip("x").split("x"):
            numel *= int(dim)
        if numel > UPSTREAM_MAX_TENSOR_NUMEL:
            raise ValueError(
                f"tensor<{match.group(1)}...> has {numel} elements, above the "
                f"limit of {UPSTREAM_MAX_TENSOR_NUMEL}; larger blocks are only "
                "supported with enableNSPSharding"
            )


def _get_triton_shared_opt_path() -> str:
    bin_path = knobs.triton_shared.opt_path.resolve()

    if not bin_path.exists() or not bin_path.is_file():
        raise FileNotFoundError(
            f"Could not find 'triton-shared-opt' at expected location: {bin_path}"
        )
    if not os.access(bin_path, os.X_OK):
        raise PermissionError(
            f"'triton-shared-opt' exists but is not executable: {bin_path}"
        )

    return bin_path


def ttir_to_ttsharedir(mod, options):
    # Get Triton-MLIR as string
    ttir_code = str(mod)
    # Strip debug barriers — no-op on Hexagon, unsupported by triton-shared
    ttir_code = re.sub(
        r"^\s*ttg\.barrier all\b.*$\n?", "", ttir_code, flags=re.MULTILINE
    )
    # Strip llvm.intr.assume — LLVM dialect is not registered in triton-shared-opt
    # so it cannot parse these ops.  They are pure hints with no semantic effect.
    ttir_code = re.sub(
        r"^\s*llvm\.intr\.assume\b.*$\n?", "", ttir_code, flags=re.MULTILINE
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        src_path = tmpdir / "tt.mlir"
        dst_path = tmpdir / "ttshared.mlir"
        src_path.write_text(ttir_code)
        triton_shared_opt_path = _get_triton_shared_opt_path()
        subprocess.check_call(
            [
                triton_shared_opt_path,
                src_path,
                "--triton-to-linalg-experimental",
                "-o",
                dst_path,
            ]
        )

        return dst_path.read_text()


def _populate_metadata_after_lowering(mlir_mod, options, metadata):
    """Populate metadata after lowering for both output paths."""
    # Triton seeds metadata with every option. pack_metadata() accesses this option, so
    # make sure it is always present.
    metadata.setdefault("nspShardingSemantics", False)
    metadata["lwpRecordMode"] = getattr(options, "lwpRecordMode", "timestamps")

    # Tile-search outputs are added to the module by the lowering pipeline, so
    # callers must invoke this helper after translation.
    metadata["numMTiles"] = qcom_hexagon_backend.get_func_i64_attr(
        mlir_mod, metadata["name"], "hexkl_hmx.num_m_tiles", 0
    )
    metadata["executionMode"] = qcom_hexagon_backend.get_func_str_attr(
        mlir_mod, metadata["name"], "hexkl_hmx.execution_mode", ""
    )
    # Small matmuls may be sharded over fewer cores than requested. The
    # launcher must dispatch exactly the grid selected by the sharding pass.
    metadata["nspCores"] = (
        qcom_hexagon_backend.get_func_i64_attr(
            mlir_mod, metadata["name"], "nsp.num_cores", 0
        )
        or options.nspCores
    )


def _preprocess_ttsharedir(mod: str) -> str:
    """Apply temporary textual rewrites required by Hexagon lowering."""
    return re.sub(r"\btt\.scan\b", "ttx.scan", mod)


# NOTE: This func has significant overlap with ttsharedir_to_obj(). This is intentional.
# This is a stopgap solution to allow more control over compiling kernels for QNN custom ops.
# When we later have a better way to pass compilation flags to ttsharedir_to_obj(),
# this function can be deprecated- we'd use ttsharedir_to_obj() in all cases.
def ttsharedir_to_llir(mod: str, options, metadata={}):
    context = ir.context()
    qcom_hexagon_backend.load_dialects(context)
    mod = _preprocess_ttsharedir(mod)
    mlir_mod = qcom_hexagon_backend.parse_mlir_module_from_str(mod, context)

    metadata["name"] = qcom_hexagon_backend.extract_func_name_from_mlir_module(mlir_mod)
    return_values = qcom_hexagon_backend.get_return_list(mlir_mod, metadata["name"])
    metadata["return_types"] = parse_return_types(return_values)

    options_map = {k: str(v) for k, v in (options.__dict__).items()}
    llir = qcom_hexagon_backend.translate_linalg_to_llvmir(mlir_mod, options_map)
    _populate_metadata_after_lowering(mlir_mod, options, metadata)
    return llir


def ttsharedir_to_obj(mod: str, options, metadata={}) -> bytes:
    context = ir.context()
    qcom_hexagon_backend.load_dialects(context)
    mod = _preprocess_ttsharedir(mod)
    mlir_mod = qcom_hexagon_backend.parse_mlir_module_from_str(mod, context)

    # Parses kernel name and return signature from mlir module
    metadata["name"] = qcom_hexagon_backend.extract_func_name_from_mlir_module(mlir_mod)
    return_values = qcom_hexagon_backend.get_return_list(mlir_mod, metadata["name"])
    metadata["return_types"] = parse_return_types(return_values)

    options_map = {k: str(v) for k, v in (options.__dict__).items()}
    # TODO: The lowering pipeline needs to be refactored similar to other Triton backends to
    # have a dynamic pipeline filtered by options with each pass represented by a pybind function.
    # See make_ttgir() in nvidia backend as an example.
    mods_llvmir_bytes = qcom_hexagon_backend.translate_linalg_to_obj(
        mlir_mod, options_map
    )
    _populate_metadata_after_lowering(mlir_mod, options, metadata)
    # Note: translate_linalg_to_obj() now returns a collection of object codes in general,
    # which in the case of the triton flow will only contain one element (i.e. one object code)
    # since there is no separation of constants for the triton flow.
    # So we need to get the first and unique one here
    principal_mod_bytes = mods_llvmir_bytes[0]
    return principal_mod_bytes


# Temporary measure for .so generation, only for Triton-HTP integration
def obj_to_so(mod, metadata={}) -> str:
    tmpdir = Path(tempfile.mkdtemp())
    kernel_code = tmpdir / f"{metadata['name']}.o"
    kernel_code.write_bytes(mod)
    so_path = HexagonExecutor(
        "",
        compile_only=True,
        enable_lwp=metadata.get("enableLWP", False),
        lwp_record_mode=metadata.get("lwpRecordMode", "timestamps"),
    ).generate_shared_object("", kernel_code, htp_kernel_gen=True)
    # Triton's build pipeline caches this stage's output as the compiled
    # artifact, so keep the return type str regardless of what
    # generate_shared_object() hands back internally.
    return str(so_path)


class HexagonBackend(BaseBackend):
    # TODO: Setting the binary extension of the final executable as .o,
    # to be updated to .so if additional stages are added.
    binary_ext = "o"

    # Force the python specialization slow-path in triton's specialize.cc.
    # The native fast path hardcodes a 16-byte alignment check and never
    # returns "D128", which would prevent tt.divisibility=128 from ever being
    # emitted. We need the slow path so backend.get_tensor_specialization is
    # actually called and parse_attr below sees a "D128" key for 128-aligned
    # tensor pointers.
    supports_native_tensor_specialization = False

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        self.version_key = None

    @no_type_check  # Forced to ignore typing since base class uses deprecated annotation
    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == "hexagon"

    # TODO: set version to hexagon version
    #       compute_core_version_key() seems to deprecated, need new approach
    @functools.lru_cache
    def hash(self):
        version = "TODO"
        return f"{version}-{self.target}"

    def parse_attr(self, desc, dtype=None):
        # Delegate to BaseBackend; the Triton patch already wires D128 →
        # tt.divisibility=128, so no extra downgrade logic is needed here.
        # The `specializeKernelToArgAlignment` flag now solely controls whether
        # the llvm-alignment-propagation pass runs in the MLIR pipeline
        # (gated in setLinalgToLLVMOptions / LinalgToLLVMPass), not whether the
        # divisibility annotation is emitted.
        from triton.backends.compiler import BaseBackend

        return BaseBackend.parse_attr(desc, dtype)

    def parse_options(self, opts) -> Any:
        # HEXAGON_ENABLE_ACCURACY lets the user opt out of optimizations that
        # trade numerical accuracy for speed and can therefore cause result
        # mismatches. It is a single global switch (applies to the DSP backend) that maps onto the specific per-optimization option flags
        # -- currently the erf/gelu tanh-composite approximations, which are the
        # fast default and are disabled here when accuracy is requested so those
        # ops fall back to their eager-consistent variants. Setting the option
        # bools here (in addition to the trace-time selection in libdevice.py)
        # folds the choice into the compile hash, so accurate and fast kernels
        # are cached separately. setdefault leaves any explicit per-kernel
        # override in opts untouched.
        enable_accuracy = knobs.hexagon.enable_accuracy

        args = {
            k: opts[k] for k in HexagonOptions.__dataclass_fields__.keys() if k in opts
        }
        if enable_accuracy:
            args.setdefault("enableErfTanhApprox", False)
            args.setdefault("enableGeluTanhApprox", False)
        hexagon_opts = HexagonOptions(**args)

        # When external VTCM scratch is enabled (scratch > 0), automatically
        # configure flags for correct SPMD behavior at compile time so that
        # both the compiled IR and the generated wrapper are consistent:
        # - Disable enableConvertToHexagonmem to prevent VTCMPool from
        #   concurrently trying to allocate VTCM alongside the external pool.
        # - Disable enableHexagonmemCopyToDMA to avoid DMA/thread conflicts.
        # - Enable enableThreadedDispatch so instances run in parallel on
        #   real qurt hardware threads (handled at wrapper generation time).
        # Users do not need to set these flags manually when scratch > 0.
        if hexagon_opts.scratch > 0:
            hexagon_opts = replace(
                hexagon_opts,
                enableMultiThreading=False,
                enableConvertToHexagonmem=False,
                enableVTCMTiling=True,
                enableThreadedDispatch=True,
            )

        return hexagon_opts

    @staticmethod
    def make_ttir(mod, metadata, opt):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        passes.ttir.add_rewrite_tensor_descriptor_to_pointer(
            pm, opt.rewriteDescriptorInboundsFastPath
        )
        # Eliminate bounds check related code, when user asserts absence of
        # partial tiles. Must run AFTER rewrite-tensor-descriptor-to-pointer:
        # TMA-style tt.descriptor_load masks are only materialized by that pass,
        # so running earlier would see no masked loads. block_ptr masks from the
        # frontend survive the rewrite, so this placement handles both paths.
        if opt.eliminateSafeBoundaryChecks:
            qcom_hexagon_backend.add_eliminate_safe_boundary_checks(pm)
        # Split inductor's single-sided masked tt.load/store into a per-program
        # scalar in-bounds scf.if (perfect-tile fast path + masked remainder).
        if opt.rewriteMaskedAccessToInboundsFastPath:
            qcom_hexagon_backend.add_rewrite_masked_access_to_inbounds_fast_path(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_combine(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.ttir.add_triton_licm(pm)
        passes.common.add_symbol_dce(pm)
        passes.ttir.add_loop_unroll(pm)
        passes.common.add_cse(pm)
        pm.run(mod, "make_ttir")
        check_tensor_numel(mod, opt)
        return mod

    # May need to add num_warps
    def add_stages(self, stages, options, language):
        stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
        stages["ttsharedir"] = lambda src, metadata: ttir_to_ttsharedir(src, options)
        if options.htp_kernel_gen:
            if options.target_artifact == "llir":
                stages["llir"] = lambda src, metadata: ttsharedir_to_llir(
                    src, options, metadata
                )
                # A dummy "o" stage is necessary because Triton requires a stage corresponding to the default binary extention (".o")
                # There is no hook we can use to change the binary extension after HexagonBackend is instantiated but before
                # self.binary_ext is used. We cannot create the .o and the .llir file in the same pipeline, as the
                # output of one stage must directly feed into the next stage (and foregoing the llir stage leaves us
                # without a direct way to return the llir). The only way around this hack is to use the output of the llir
                # stage as the input of the .o stage, which we explicitly work around to support the torch-mlir workflow.
                stages["o"] = lambda src, metadata: b"__DUMMY_OBJ_FILE_PLACEHOLDER__"
            elif options.target_artifact == "so":
                stages["o"] = lambda src, metadata: ttsharedir_to_obj(
                    src, options, metadata
                )
                stages["so"] = lambda src, metadata: obj_to_so(src, metadata)
            else:  # target_artifact == "o"
                stages["o"] = lambda src, metadata: ttsharedir_to_obj(
                    src, options, metadata
                )
        else:  # Default compilation pipeline
            stages["o"] = lambda src, metadata: ttsharedir_to_obj(
                src, options, metadata
            )

    # Skipping those methods below for now

    def add_meta_info(self, ir, cur_module, next_module, metadata, asm):
        metadata["name"] = "hexagon_backend_name"
        metadata["shared"] = "0"

    def get_stream(self):
        return ""

    def get_current_device(self):
        return ""

    def set_current_device(self, device):
        pass

    def get_kernel_bin(self):
        return "tthir"

    def get_version_key(self):
        if self.version_key is None:
            self.version_key = compute_core_version_key()  # type: ignore[name-defined]
        return self.version_key

    # Loading dialects for each layer seperately
    def load_dialects(self, context):
        return

    def get_codegen_implementation(self, options):
        # We don't have limitations for minimum dot size for our architecture, so we just
        # add a placeholder with the minimum size values.
        codegen_fns = {"min_dot_size": lambda lhsType, rhsType: (1, 1, 1)}
        return codegen_fns

    def pack_metadata(self, metadata):
        # The first six fields keep us consistent with other backends.
        return PackedMetadata(
            num_warps=metadata.num_warps,
            num_ctas=metadata.num_ctas,
            shared=metadata.shared,
            cluster_dim_x=metadata.cluster_dims[0],
            cluster_dim_y=metadata.cluster_dims[1],
            cluster_dim_z=metadata.cluster_dims[2],
            name=metadata.name,
            return_types=metadata.return_types,
            iterations=metadata.iterations,
            scratch=metadata.scratch,
            enableMultiThreading=metadata.enableMultiThreading,
            enableThreadedDispatch=metadata.enableThreadedDispatch,
            enableLWP=metadata.enableLWP,
            enableHMX=metadata.enableHMX,
            enableHexKL=metadata.enableHexKL,
            rhsMulticastMode=metadata.rhsMulticastMode,
            lhsMulticastMode=metadata.lhsMulticastMode,
            numMTiles=metadata.numMTiles,
            executionMode=metadata.executionMode,
            hexKLMode=metadata.hexKLMode,
            num_threads=metadata.num_threads,
            nspShardingSemantics=metadata.nspShardingSemantics,
            enableNSPSharding=metadata.enableNSPSharding,
            nspCores=metadata.nspCores,
            nspCount=metadata.nspCount,
            nspThreads=metadata.nspThreads,
            hmxVtcmBudgetBytes=metadata.hmxVtcmBudgetBytes,
            hmxN32GroupLimit=metadata.hmxN32GroupLimit,
            lwpRecordMode=getattr(metadata, "lwpRecordMode", "timestamps"),
        )

    def get_module_map(self) -> dict[str, ModuleType]:
        from triton.backends.qcom_hexagon_backend.hexagon_extern.hexagon import (
            libdevice,
        )

        return {"triton.language.extra.libdevice": libdevice}
