# ===- simple_fd_wrapper_generator.py ---------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===
"""Wrapper generator for the ``simpleExtendVA`` compiler option.

``HexagonSimpleExtendVAPass`` rewrites every entry-function memref argument of
at least ``vaChunkBytes`` into a bare ``i32`` file descriptor at the same
argument position. The kernel maps the fd on demand with
``hexagonmem.map_pa_to_va`` (see ``HexagonVAMap.cpp``), so the host wrapper
must hand it an fd instead of a ``MemRefDescriptor``.
"""

import math
import re
from typing import Optional

from triton.backends.qcom_hexagon_backend.hexagon_launcher_base import (
    MLIRHexagonWrapperGenerator,
)

# HAP_apps_mem_request takes its size as a uint32_t.
_HAP_MEM_REQUEST_MAX_BYTES = 0xFFFFFFFF

_ELEMENT_BYTES = {
    "int8_t": 1,
    "uint8_t": 1,
    "int16_t": 2,
    "uint16_t": 2,
    "__fp16": 2,
    "float16_t": 2,
    "_Float16": 2,
    "float": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "double": 8,
    "int64_t": 8,
    "uint64_t": 8,
}

# Cycled through by input index when synthetic inputs are requested.
_SYNTHETIC_FLOAT_VALUES = [-1.0, -0.5, 0.0, 0.5, 1.0]
_FLOAT_CTYPES = ("float", "float16_t", "__fp16", "_Float16", "double")


class SimpleFdWrapperGenerator(MLIRHexagonWrapperGenerator):
    """Wrapper generator for modules compiled with ``simpleExtendVA``.

    - Large tensors (>= ``vaChunkBytes``) are allocated in physical memory with
      ``HAP_apps_mem_request(..., HAP_MEM_FLAGS_SKIP_DSP_MAP, ...)``, which
      consumes no DSP VA at allocation time. Their fd is passed to the kernel.
    - To fill a large tensor the wrapper maps it through
      ``HAP_RESERVE_VA`` + ``HAP_MEM_MAP``, writes the data (synthetic pattern
      or ``fread`` from the ``.raw`` file) and unmaps it again, so at most one
      tensor holds DSP VA during setup.
    - Smaller tensors and scalars use the regular heap-backed path.
    - The model is run exactly once: the kernel keeps its operand VA windows
      mapped until it returns, so a second (warm-up) run would re-map the same
      fds while the first run's windows are still held.
    """

    def __init__(
        self,
        input_profs,
        iterations,
        func_name,
        output_profs,
        options: dict,
        host_dir: Optional[str] = None,
    ):
        super().__init__(input_profs, iterations, func_name, output_profs, options)
        self._chunk_bytes = int(options["vaChunkBytes"])
        self._synthetic = options.get("syntheticInputs") in (True, "True")
        self._host_dir = host_dir

    # -- helpers ---------------------------------------------------------------

    @staticmethod
    def _element_bytes(ctype: str) -> int:
        return _ELEMENT_BYTES.get(ctype, 4)

    def _num_elements(self, inp) -> int:
        if inp.shape is None:
            return 0
        dims = [int(x) for x in re.findall(r"\d+", inp.shape[0])]
        return math.prod(dims) if dims else 0

    def _nbytes(self, inp) -> int:
        return self._num_elements(inp) * self._element_bytes(inp.dtype)

    def _is_large(self, inp) -> bool:
        return (
            inp.input_type == "tensor"
            and bool(inp.rank)
            and self._nbytes(inp) >= self._chunk_bytes
        )

    def _has_large_inputs(self) -> bool:
        return any(self._is_large(inp) for inp in self.input_profs)

    def _synthetic_value(self, inp) -> str:
        if inp.dtype in _FLOAT_CTYPES:
            value = _SYNTHETIC_FLOAT_VALUES[inp.idx % len(_SYNTHETIC_FLOAT_VALUES)]
            return f"({inp.dtype}){value}f"
        return f"({inp.dtype})0"

    @staticmethod
    def _raw_path(inp, file_name, exec_dir) -> Optional[str]:
        if exec_dir and file_name:
            return f"{exec_dir}/{file_name}_t{inp.idx}.raw"
        return None

    # -- kernel ABI: large tensor argument -> int32_t fd -----------------------

    def _base_for(self, inp, method, *args):
        """Call the base-class `method` restricted to the single input `inp`."""
        original = self.input_profs
        self.input_profs = [inp]
        try:
            return getattr(super(), method)(*args)
        finally:
            self.input_profs = original

    def generate_llvm_function_signature_arg_string(self):
        return ", ".join(
            (
                "int32_t"
                if self._is_large(inp)
                else self._base_for(inp, "generate_llvm_function_signature_arg_string")
            )
            for inp in self.input_profs
        )

    def generate_llvm_function_call_arg_string(self):
        return ", ".join(
            (
                f"__fd{inp.idx}"
                if self._is_large(inp)
                else self._base_for(inp, "generate_llvm_function_call_arg_string")
            )
            for inp in self.input_profs
        )

    # -- allocation ------------------------------------------------------------

    def _fd_declaration(self, inp) -> str:
        i = inp.idx
        nbytes = self._nbytes(inp)
        if nbytes > _HAP_MEM_REQUEST_MAX_BYTES:
            # HAP_apps_mem_request takes a uint32_t size; casting a larger size
            # would silently allocate only the low 32 bits while the later
            # RESERVE_VA/MEM_MAP/fread steps use the full size.
            raise ValueError(
                f"Tensor {i} is {nbytes} bytes, which exceeds the 4 GiB limit "
                "of HAP_apps_mem_request"
            )
        return (
            f"// Large tensor {i}: allocate physical memory, pass its fd to the kernel.\n"
            f"int32_t __fd{i} = -1;\n"
            f"{{\n"
            f"    uint64_t __init_va = 0;\n"
            f"    int __fdt = -1;\n"
            f"    int __ar = HAP_apps_mem_request((uint32_t){nbytes}ULL,\n"
            f"                                    HAP_MEM_FLAGS_SKIP_DSP_MAP,\n"
            f"                                    &__fdt, &__init_va);\n"
            f"    if (__ar || __fdt < 0) {{\n"
            f'        FARF(ALWAYS, "[simpleExtendVA] FATAL: alloc failed for t{i} rc=%d", __ar);\n'
            f"        return -1;\n"
            f"    }}\n"
            f"    __fd{i} = (int32_t)__fdt;\n"
            f"}}\n"
        )

    def generate_input_declarations(self):
        # Large tensors get an fd; everything else keeps the base declaration.
        out = ""
        for inp in self.input_profs:
            if self._is_large(inp):
                out += self._fd_declaration(inp)
            else:
                out += self._base_for(inp, "generate_input_declarations")
        return out

    # -- data loading ----------------------------------------------------------

    def _fill_large_tensor(self, inp, file_name, exec_dir) -> str:
        i = inp.idx
        nb = self._nbytes(inp)
        if self._synthetic:
            data = (
                f"    for (size_t __e = 0; __e < {self._num_elements(inp)}ULL; ++__e)\n"
                f"        __p[__e] = {self._synthetic_value(inp)};\n"
            )
        else:
            raw_path = self._raw_path(inp, file_name, exec_dir)
            if not raw_path:
                return ""
            data = (
                f'    FILE *__f = fopen("{raw_path}", "rb");\n'
                f"    if (!__f) {{\n"
                f'        FARF(ALWAYS, "[simpleExtendVA] FATAL: cannot open {raw_path}");\n'
                f"        return -1;\n"
                f"    }}\n"
                f"    size_t __n = fread(__p, 1, {nb}ULL, __f);\n"
                f"    fclose(__f);\n"
                f"    if (__n != {nb}ULL) {{\n"
                f'        FARF(ALWAYS, "[simpleExtendVA] FATAL: short read for t{i}");\n'
                f"        return -1;\n"
                f"    }}\n"
            )
        return (
            f"// {'Synthetic fill' if self._synthetic else 'File load'} of large tensor {i}.\n"
            f"{{\n"
            f"    HAP_mem_req_payload_t __r; memset(&__r, 0, sizeof(__r));\n"
            f"    __r.request_id = HAP_RESERVE_VA;\n"
            f"    __r.reserve.len = (size_t){nb}ULL;\n"
            f"    __r.reserve.prot = HAP_PROT_READ | HAP_PROT_WRITE | HAP_MEM_CACHE_WRITEBACK;\n"
            f"    if (HAP_mem_request(&__r) != 0 || !__r.reserve.dsp_va) {{\n"
            f'        FARF(ALWAYS, "[simpleExtendVA] FATAL: RESERVE_VA failed for t{i}");\n'
            f"        return -1;\n"
            f"    }}\n"
            f"    uint64_t __va = __r.reserve.dsp_va;\n"
            f"    HAP_mem_req_payload_t __m; memset(&__m, 0, sizeof(__m));\n"
            f"    __m.request_id = HAP_MEM_MAP;\n"
            f"    __m.mmap.fd = __fd{i};\n"
            f"    __m.mmap.addr = __va;\n"
            f"    __m.mmap.len = {nb}ULL;\n"
            f"    __m.mmap.prot = HAP_PROT_READ | HAP_PROT_WRITE | HAP_MEM_CACHE_WRITEBACK;\n"
            f"    if (HAP_mem_request(&__m) != 0) {{\n"
            f'        FARF(ALWAYS, "[simpleExtendVA] FATAL: MEM_MAP failed for t{i}");\n'
            f"        return -1;\n"
            f"    }}\n"
            f"    {inp.dtype} *__p = ({inp.dtype} *)(uintptr_t)__va;\n"
            f"{data}"
            f"    HAP_mem_req_payload_t __u; memset(&__u, 0, sizeof(__u));\n"
            f"    __u.request_id = HAP_MEM_UNMAP;\n"
            f"    __u.munmap.dsp_va = __va;\n"
            f"    __u.munmap.len = {nb}ULL;\n"
            f"    HAP_mem_request(&__u);\n"
            f"    HAP_mem_req_payload_t __v; memset(&__v, 0, sizeof(__v));\n"
            f"    __v.request_id = HAP_UNRESERVE_VA;\n"
            f"    __v.unreserve.dsp_va = __va;\n"
            f"    __v.unreserve.len = {nb}ULL;\n"
            f"    HAP_mem_request(&__v);\n"
            f"}}\n"
        )

    def _fill_small_tensor_synthetic(self, inp) -> str:
        name = f"{self.common_strings.memrefdesc_name}{inp.idx}"
        count = " * ".join(f"{name}->sizes[{k}]" for k in range(inp.rank))
        return (
            f"{{\n"
            # Fill the same span the kernel reads and Tensor::load_from_file
            # writes: `aligned` (plus `offset`), not the unaligned `allocated`.
            f"    {inp.dtype} *__p = ({inp.dtype} *){name}->aligned;\n"
            f"    if (__p) __p += {name}->offset;\n"
            f"    if (!__p) return -1;\n"
            f"    for (size_t __e = 0; __e < (size_t)({count}); ++__e)\n"
            f"        __p[__e] = {self._synthetic_value(inp)};\n"
            f"}}\n"
        )

    def generate_tensor_read_from_file_calls(self, file_name, exec_dir):
        out = ""
        for inp in self.input_profs:
            if inp.input_type != "tensor":
                continue
            if self._is_large(inp):
                out += self._fill_large_tensor(inp, file_name, exec_dir)
            elif self._synthetic and inp.rank:
                out += self._fill_small_tensor_synthetic(inp)
            else:
                out += self._base_for(
                    inp, "generate_tensor_read_from_file_calls", file_name, exec_dir
                )
        return out

    # -- benchmarking: run the model exactly once ------------------------------

    def generate_benchmarking_and_reporting(self, function_call, exec_dir):
        # benchmark_time_us() always runs a warm-up iteration first, which would
        # re-map the same fds while the first run's VA windows are still held.
        return (
            "uint64_t __t0 = HAP_perf_get_time_us();\n"
            f"{function_call}\n"
            "uint64_t avg_time_us = HAP_perf_get_time_us() - __t0;\n"
            f'TestReport tr("{self.func_name}", avg_time_us, "us", Result::Pass, '
            f'"{exec_dir}/perf.txt");\n'
            "tr.save();\n"
        )

    # -- teardown --------------------------------------------------------------

    def generate_fd_release_calls(self) -> str:
        return "".join(
            f"if (__fd{inp.idx} >= 0) HAP_apps_mem_release(__fd{inp.idx});\n"
            for inp in self.input_profs
            if self._is_large(inp)
        )

    def get_file_output_profiles(self):
        profs = super().get_file_output_profiles()
        if self.output_profs:
            return profs
        # No return values: the base class dumps the (in-place updated) inputs
        # through their Tensor objects. Large inputs have no Tensor, only an
        # fd, so they cannot be dumped that way and are skipped here. Overriding
        # this (rather than filtering input_profs) keeps the output-file list the
        # launcher expects consistent with the files the wrapper writes.
        return [p for p in profs if not self._is_large(p)]

    def generate_tensor_write_to_file_calls(self, fname, exec_dir):
        calls = super().generate_tensor_write_to_file_calls(fname, exec_dir)
        # The kernel releases its own VA windows; free the physical buffers once
        # the outputs have been written.
        return calls + self.generate_fd_release_calls()

    def generate_cpp_wrapper(self, file_name, exec_dir):
        wrapper = super().generate_cpp_wrapper(file_name, exec_dir)
        if self._has_large_inputs():
            wrapper = '#include "HAP_mem.h"\n#include "HAP_perf.h"\n' + wrapper
        return wrapper
