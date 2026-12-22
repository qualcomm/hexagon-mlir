//===- HexagonCAPI.h - hexagon alloc-free runtime calls -------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// / The source pointer is a pointer to the base of memref.
//
//===----------------------------------------------------------------------===//

#ifndef HEXAGON_BIN_RUNTIME_INCLUDE_HEXAGONCAPI_H_
#define HEXAGON_BIN_RUNTIME_INCLUDE_HEXAGONCAPI_H_

#include "HexagonAPI.h"
extern "C" {
void *hexagon_runtime_alloc_1d(size_t bytes, uint64_t alignment, bool isVtcm);
void hexagon_runtime_free_1d(void *ptr);
void *hexagon_runtime_alloc_2d(size_t numBlocks, size_t blockSize,
                               uint64_t alignment, bool isVtcm);
void hexagon_runtime_free_2d(void *ptr);
void hexagon_runtime_copy(void *dst, void *src, size_t nbytes, bool isDVtcm,
                          bool isSrcVtcm);

/// The source pointer is a pointer to the base of memref
void *hexagon_runtime_build_crouton(void *source, size_t nbytes);
/// The source pointer is a pointer to crouton table
void *hexagon_runtime_get_contiguous_memref(void *source);
/// Map tile fd into the operand slot's reserved VA window and return the VA.
/// Lowering target of hexagonmem.map_pa_to_va. See HexagonVAMap.cpp.
void *mapPAToVA_dsp(int32_t slotIndex, int32_t fd, int64_t nbytes);

/// Unmap the currently-mapped tile from each active slot window.
void unmapAllSlots_dsp();

/// Unmap and unreserve one operand slot, resetting it to UNINIT.
void releaseSlot_dsp(int32_t slotIndex);

/// Unmap and unreserve all active slot windows, resetting them to UNINIT.
void releaseAllSlots_dsp();
}
#endif // HEXAGON_BIN_RUNTIME_INCLUDE_HEXAGONCAPI_H_
