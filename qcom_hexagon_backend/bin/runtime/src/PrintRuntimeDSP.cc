//===- PrintRuntimeDSP.cc - tt.print runtime shims (DSP / FARF) -----------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//
//
// DSP-path implementation of the tt.print (tl.device_print) runtime shims.
// Emits via FARF.
//
//===----------------------------------------------------------------------===//

#include "PrintRuntimeCommon.h"

#if defined(__hexagon__)
#ifndef FARF_ALWAYS
#define FARF_ALWAYS 1
#endif
#include <HAP_farf.h>
#endif

static void hexagon_print_emit_dsp(const char *line) {
#if defined(__hexagon__)
  FARF(ALWAYS, "%s", line);
#else
  printf("%s\n", line);
#endif
}

extern "C" {

void hexagon_print_scalar_f32_dsp(const char *prefix, int hex, float v) {
  hexagon_print_scalar_f32_impl(prefix, hex, v, hexagon_print_emit_dsp);
}

void hexagon_print_scalar_i32_dsp(const char *prefix, int hex, int32_t v,
                                  int isSigned) {
  hexagon_print_scalar_i32_impl(prefix, hex, v, isSigned,
                                hexagon_print_emit_dsp);
}

void hexagon_print_tensor_f32_dsp(const char *prefix, int hex,
                                  const float *data, int64_t n) {
  hexagon_print_tensor_f32_impl(prefix, hex, data, n, hexagon_print_emit_dsp);
}

void hexagon_print_tensor_i32_dsp(const char *prefix, int hex,
                                  const int32_t *data, int64_t n,
                                  int isSigned) {
  hexagon_print_tensor_i32_impl(prefix, hex, data, n, isSigned,
                                hexagon_print_emit_dsp);
}

#define MIN(x, y) (((x) < (y)) ? (x) : (y))

// Format arg_index into a label: "arg<N>" for >= 0, "ret<N>" for < 0
// (ret index i is encoded as -(i+1), so -1 -> ret0, -2 -> ret1, etc.)
static void format_memref_label(char *out, size_t out_size, int64_t arg_index) {
  if (arg_index >= 0)
    snprintf(out, out_size, "arg%lld", (long long)arg_index);
  else
    snprintf(out, out_size, "ret%lld", (long long)(-(arg_index + 1)));
}

static void hexagon_print_memref_values_common(
    void *base_ptr, int64_t rank, int64_t *shape, int64_t *strides,
    int64_t offset, int64_t num_values, const char *func_name,
    int64_t arg_index,
    void (*print_fn)(char *, size_t, int64_t, void *, int64_t)) {
  char buf[4096];
  char label[32];
  int w;

  format_memref_label(label, sizeof(label), arg_index);

  // Warn about rank 0
  if (rank == 0) {
    w = snprintf(buf, sizeof(buf),
                 "[memref-print] @%s %s WARNING: rank is 0, skipping",
                 func_name, label);
    hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
    return;
  }

  // Warn about null shape
  if (shape == NULL) {
    w = snprintf(buf, sizeof(buf),
                 "[memref-print] @%s %s WARNING: shape is NULL", func_name,
                 label);
    hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
  }

  // Warn about null strides
  if (strides == NULL) {
    w = snprintf(buf, sizeof(buf),
                 "[memref-print] @%s %s WARNING: strides is NULL", func_name,
                 label);
    hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
  }

  // Print header with memref info
  w = snprintf(buf, sizeof(buf),
               "[memref-print] @%s %s ptr=0x%lx rank=%lld offset=%lld",
               func_name, label, (unsigned long)base_ptr, (long long)rank,
               (long long)offset);
  hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);

  // Print shape
  if (shape && rank > 0) {
    w = snprintf(buf, sizeof(buf), "[memref-print] @%s %s shape=[", func_name,
                 label);
    for (int64_t i = 0; i < rank; ++i) {
      long long shape_this_dim = (long long)shape[i];
      int w2 = snprintf(buf + w, sizeof(buf) - w, "%s%lld", i > 0 ? "," : "",
                        shape_this_dim);
      if (w2 > 0)
        w += w2;
    }
    snprintf(buf + w, sizeof(buf) - w, "]");
    hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
  }

  // Print strides
  if (strides && rank > 0) {
    w = snprintf(buf, sizeof(buf), "[memref-print] @%s %s strides=[", func_name,
                 label);
    for (int64_t i = 0; i < rank; ++i) {
      int w2 = snprintf(buf + w, sizeof(buf) - w, "%s%lld", i > 0 ? "," : "",
                        (long long)strides[i]);
      if (w2 > 0)
        w += w2;
    }
    snprintf(buf + w, sizeof(buf) - w, "]");
    hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
  }

  // Calculate total number of elements
  int64_t total_elements = 1;
  if (shape && rank > 0) {
    for (int64_t i = 0; i < rank; ++i) {
      total_elements *= shape[i];
    }
  }

  num_values = MIN(num_values, total_elements);
  // Determine how many values to print
  int64_t print_count = num_values;
  int64_t print_last_start = total_elements - num_values;
  int print_all = (num_values * 2 >= total_elements);

  if (print_all) {
    print_count = total_elements;
    print_last_start = total_elements;
  }

  // Print first N values
  w = snprintf(buf, sizeof(buf),
               "[memref-print] @%s %s first %lld values:", func_name, label,
               (long long)print_count);
  hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);

  for (int64_t i = 0; i < print_count; ++i) {
    int64_t linear_idx = offset + i;
    print_fn(buf, sizeof(buf), i, base_ptr, linear_idx);
    hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
  }

  // Print last N values if not printing all
  if (!print_all && print_last_start > print_count) {
    w = snprintf(buf, sizeof(buf),
                 "[memref-print] @%s %s last %lld values:", func_name, label,
                 (long long)num_values);
    hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);

    for (int64_t i = print_last_start; i < total_elements; ++i) {
      int64_t linear_idx = offset + i;
      print_fn(buf, sizeof(buf), i, base_ptr, linear_idx);
      hexagon_print_emit_checked(buf, sizeof(buf), w, hexagon_print_emit_dsp);
    }
  }
}

static void print_f32_value(char *buf, size_t buf_size, int64_t idx,
                            void *base_ptr, int64_t linear_idx) {
  float *data = (float *)base_ptr + linear_idx;
  uint32_t bits;
  memcpy(&bits, data, sizeof(bits));
  snprintf(buf, buf_size, "[memref-print]    [%lld] %f (0x%08x)",
           (long long)idx, (double)*data, (unsigned int)bits);
}

static void print_i32_value(char *buf, size_t buf_size, int64_t idx,
                            void *base_ptr, int64_t linear_idx) {
  int32_t *data = (int32_t *)base_ptr + linear_idx;
  snprintf(buf, buf_size, "[memref-print]    [%lld] %d", (long long)idx,
           (int)*data);
}

static void print_i1_value(char *buf, size_t buf_size, int64_t idx,
                           void *base_ptr, int64_t linear_idx) {
  uint32_t *data = (uint32_t *)base_ptr + linear_idx;
  snprintf(buf, buf_size, "[memref-print]    [%lld] 0x%08x", (long long)idx,
           (unsigned int)*data);
}

void hexagon_print_memref_values_f32(void *base_ptr, int64_t rank,
                                     int64_t *shape, int64_t *strides,
                                     int64_t offset, int64_t num_values,
                                     const char *func_name, int64_t arg_index) {
  hexagon_print_memref_values_common(base_ptr, rank, shape, strides, offset,
                                     num_values, func_name, arg_index,
                                     print_f32_value);
}

void hexagon_print_memref_values_i32(void *base_ptr, int64_t rank,
                                     int64_t *shape, int64_t *strides,
                                     int64_t offset, int64_t num_values,
                                     const char *func_name, int64_t arg_index) {
  hexagon_print_memref_values_common(base_ptr, rank, shape, strides, offset,
                                     num_values, func_name, arg_index,
                                     print_i32_value);
}

void hexagon_print_memref_values_i1(void *base_ptr, int64_t rank,
                                    int64_t *shape, int64_t *strides,
                                    int64_t offset, int64_t num_values,
                                    const char *func_name, int64_t arg_index) {
  char buf[512];
  char label[32];
  int w;

  format_memref_label(label, sizeof(label), arg_index);

  bool first_non_unnary_found = false;
  // For i1 (boolean), we need to adjust the innermost non-unary dimension
  // by dividing it by 32 (since 32 booleans are packed into one i32)
  if (rank > 0 && shape != NULL) {
    // Find the innermost non-unary dimension and check if divisible by 32
    for (int64_t i = rank - 1; i >= 0; --i) {
      if (shape[i] > 1) {
        if (shape[i] % 32 != 0 and not first_non_unnary_found) {
          w = snprintf(buf, sizeof(buf),
                       "[memref-print] @%s %s WARNING: i1 memref dimension "
                       "[%lld] has size %lld which is not a multiple of 32, "
                       "skipping",
                       func_name, label, (long long)i, (long long)shape[i]);
          hexagon_print_emit_checked(buf, sizeof(buf), w,
                                     hexagon_print_emit_dsp);
          return;
        }
        first_non_unnary_found = true;
        shape[i] = shape[i] / 32;
        break;
      }
    }
  }

  hexagon_print_memref_values_common(base_ptr, rank, shape, strides, offset,
                                     num_values, func_name, arg_index,
                                     print_i1_value);
}
}
