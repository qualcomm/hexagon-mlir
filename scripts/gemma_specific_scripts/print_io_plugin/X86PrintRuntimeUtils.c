//===- X86PrintRuntimeUtils.c - Runtime for PrintFuncIOPass ---------------===//
//
// Link this file into the final x86 executable produced by test_gemma_x86.py
// (or any binary that uses the --print-func-io mlir-opt pass plugin).
//
// Provides:
//   x86_print_func_banner(name_ptr:i64, is_entry:i32)
//   x86_print_memref_values_f32(ptr,rank,shape,strides,offset,n,name,idx)
//   x86_print_memref_values_i32(...)
//
// Arg-index encoding:
//   >= 0  => "argN"
//   <  0  => "ret(-idx-1)"  (i.e. -1 => ret0, -2 => ret1, …)
//
//===----------------------------------------------------------------------===//

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MIN(a, b) ((a) < (b) ? (a) : (b))

static void format_label(char *out, size_t sz, int64_t idx) {
  if (idx >= 0)
    snprintf(out, sz, "arg%" PRId64, idx);
  else
    snprintf(out, sz, "ret%" PRId64, -(idx + 1));
}

void x86_print_func_banner(int64_t name_ptr, int32_t is_entry) {
  const char *name = (const char *)(uintptr_t)name_ptr;
  if (is_entry)
    printf("[x86-io] >>>> @%s ENTRY\n", name);
  else
    printf("[x86-io] <<<< @%s EXIT\n", name);
  fflush(stdout);
}

static void print_header(int64_t name_ptr, int64_t arg_idx, void *ptr,
                         int64_t rank, int64_t *shape, int64_t *strides,
                         int64_t offset) {
  const char *name = (const char *)(uintptr_t)name_ptr;
  char label[32];
  format_label(label, sizeof(label), arg_idx);

  printf("[x86-io] @%s %s ptr=%p rank=%" PRId64 " offset=%" PRId64 "\n", name,
         label, ptr, rank, offset);

  if (shape && rank > 0) {
    printf("[x86-io] @%s %s shape=[", name, label);
    for (int64_t i = 0; i < rank; ++i) {
      if (i)
        printf(",");
      printf("%" PRId64, shape[i]);
    }
    printf("]\n");
  }

  if (strides && rank > 0) {
    printf("[x86-io] @%s %s strides=[", name, label);
    for (int64_t i = 0; i < rank; ++i) {
      if (i)
        printf(",");
      printf("%" PRId64, strides[i]);
    }
    printf("]\n");
  }
  fflush(stdout);
}

void x86_print_memref_values_f32(int64_t base_ptr, int64_t rank,
                                 int64_t shape_ptr, int64_t strides_ptr,
                                 int64_t offset, int64_t num_values,
                                 int64_t name_ptr, int64_t arg_index) {
  void *ptr = (void *)(uintptr_t)base_ptr;
  int64_t *shape = (int64_t *)(uintptr_t)shape_ptr;
  int64_t *strides = (int64_t *)(uintptr_t)strides_ptr;
  const char *name = (const char *)(uintptr_t)name_ptr;
  char label[32];
  format_label(label, sizeof(label), arg_index);

  print_header(name_ptr, arg_index, ptr, rank, shape, strides, offset);
  if (!ptr) {
    printf("[x86-io] @%s %s WARNING: null ptr\n", name, label);
    return;
  }

  int64_t total = 1;
  for (int64_t i = 0; i < rank; ++i)
    total *= shape[i];

  int64_t n = MIN(num_values, total);
  const float *data = (const float *)ptr;

  printf("[x86-io] @%s %s first %" PRId64 " (f32):", name, label, n);
  for (int64_t i = 0; i < n; ++i)
    printf(" %g", (double)data[offset + i]);
  printf("\n");

  if (n * 2 < total && total - n > n) {
    printf("[x86-io] @%s %s last %" PRId64 " (f32):", name, label, n);
    for (int64_t i = total - n; i < total; ++i)
      printf(" %g", (double)data[offset + i]);
    printf("\n");
  }
  fflush(stdout);
}

void x86_print_memref_values_i8(int64_t base_ptr, int64_t rank,
                                int64_t shape_ptr, int64_t strides_ptr,
                                int64_t offset, int64_t num_values,
                                int64_t name_ptr, int64_t arg_index) {
  void *ptr = (void *)(uintptr_t)base_ptr;
  int64_t *shape = (int64_t *)(uintptr_t)shape_ptr;
  int64_t *strides = (int64_t *)(uintptr_t)strides_ptr;
  const char *name = (const char *)(uintptr_t)name_ptr;
  char label[32];
  format_label(label, sizeof(label), arg_index);

  print_header(name_ptr, arg_index, ptr, rank, shape, strides, offset);
  if (!ptr) {
    printf("[x86-io] @%s %s WARNING: null ptr\n", name, label);
    return;
  }

  int64_t total = 1;
  for (int64_t i = 0; i < rank; ++i)
    total *= shape[i];

  int64_t n = MIN(num_values, total);
  const int8_t *data = (const int8_t *)ptr;

  printf("[x86-io] @%s %s first %" PRId64 " (i8):", name, label, n);
  for (int64_t i = 0; i < n; ++i)
    printf(" %" PRId8, data[offset + i]);
  printf("\n");

  if (n * 2 < total && total - n > n) {
    printf("[x86-io] @%s %s last %" PRId64 " (i8):", name, label, n);
    for (int64_t i = total - n; i < total; ++i)
      printf(" %" PRId8, data[offset + i]);
    printf("\n");
  }
  fflush(stdout);
}

void x86_print_memref_values_i32(int64_t base_ptr, int64_t rank,
                                 int64_t shape_ptr, int64_t strides_ptr,
                                 int64_t offset, int64_t num_values,
                                 int64_t name_ptr, int64_t arg_index) {
  void *ptr = (void *)(uintptr_t)base_ptr;
  int64_t *shape = (int64_t *)(uintptr_t)shape_ptr;
  int64_t *strides = (int64_t *)(uintptr_t)strides_ptr;
  const char *name = (const char *)(uintptr_t)name_ptr;
  char label[32];
  format_label(label, sizeof(label), arg_index);

  print_header(name_ptr, arg_index, ptr, rank, shape, strides, offset);
  if (!ptr) {
    printf("[x86-io] @%s %s WARNING: null ptr\n", name, label);
    return;
  }

  int64_t total = 1;
  for (int64_t i = 0; i < rank; ++i)
    total *= shape[i];

  int64_t n = MIN(num_values, total);
  const int32_t *data = (const int32_t *)ptr;

  printf("[x86-io] @%s %s first %" PRId64 " (i32):", name, label, n);
  for (int64_t i = 0; i < n; ++i)
    printf(" %" PRId32, data[offset + i]);
  printf("\n");

  if (n * 2 < total && total - n > n) {
    printf("[x86-io] @%s %s last %" PRId64 " (i32):", name, label, n);
    for (int64_t i = total - n; i < total; ++i)
      printf(" %" PRId32, data[offset + i]);
    printf("\n");
  }
  fflush(stdout);
}
