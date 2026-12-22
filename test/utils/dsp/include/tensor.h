//===- tensor.h ------------------------------------------------------===//
//
// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
// For more license information:
//   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
//
//===----------------------------------------------------------------------===//

#ifndef TENSOR_H
#define TENSOR_H

#include "common.h"
#include "file_io.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <string>
#include <type_traits>
#define FARF_ALWAYS 1
#include "HAP_compute_res.h"
#include "HAP_farf.h"

#define ENFORCE_SINGLE_PAGE_VTCM_ALLOC 0
#define HAP_REQUEST_TIMEOUT_US 100000

enum MemType { VTCM, HEAP };
enum DataType {
  Bool = 0,  // bool
  Half = 1,  // f16
  Float = 2, // f32
  Double = 3,
  Int8 = 4,
  Int16 = 5, // short
  Int32 = 6, // long
  Int64 = 7, // long long
  UInt8 = 8,
  UInt16 = 9,
  UInt32 = 10,
};

template <typename T> int32_t get_dtype() {
  if (std::is_same<T, bool>::value) {
    return DataType::Bool;
  } else if (std::is_same<T, _Float16>::value) {
    return DataType::Half;
  } else if (std::is_same<T, float>::value) {
    return DataType::Float;
  } else if (std::is_same<T, double>::value) {
    return DataType::Double;
  } else if (std::is_same<T, int8_t>::value) {
    return DataType::Int8;
  } else if (std::is_same<T, int16_t>::value) {
    return DataType::Int16;
  } else if (std::is_same<T, int32_t>::value) {
    return DataType::Int32;
  } else if (std::is_same<T, int64_t>::value) {
    return DataType::Int64;
  } else if (std::is_same<T, uint8_t>::value) {
    return DataType::UInt8;
  } else if (std::is_same<T, uint16_t>::value) {
    return DataType::UInt16;
  } else if (std::is_same<T, uint32_t>::value) {
    return DataType::UInt32;
  } else if (std::is_same<T, int>::value) {
    return DataType::Int32;
  } else {
    throw std::runtime_error("Unsupported tensor's data type");
  }
}

template <int N> struct TensorShape {
  int64_t sizes[N];
  int64_t strides[N];
  int64_t alignment;
};

template <typename T, int N> class Tensor {
  MemRefDescriptor<T, N> memRefDesc;
  MemType mem;
  bool needsAlloc;
  unsigned alignment;
  uint32_t contextID;

  int describeFileLayout(uint64_t &elements, bool &dense) {
    // Rank comes from N; validate dimensions and strides once.
    bool empty = false;
    if constexpr (N > 0)
      for (int dimension = 0; dimension < N; ++dimension) {
        if (memRefDesc.sizes[dimension] < 0 ||
            memRefDesc.strides[dimension] < 0)
          return dsp_io::fail(EINVAL);
        empty |= memRefDesc.sizes[dimension] == 0;
      }

    // The product of dimensions to the right is the expected dense stride.
    elements = empty ? 0 : 1;
    dense = true;
    if constexpr (N > 0)
      for (int dimension = N - 1; !empty && dimension >= 0; --dimension) {
        uint64_t extent = static_cast<uint64_t>(memRefDesc.sizes[dimension]);
        // A size-one dimension does not constrain its stride.
        if (extent > 1 &&
            static_cast<uint64_t>(memRefDesc.strides[dimension]) != elements) {
          dense = false;
          break;
        }
        if (extent > SIZE_MAX / elements)
          return dsp_io::fail(EOVERFLOW);
        elements *= extent;
      }

    if (!dense) {
      // Preserve selected legacy byte layouts; headers do not encode strides.
      elements = 1;
      if constexpr (N > 0)
        for (int dimension = 0; dimension < N; ++dimension) {
          uint64_t extent = static_cast<uint64_t>(memRefDesc.sizes[dimension]);
          uint64_t stride =
              static_cast<uint64_t>(memRefDesc.strides[dimension]);
          if (stride && extent > static_cast<uint64_t>(INT64_MAX) / stride)
            return dsp_io::fail(EOVERFLOW);
          elements = std::max(elements, extent * stride);
        }
    }
    return 0;
  }

  bool fileSpan(void **data, size_t *bytes) {
    auto fail_span = [](int error) {
      errno = error;
      return false;
    };
    if (memRefDesc.offset < 0)
      return fail_span(EINVAL);
    uint64_t elements;
    bool dense;
    if (describeFileLayout(elements, dense) != 0)
      return false;
    // Convert element counts/offsets to bytes, then check the address span.
    if (elements > SIZE_MAX / sizeof(T))
      return fail_span(EOVERFLOW);

    size_t displacement = 0;
    // Legacy backing-storage files begin at aligned, without the view offset.
    if (dense) {
      if (static_cast<uint64_t>(memRefDesc.offset) > SIZE_MAX / sizeof(T))
        return fail_span(EOVERFLOW);
      displacement = static_cast<size_t>(memRefDesc.offset) * sizeof(T);
    }
    *bytes = static_cast<size_t>(elements) * sizeof(T);
    *data = nullptr;
    if (!*bytes)
      return true;
    if (!memRefDesc.aligned)
      return fail_span(EINVAL);
    uintptr_t base = reinterpret_cast<uintptr_t>(memRefDesc.aligned);
    if (displacement > UINTPTR_MAX - base ||
        *bytes > UINTPTR_MAX - base - displacement)
      return fail_span(EOVERFLOW);
    *data = reinterpret_cast<void *>(base + displacement);
    return true;
  }

  bool loadFile(const std::string &path, size_t chunk_limit) {
    void *data;
    size_t bytes;
    return fileSpan(&data, &bytes) &&
           dsp_io::read_file_exact(path.c_str(), data, bytes, chunk_limit) == 0;
  }

  T *alignBuffer(T *buffer, size_t alignment) {
    uintptr_t ptr = (uintptr_t)buffer;
    uintptr_t aligned_ptr = (ptr + alignment - 1) & ~(alignment - 1);
    return (T *)aligned_ptr;
  }

  std::pair<T *, T *> allocateBuffer(int64_t size, MemType memType,
                                     size_t alignment) {
    T *buf = nullptr;
    T *alignedBuf = nullptr;
    switch (memType) {
    case MemType::HEAP:
      buf = (T *)memalign(alignment, size * sizeof(T));
      if (!buf) {
        FARF(ALWAYS,
             "[alloc-check] FATAL: memalign(%zu, %llu bytes) returned NULL",
             alignment, (unsigned long long)(size * sizeof(T)));
        throw std::runtime_error("Failed to allocate memory.");
      }
      alignedBuf = buf;
      break;
    case MemType::VTCM:
      compute_res_attr_t compute_res;
      HAP_compute_res_attr_init(&compute_res);

      // Request VTCM
      unsigned int n_bytes = size * sizeof(T);
      HAP_compute_res_attr_set_vtcm_param(&compute_res, n_bytes,
                                          ENFORCE_SINGLE_PAGE_VTCM_ALLOC);
      contextID = 0;
      contextID = HAP_compute_res_acquire(&compute_res, HAP_REQUEST_TIMEOUT_US);
      if (contextID == 0)
        throw std::runtime_error("Failed to acquire VTCM for tensor.");

      buf = (T *)HAP_compute_res_attr_get_vtcm_ptr(&compute_res);
      alignedBuf = alignBuffer(buf, alignment);
      break;
    }
    if (!buf || !alignedBuf)
      throw std::runtime_error("Failed to allocate memory for tensor.");
    return {buf, alignedBuf};
  }

  // Setup descriptor for N > 0
  template <int M = N, std::enable_if_t<M != 0, int> = 0>
  void setupDesc(T *buf, T *alignedBuf, int64_t offset, const int64_t *sizes,
                 const int64_t *strides) {
    memRefDesc.allocated = buf;
    memRefDesc.aligned = alignedBuf;
    memRefDesc.offset = offset;
    memcpy(memRefDesc.sizes, sizes, sizeof(int64_t) * N);
    memcpy(memRefDesc.strides, strides, sizeof(int64_t) * N);
  }

  // Setup descriptor for N == 0
  template <int M = N, std::enable_if_t<M == 0, int> = 0>
  void setupDesc(T *buf, T *alignedBuf, int64_t offset) {
    memRefDesc.allocated = buf;
    memRefDesc.aligned = alignedBuf;
    memRefDesc.offset = offset;
  }

  // This is required for the simulator because of a strange interaction
  // where calling free() in the class destructor requires unnecessary
  // pthread symbols we cannot resolve in the simulator
  void freeBuf() {
    if (!needsAlloc)
      throw std::runtime_error("Cannot free memory which tensor object "
                               "does not own");
    switch (mem) {
    case MemType::HEAP:
      free(memRefDesc.allocated);
      break;
    case MemType::VTCM:
      HAP_compute_res_release(contextID);
      break;
    }
    memRefDesc.allocated = nullptr;
    memRefDesc.aligned = nullptr;
  }

public:
  Tensor(const Tensor &) = delete;

  // Constructor for N > 0
  template <int M = N, std::enable_if_t<M != 0, int> = 0>
  Tensor(const TensorShape<N> &shape, const T *prealloc_buf, MemType mem)
      : mem(mem), needsAlloc(false), alignment(shape.alignment) {
    setupDesc(prealloc_buf, prealloc_buf, 0, shape.sizes, shape.strides);
  }

  // Constructor for N > 0
  template <int M = N, std::enable_if_t<M != 0, int> = 0>
  Tensor(const TensorShape<N> &shape, MemType mem)
      : mem(mem), needsAlloc(true), alignment(shape.alignment) {
    setupDesc(nullptr, nullptr, 0, shape.sizes, shape.strides);
    int64_t size = getElementsCount();
    std::pair<T *, T *> buf_pair = allocateBuffer(size, mem, alignment);
    memRefDesc.allocated = buf_pair.first;
    memRefDesc.aligned = buf_pair.second;
  }

  // Constructor for N > 0
  template <int M = N, std::enable_if_t<M != 0, int> = 0>
  Tensor(MemRefDescriptor<T, N> &desc, MemType mem, int alignment)
      : mem(mem), needsAlloc(false), alignment(alignment) {
    setupDesc(desc.allocated, desc.aligned, desc.offset, desc.sizes,
              desc.strides);
  }

  // Constructor for N == 0
  template <int M = N, std::enable_if_t<M == 0, int> = 0>
  Tensor() : mem(MemType::HEAP), needsAlloc(true), alignment(sizeof(T)) {
    std::pair<T *, T *> buf_pair = allocateBuffer(1, mem, alignment);
    setupDesc(buf_pair.first, buf_pair.second, 0);
  }

  MemRefDescriptor<T, N> *toMemRefDesc() { return &memRefDesc; }

  // Legacy backing-storage extent, not the logical element count.
  int64_t getElementsCount() {
    int64_t size = 1;
    if constexpr (N > 0)
      for (int i = 0; i < N; i++) {
        if (memRefDesc.sizes[i] < 0 || memRefDesc.strides[i] < 0 ||
            (memRefDesc.strides[i] &&
             memRefDesc.sizes[i] > INT64_MAX / memRefDesc.strides[i]))
          throw std::runtime_error("Invalid or overflowing tensor extent.");
        size = std::max(size, memRefDesc.sizes[i] * memRefDesc.strides[i]);
      }
    if (static_cast<uint64_t>(size) > SIZE_MAX / sizeof(T))
      throw std::runtime_error("Tensor byte count overflows.");
    return size;
  }

  int64_t *get_shape() {
    if constexpr (N > 0)
      return memRefDesc.sizes;
    else
      return nullptr;
  }

  int64_t get_rank() { return N; }

  ~Tensor() {
    if (needsAlloc && memRefDesc.allocated)
      freeBuf();
  }

  // Load tensor from file
  bool load_from_file(std::string path) { return loadFile(path, 64u << 20); }

  // Read in bounded chunks to avoid oversized FastRPC transfers.
  bool load_from_file_chunked(std::string path) {
    return loadFile(path, 16u << 20);
  }

  // Dump tensor to a file
  // Output file format:
  //   4 byte for tensor datatype +
  //   8 bytes for tensor rank +
  //   if (N > 0) 8 * tensor_rank bytes for tensor shape +
  //   tensor_size * size(tensor_data_type) bytes for tensor data
  bool dump_to_file(std::string path) {
    void *data;
    size_t bytes;
    return fileSpan(&data, &bytes) &&
           dsp_io::write_tensor_file(path.c_str(), data, bytes, get_dtype<T>(),
                                     N, get_shape()) == 0;
  }
};

#endif // TENSOR_H
