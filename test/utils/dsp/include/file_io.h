// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.

#ifndef HEXAGON_TEST_FILE_IO_H
#define HEXAGON_TEST_FILE_IO_H

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <limits>
#include <unistd.h>

namespace dsp_io {

inline int fail(int error) {
  errno = error;
  return -1;
}

inline int close_file(int fd, int error) {
  int result = ::close(fd);

  // Preserve the first error. Do not retry close after EINTR.
  if (result < 0 && error == 0)
    error = errno;

  if (error != 0)
    return fail(error);

  return 0;
}

template <typename Buffer, typename Operation>
inline int transfer_bytes(Buffer *buffer, size_t bytes, size_t limit,
                          Operation operation) {
  // The caller supplies valid memory; operation performs one read or write.
  limit =
      std::min(limit, static_cast<size_t>(std::numeric_limits<ssize_t>::max()));
  size_t offset = 0;
  while (offset < bytes) {
    size_t request = std::min(bytes - offset, limit);
    ssize_t count = operation(buffer + offset, request);
    if (count < 0) {
      if (errno == EINTR)
        continue;
      return -1;
    }
    if (count == 0)
      return fail(EIO); // Expected bytes remain, but no progress.
    offset += static_cast<size_t>(count);
  }
  return 0;
}

inline int read_bytes(int fd, void *buffer, size_t bytes,
                      size_t chunk_limit = 64u << 20) {
  return transfer_bytes(
      static_cast<char *>(buffer), bytes, chunk_limit,
      [fd](char *data, size_t count) { return ::read(fd, data, count); });
}

inline int write_bytes(int fd, const void *buffer, size_t bytes) {
  return transfer_bytes(static_cast<const char *>(buffer), bytes, 4u << 20,
                        [fd](const char *data, size_t count) {
                          return ::write(fd, data, count);
                        });
}

inline int read_file_exact(const char *path, void *buffer, size_t bytes,
                           size_t chunk_limit = 64u << 20) {
  // Tensor and mapped-buffer callers supply a validated memory span.
  if (!chunk_limit)
    return fail(EINVAL);
  int fd;
  do {
    fd = ::open(path, O_RDONLY);
  } while (fd < 0 && errno == EINTR);
  if (fd < 0)
    return -1;
  int error = 0;
  if (read_bytes(fd, buffer, bytes, chunk_limit) != 0) {
    error = errno;
  } else {
    // Probe one byte for EOF, without scanning or counting trailing data.
    char trailing;
    ssize_t count;
    do {
      count = ::read(fd, &trailing, 1);
    } while (count < 0 && errno == EINTR);
    if (count < 0)
      error = errno;
    else if (count > 0)
      error = EFBIG;
  }
  return close_file(fd, error);
}

// The caller supplies validated memory and metadata, including legacy storage.
inline int write_tensor_file(const char *path, const void *data, size_t bytes,
                             int32_t dtype, int64_t rank,
                             const int64_t *sizes) {
  int fd;
  do {
    fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
  } while (fd < 0 && errno == EINTR);
  if (fd < 0)
    return -1;
  int error = 0;
  // Write fields in file-format order; stop at the first failed transfer.
  if (write_bytes(fd, &dtype, sizeof(dtype)) || // Data type: int32_t.
      write_bytes(fd, &rank, sizeof(rank)) ||   // Rank: int64_t.
      write_bytes(fd, sizes,
                  static_cast<size_t>(rank) * sizeof(int64_t)) || // Dimensions.
      write_bytes(fd, data, bytes)) // Raw tensor payload.
    error = errno;
  return close_file(fd, error);
}

} // namespace dsp_io

#endif
