// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause.
#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <initializer_list>
#include <limits>
#include <malloc.h>
#include <unistd.h>
static int failure, calls, error_code;
template <typename Op> static auto step(Op op) {
  if (++calls != failure)
    return op();
  errno = error_code;
  return static_cast<decltype(op())>(-1);
}
static int finish(int fd) {
  int result = close(fd);
  return step([=] { return result; });
}
// Intercept only this header's calls, not fixture setup or verification.
#define open(...) step([&] { return ::open(__VA_ARGS__); })
#define read(fd, data, count)                                                  \
  step([&] { return ::read(fd, data, (count) > 2 ? 2 : (count)); })
#define write(fd, data, count)                                                 \
  step([&] { return ::write(fd, data, (count) > 2 ? 2 : (count)); })
#define close finish
#include "file_io.h"
#undef open
#undef read
#undef write
#undef close
#include "tensor.h"
int main() {
  char input[] = "/tmp/dsp-in-XXXXXX", output[] = "/tmp/dsp-out-XXXXXX";
  int in = mkstemp(input), out = mkstemp(output);
  int32_t value = 42, actual = 0, words[4];
  assert(in >= 0 && out >= 0 && write(in, &value, 4) == 4);
  close(in);
  close(out);
  // Cover success and failures at open, first transfer, and close.
  for (bool writer : {false, true}) {
    int last = writer ? 10 : 5;
    for (int error : {EIO, EINTR})
      for (int point : {0, 1, 2, last}) {
        failure = point;
        calls = 0;
        error_code = error;
        int result = writer ? dsp_io::write_tensor_file(
                                  output, &value, sizeof(value), 6, 0, nullptr)
                            : dsp_io::read_file_exact(input, &actual, 4);
        bool success = !failure || (error == EINTR && failure != last);
        assert((result == 0) == success);
        if (success && !writer)
          assert(actual == value);
      }
  }
  failure = 0;
  assert(dsp_io::read_file_exact(input, &actual, 3) < 0 && errno == EFBIG);
  assert(dsp_io::read_file_exact(input, words, 8) < 0 && errno == EIO);
  out = open(output, O_RDONLY);
  assert(read(out, words, sizeof(words)) == sizeof(words));
  assert(words[0] == 6 && words[1] == 0 && words[2] == 0 && words[3] == 42);
  close(out);
  int32_t data[8] = {10, 11, 12, 13, 14, 15, 16, 17};
  // Tensor validates layout once; file helpers preserve its selected storage.
  int64_t strides[][2] = {{4, 1}, {1, 2}, {0, 1}, {3, 1}};
  size_t counts[] = {8, 6, 3, 6};
  for (int layout = 0; layout < 4; ++layout) {
    MemRefDescriptor<int32_t, 2> descriptor = {
        data, data, 0, {2, 3}, {strides[layout][0], strides[layout][1]}};
    Tensor<int32_t, 2> tensor(descriptor, MemType::HEAP, 128);
    assert(tensor.dump_to_file(output));
    int32_t stored[15];
    out = open(output, O_RDONLY);
    assert(read(out, stored, sizeof(stored)) ==
           static_cast<ssize_t>(28 + counts[layout] * 4));
    assert(!memcmp(stored + 7, data, counts[layout] * 4));
    close(out);
    // Inputs are raw storage bytes; dumps also contain a metadata header.
    out = open(output, O_WRONLY | O_TRUNC);
    size_t bytes = counts[layout] * sizeof(int32_t);
    assert(out >= 0 && write(out, data, bytes) == static_cast<ssize_t>(bytes));
    close(out);
    for (bool chunked : {false, true}) {
      int32_t loaded[9];
      std::fill_n(loaded, 9, -1);
      descriptor.allocated = descriptor.aligned = loaded;
      Tensor<int32_t, 2> restored(descriptor, MemType::HEAP, 128);
      assert(chunked ? restored.load_from_file_chunked(output)
                     : restored.load_from_file(output));
      assert(!memcmp(loaded, data, bytes));
      assert(std::all_of(loaded + counts[layout], loaded + 9,
                         [](int32_t word) { return word == -1; }));
    }
  }
  Tensor<int32_t, 0> scalar;
  assert(scalar.load_from_file(input) &&
         *scalar.toMemRefDesc()->aligned == value);
  MemRefDescriptor<int32_t, 2> descriptor = {
      nullptr, nullptr, 0, {0, 3}, {3, 1}};
  Tensor<int32_t, 2> empty(descriptor, MemType::HEAP, 128);
  assert(empty.dump_to_file(output));
  for (bool overflow : {false, true}) {
    descriptor = {data, data, 0, {2, 3}, {overflow ? INT64_MAX : -1, 1}};
    Tensor<int32_t, 2> invalid(descriptor, MemType::HEAP, 128);
    assert(!invalid.dump_to_file(output) &&
           errno == (overflow ? EOVERFLOW : EINVAL));
  }
  unlink(input);
  unlink(output);
}
