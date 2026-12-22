// Kernel: element-wise output[i] = dividend[i] / divisor[i].
//
// Divisors are loaded from a runtime tensor so their sign is unknown at
// compile time, forcing FastInversePass to use buildRuntimeSignTransfer:
//   result = num * bitcast_f32((bitcast_i32(rsqrt(q*q)) & 0x7fffffff)
//                              | (bitcast_i32(q) & 0x80000000))
//
// This test exercises the sign-transfer path with subnormal and tiny-normal
// dividends (biased_exp < 64) and both positive and negative divisors.
func.func @fast_inverse_subnormal_mlir(
    %arg0: memref<*xf32> {tt.divisibility = 16 : i32},
    %arg1: memref<*xf32> {tt.divisibility = 16 : i32},
    %arg2: memref<*xf32> {tt.divisibility = 16 : i32},
    %arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32) {
  %c0 = arith.constant 0 : index
  %dividend_buf = memref.reinterpret_cast %arg0 to offset: [%c0], sizes: [1024], strides: [1]
      : memref<*xf32> to memref<1024xf32, strided<[1], offset: ?>>
  %divisor_buf = memref.reinterpret_cast %arg1 to offset: [%c0], sizes: [1024], strides: [1]
      : memref<*xf32> to memref<1024xf32, strided<[1], offset: ?>>
  %out_buf = memref.reinterpret_cast %arg2 to offset: [%c0], sizes: [1024], strides: [1]
      : memref<*xf32> to memref<1024xf32, strided<[1], offset: ?>>
  %dividend_t = bufferization.to_tensor %dividend_buf restrict
      : memref<1024xf32, strided<[1], offset: ?>> to tensor<1024xf32>
  %divisor_t = bufferization.to_tensor %divisor_buf restrict
      : memref<1024xf32, strided<[1], offset: ?>> to tensor<1024xf32>
  %res = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>,
                       affine_map<(d0) -> (d0)>,
                       affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]
    } ins(%dividend_t, %divisor_t : tensor<1024xf32>, tensor<1024xf32>)
      outs(%dividend_t : tensor<1024xf32>) {
  ^bb0(%elem_dividend: f32, %elem_divisor: f32, %elem_out: f32):
    %r = arith.divf %elem_dividend, %elem_divisor : f32
    linalg.yield %r : f32
  } -> tensor<1024xf32>
  bufferization.materialize_in_destination %res in writable %out_buf
      : (tensor<1024xf32>, memref<1024xf32, strided<[1], offset: ?>>) -> ()
  return
}
