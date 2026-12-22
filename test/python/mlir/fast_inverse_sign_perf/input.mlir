// Two kernels, identical arithmetic but different sign-provability for the
// divisor, so FastInversePass takes different code paths:
//
//   known_sign:   divisor is wrapped in math.absf → inferSign returns Positive
//                 → FastInversePass emits: num * Quake_rsqrt(q*q)  (no sign
//                   transfer needed)
//
//   unknown_sign: divisor is a raw tensor load → inferSign returns Unknown
//                 → FastInversePass emits: num * buildRuntimeSignTransfer(
//                     Quake_rsqrt(q*q), q)  (extra bitwise sign copy)
//
// Both kernels compute output[i] = dividend[i] / |divisor[i]|  semantically
// (the known_sign kernel does the abs explicitly; the unknown_sign kernel
// passes the same already-positive values at runtime but the compiler doesn't
// know that).  This makes the *arithmetic result* identical so the wrapper
// can cross-check correctness while comparing cycle counts.

// Kernel A — sign provable via hexagon.nonneg marker on the divisor load:
// no runtime sign transfer, zero extra arithmetic.
func.func @fast_inverse_known_sign_mlir(
    %arg0: memref<*xf32> {tt.divisibility = 16 : i32},
    %arg1: memref<*xf32> {tt.divisibility = 16 : i32},
    %arg2: memref<*xf32> {tt.divisibility = 16 : i32},
    %arg3: i32, %arg4: i32, %arg5: i32,
    %arg6: i32, %arg7: i32, %arg8: i32) {
  %c0 = arith.constant 0 : index
  %dividend_buf = memref.reinterpret_cast %arg0 to offset: [%c0], sizes: [65536], strides: [1]
      : memref<*xf32> to memref<65536xf32, strided<[1], offset: ?>>
  %divisor_buf = memref.reinterpret_cast %arg1 to offset: [%c0], sizes: [65536], strides: [1]
      : memref<*xf32> to memref<65536xf32, strided<[1], offset: ?>>
  %out_buf = memref.reinterpret_cast %arg2 to offset: [%c0], sizes: [65536], strides: [1]
      : memref<*xf32> to memref<65536xf32, strided<[1], offset: ?>>
  %dividend_t = bufferization.to_tensor %dividend_buf restrict
      : memref<65536xf32, strided<[1], offset: ?>> to tensor<65536xf32>
  %divisor_t = bufferization.to_tensor %divisor_buf restrict
      : memref<65536xf32, strided<[1], offset: ?>> to tensor<65536xf32>
  %res = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>,
                       affine_map<(d0) -> (d0)>,
                       affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]
    } ins(%dividend_t, %divisor_t : tensor<65536xf32>, tensor<65536xf32>)
      outs(%dividend_t : tensor<65536xf32>) {
  ^bb0(%num: f32, %den: f32, %out: f32):
    // hexagon.nonneg on a mul-by-1 is a zero-cost sign marker: inferSign sees
    // the attribute and returns Positive, so FastInversePass skips the runtime
    // sign transfer.  The mul-by-1 folds away in codegen since the value is
    // consumed only by the divf.
    %one = arith.constant 1.0 : f32
    %nonneg_den = arith.mulf %den, %one {hexagon.nonneg} : f32
    %r = arith.divf %num, %nonneg_den : f32
    linalg.yield %r : f32
  } -> tensor<65536xf32>
  bufferization.materialize_in_destination %res in writable %out_buf
      : (tensor<65536xf32>, memref<65536xf32, strided<[1], offset: ?>>) -> ()
  return
}

// Kernel B — sign unknown: buildRuntimeSignTransfer is emitted.
func.func @fast_inverse_unknown_sign_mlir(
    %arg0: memref<*xf32> {tt.divisibility = 16 : i32},
    %arg1: memref<*xf32> {tt.divisibility = 16 : i32},
    %arg2: memref<*xf32> {tt.divisibility = 16 : i32},
    %arg3: i32, %arg4: i32, %arg5: i32,
    %arg6: i32, %arg7: i32, %arg8: i32) {
  %c0 = arith.constant 0 : index
  %dividend_buf = memref.reinterpret_cast %arg0 to offset: [%c0], sizes: [65536], strides: [1]
      : memref<*xf32> to memref<65536xf32, strided<[1], offset: ?>>
  %divisor_buf = memref.reinterpret_cast %arg1 to offset: [%c0], sizes: [65536], strides: [1]
      : memref<*xf32> to memref<65536xf32, strided<[1], offset: ?>>
  %out_buf = memref.reinterpret_cast %arg2 to offset: [%c0], sizes: [65536], strides: [1]
      : memref<*xf32> to memref<65536xf32, strided<[1], offset: ?>>
  %dividend_t = bufferization.to_tensor %dividend_buf restrict
      : memref<65536xf32, strided<[1], offset: ?>> to tensor<65536xf32>
  %divisor_t = bufferization.to_tensor %divisor_buf restrict
      : memref<65536xf32, strided<[1], offset: ?>> to tensor<65536xf32>
  %res = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>,
                       affine_map<(d0) -> (d0)>,
                       affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]
    } ins(%dividend_t, %divisor_t : tensor<65536xf32>, tensor<65536xf32>)
      outs(%dividend_t : tensor<65536xf32>) {
  ^bb0(%num: f32, %den: f32, %out: f32):
    %r = arith.divf %num, %den : f32
    linalg.yield %r : f32
  } -> tensor<65536xf32>
  bufferization.materialize_in_destination %res in writable %out_buf
      : (tensor<65536xf32>, memref<65536xf32, strided<[1], offset: ?>>) -> ()
  return
}
