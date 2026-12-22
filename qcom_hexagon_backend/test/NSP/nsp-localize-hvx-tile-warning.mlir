// RUN: linalg-hexagon-opt %s -split-input-file -nsp-shard-planner -nsp-localize -verify-diagnostics

// Tests that NSPLocalizePass warns about NSP tiles narrower than one HVX128
// register only when the localized generic contains a transcendental op.
// Both cases use a 16x4 NSP grid (64 shards), so each shard gets
// 256 / 64 = 4 x f32 = 16 bytes < 128 bytes.

func.func @cos_small_tile(%src: tensor<256xf32>, %dest: memref<256xf32>) {
  %init = tensor.empty() : tensor<256xf32>
  // expected-warning @+1 {{NSPLocalize: NSP tile along axis 0 is 4 x f32 = 16 bytes, smaller than one HVX128 register}}
  %result = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } ins(%src : tensor<256xf32>) outs(%init : tensor<256xf32>) {
  ^bb0(%in: f32, %out: f32):
    %val = math.cos %in : f32
    linalg.yield %val : f32
  } -> tensor<256xf32>
  bufferization.materialize_in_destination %result in writable %dest
      : (tensor<256xf32>, memref<256xf32>) -> ()
  return
}

// -----

// No transcendental op: no warning expected.
func.func @addf_small_tile(%a: tensor<256xf32>, %b: tensor<256xf32>,
                           %dest: memref<256xf32>) {
  %init = tensor.empty() : tensor<256xf32>
  %result = linalg.generic {
    indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>,
                     affine_map<(d0) -> (d0)>],
    iterator_types = ["parallel"]
  } ins(%a, %b : tensor<256xf32>, tensor<256xf32>)
    outs(%init : tensor<256xf32>) {
  ^bb0(%x: f32, %y: f32, %out: f32):
    %val = arith.addf %x, %y : f32
    linalg.yield %val : f32
  } -> tensor<256xf32>
  bufferization.materialize_in_destination %result in writable %dest
      : (tensor<256xf32>, memref<256xf32>) -> ()
  return
}
