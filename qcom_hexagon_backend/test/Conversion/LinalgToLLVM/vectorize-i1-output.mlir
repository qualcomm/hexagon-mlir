// RUN: linalg-hexagon-opt -split-input-file %s -hexagon-vectorization | FileCheck %s
// RUN: linalg-hexagon-opt -split-input-file %s -disable-i1-vectorization -hexagon-vectorization | FileCheck %s --check-prefix=NOTVEC
// RUN: linalg-hexagon-opt -split-input-file %s --pass-pipeline="builtin.module(hexagon-vectorization,func.func(expand-bool-vec))" | FileCheck %s --check-prefix=EXPANDVEC

// Without disable-i1-vectorization: i1-involving linalg.generic ops vectorize.
// With    disable-i1-vectorization: those ops are marked and skipped; linalg.generic survives.
// expand-bool-vec runs after vectorization and does NOT prevent i1 vector stores;
// it only rewrites arith.uitofp on vector<Nxi1> — the vector<32xi1> stores remain.
// Derived from real patterns observed in LLM workloads after HexagonVectorization.

// Pattern A: parallel, tensor<32xi32> -> tensor<32xi1> via cmpi + logic chain
// Output is i1, so vectorization produces a vector.transfer_write of vector<32xi1>.

#map = affine_map<(d0) -> (d0)>

// CHECK-LABEL: func.func @pattern_a_cmpi_ori_chain
// CHECK:         vector.transfer_read {{.*}} : tensor<32xi32>, vector<32xi32>
// CHECK:         arith.cmpi eq, {{.*}} : vector<32xi32>
// CHECK:         arith.cmpi eq, {{.*}} : vector<32xi32>
// CHECK:         arith.ori {{.*}} : vector<32xi1>
// CHECK:         arith.cmpi eq, {{.*}} : vector<32xi32>
// CHECK:         arith.ori {{.*}} : vector<32xi1>
// CHECK:         vector.transfer_write {{.*}} : vector<32xi1>, tensor<32xi1>
// CHECK-NOT:     linalg.generic
// NOTVEC-LABEL: func.func @pattern_a_cmpi_ori_chain
// NOTVEC:        linalg.generic
// NOTVEC-NOT:    vector.transfer_write
// EXPANDVEC-LABEL: func.func @pattern_a_cmpi_ori_chain
// EXPANDVEC:        vector.transfer_write {{.*}} : vector<32xi1>, tensor<32xi1>
// EXPANDVEC-NOT:    linalg.generic
func.func @pattern_a_cmpi_ori_chain(%a: tensor<32xi32>, %out: tensor<32xi1>) -> tensor<32xi1> {
  %c0 = arith.constant 258880 : i32
  %c1 = arith.constant 258884 : i32
  %c2 = arith.constant 258881 : i32
  %result = linalg.generic {
      indexing_maps = [#map, #map], iterator_types = ["parallel"]}
      ins(%a : tensor<32xi32>) outs(%out : tensor<32xi1>) {
    ^bb0(%in: i32, %o: i1):
      %cmp0 = arith.cmpi eq, %in, %c0 : i32
      %cmp1 = arith.cmpi eq, %in, %c1 : i32
      %or0  = arith.ori %cmp0, %cmp1 : i1
      %cmp2 = arith.cmpi eq, %in, %c2 : i32
      %or1  = arith.ori %or0, %cmp2 : i1
      linalg.yield %or1 : i1
  } -> tensor<32xi1>
  return %result : tensor<32xi1>
}

// -----

#map = affine_map<(d0) -> (d0)>

// CHECK-LABEL: func.func @pattern_a_cmpi_ne
// CHECK:         vector.transfer_read {{.*}} : tensor<32xi32>, vector<32xi32>
// CHECK:         vector.transfer_read {{.*}} : tensor<32xi32>, vector<32xi32>
// CHECK:         arith.cmpi ne, {{.*}} : vector<32xi32>
// CHECK:         vector.transfer_write {{.*}} : vector<32xi1>, tensor<32xi1>
// CHECK-NOT:     linalg.generic
// NOTVEC-LABEL: func.func @pattern_a_cmpi_ne
// NOTVEC:        linalg.generic
// NOTVEC-NOT:    vector.transfer_write
// EXPANDVEC-LABEL: func.func @pattern_a_cmpi_ne
// EXPANDVEC:        vector.transfer_write {{.*}} : vector<32xi1>, tensor<32xi1>
// EXPANDVEC-NOT:    linalg.generic
func.func @pattern_a_cmpi_ne(%a: tensor<32xi32>, %b: tensor<32xi32>,
                              %out: tensor<32xi1>) -> tensor<32xi1> {
  %result = linalg.generic {
      indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]}
      ins(%a, %b : tensor<32xi32>, tensor<32xi32>) outs(%out : tensor<32xi1>) {
    ^bb0(%in: i32, %in1: i32, %o: i1):
      %cmp = arith.cmpi ne, %in, %in1 : i32
      linalg.yield %cmp : i1
  } -> tensor<32xi1>
  return %result : tensor<32xi1>
}

// -----

#map  = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0) -> ()>

// Scalar broadcast input (tensor<i32>) with 1D output tensor<32xi1>.
// CHECK-LABEL: func.func @pattern_a_cmpi_sle_scalar_rhs
// CHECK:         vector.transfer_read {{.*}} : tensor<32xi32>, vector<32xi32>
// CHECK:         arith.cmpi sle, {{.*}} : vector<32xi32>
// CHECK:         vector.transfer_write {{.*}} : vector<32xi1>, tensor<32xi1>
// CHECK-NOT:     linalg.generic
// NOTVEC-LABEL: func.func @pattern_a_cmpi_sle_scalar_rhs
// NOTVEC:        linalg.generic
// NOTVEC-NOT:    vector.transfer_write
// EXPANDVEC-LABEL: func.func @pattern_a_cmpi_sle_scalar_rhs
// EXPANDVEC:        vector.transfer_write {{.*}} : vector<32xi1>, tensor<32xi1>
// EXPANDVEC-NOT:    linalg.generic
func.func @pattern_a_cmpi_sle_scalar_rhs(%a: tensor<32xi32>, %scalar: tensor<i32>,
                                          %out: tensor<32xi1>) -> tensor<32xi1> {
  %result = linalg.generic {
      indexing_maps = [#map, #map1, #map], iterator_types = ["parallel"]}
      ins(%a, %scalar : tensor<32xi32>, tensor<i32>) outs(%out : tensor<32xi1>) {
    ^bb0(%in: i32, %sc: i32, %o: i1):
      %cmp = arith.cmpi sle, %in, %sc : i32
      linalg.yield %cmp : i1
  } -> tensor<32xi1>
  return %result : tensor<32xi1>
}

// -----

// Pattern D: reduction tensor<32xf32> x 2 -> tensor<i1> (any-not-equal).
// Vectorized via vector.multi_reduction <or>. Output is scalar tensor<i1>;
// the write is a 0-d vector.transfer_write of vector<i1>, not a wide store.

#map  = affine_map<(d0) -> (d0)>
#map1 = affine_map<(d0) -> ()>

// CHECK-LABEL: func.func @pattern_d_reduction_to_scalar_i1
// CHECK:         vector.transfer_read {{.*}} : tensor<32xf32>, vector<32xf32>
// CHECK:         vector.transfer_read {{.*}} : tensor<32xf32>, vector<32xf32>
// CHECK:         arith.cmpf oeq, {{.*}} : vector<32xf32>
// CHECK:         arith.xori {{.*}} : vector<32xi1>
// CHECK:         vector.multi_reduction <or>, {{.*}} [0] : vector<32xi1> to i1
// CHECK:         vector.transfer_write {{.*}} : vector<i1>, tensor<i1>
// CHECK-NOT:     linalg.generic
// NOTVEC-LABEL: func.func @pattern_d_reduction_to_scalar_i1
// NOTVEC:        linalg.generic
// NOTVEC-NOT:    vector.transfer_write
// EXPANDVEC-LABEL: func.func @pattern_d_reduction_to_scalar_i1
// EXPANDVEC:        vector.transfer_write {{.*}} : vector<i1>, tensor<i1>
// EXPANDVEC-NOT:    linalg.generic
func.func @pattern_d_reduction_to_scalar_i1(%a: tensor<32xf32>, %b: tensor<32xf32>,
                                             %out: tensor<i1>) -> tensor<i1> {
  %true = arith.constant true
  %result = linalg.generic {
      indexing_maps = [#map, #map, #map1], iterator_types = ["reduction"]}
      ins(%a, %b : tensor<32xf32>, tensor<32xf32>) outs(%out : tensor<i1>) {
    ^bb0(%in: f32, %in1: f32, %o: i1):
      %cmp  = arith.cmpf oeq, %in, %in1 : f32
      %xor  = arith.xori %cmp, %true : i1
      %or   = arith.ori %o, %xor : i1
      linalg.yield %or : i1
  } -> tensor<i1>
  return %result : tensor<i1>
}

// -----

// Pattern F: helper-function patterns with tensor<32xi1> operands/results.
// _take:  cmpi slt on i32 vectors -> tensor<32xi1>; produces vector store of bools.
// _where: i1 mask selects between two vectors -> i32/f32 output (no i1 store).

#map = affine_map<(d0) -> (d0)>

// CHECK-LABEL: func.func @pattern_f_take
// CHECK:         vector.transfer_read {{.*}} : tensor<32xi32>, vector<32xi32>
// CHECK:         vector.transfer_read {{.*}} : tensor<32xi32>, vector<32xi32>
// CHECK:         arith.cmpi slt, {{.*}} : vector<32xi32>
// CHECK:         vector.transfer_write {{.*}} : vector<32xi1>, tensor<32xi1>
// CHECK-NOT:     linalg.generic
// NOTVEC-LABEL: func.func @pattern_f_take
// NOTVEC:        linalg.generic
// NOTVEC-NOT:    vector.transfer_write
// EXPANDVEC-LABEL: func.func @pattern_f_take
// EXPANDVEC:        vector.transfer_write {{.*}} : vector<32xi1>, tensor<32xi1>
// EXPANDVEC-NOT:    linalg.generic
func.func @pattern_f_take(%a: tensor<32xi32>, %b: tensor<32xi32>,
                           %out: tensor<32xi1>) -> tensor<32xi1> {
  %result = linalg.generic {
      indexing_maps = [#map, #map, #map], iterator_types = ["parallel"]}
      ins(%a, %b : tensor<32xi32>, tensor<32xi32>) outs(%out : tensor<32xi1>) {
    ^bb0(%in: i32, %in1: i32, %o: i1):
      %cmp = arith.cmpi slt, %in, %in1 : i32
      linalg.yield %cmp : i1
  } -> tensor<32xi1>
  return %result : tensor<32xi1>
}

// -----

#map = affine_map<(d0) -> (d0)>

// CHECK-LABEL: func.func @pattern_f_where_i32
// CHECK:         vector.transfer_read {{.*}} : tensor<32xi1>, vector<32xi1>
// CHECK:         vector.transfer_read {{.*}} : tensor<32xi32>, vector<32xi32>
// CHECK:         vector.transfer_read {{.*}} : tensor<32xi32>, vector<32xi32>
// CHECK:         arith.select {{.*}} : vector<32xi1>, vector<32xi32>
// CHECK:         vector.transfer_write {{.*}} : vector<32xi32>, tensor<32xi32>
// CHECK-NOT:     linalg.generic
// NOTVEC-LABEL: func.func @pattern_f_where_i32
// NOTVEC:        linalg.generic
// NOTVEC-NOT:    vector.transfer_write
// EXPANDVEC-LABEL: func.func @pattern_f_where_i32
// EXPANDVEC:        vector.transfer_write {{.*}} : vector<32xi32>, tensor<32xi32>
// EXPANDVEC-NOT:    linalg.generic
func.func @pattern_f_where_i32(%mask: tensor<32xi1>, %a: tensor<32xi32>,
                                %b: tensor<32xi32>, %out: tensor<32xi32>) -> tensor<32xi32> {
  %result = linalg.generic {
      indexing_maps = [#map, #map, #map, #map], iterator_types = ["parallel"]}
      ins(%mask, %a, %b : tensor<32xi1>, tensor<32xi32>, tensor<32xi32>) outs(%out : tensor<32xi32>) {
    ^bb0(%m: i1, %in: i32, %in1: i32, %o: i32):
      %sel = arith.select %m, %in, %in1 : i32
      linalg.yield %sel : i32
  } -> tensor<32xi32>
  return %result : tensor<32xi32>
}

// -----

#map = affine_map<(d0) -> (d0)>

// CHECK-LABEL: func.func @pattern_f_where_f32
// CHECK:         vector.transfer_read {{.*}} : tensor<32xi1>, vector<32xi1>
// CHECK:         vector.transfer_read {{.*}} : tensor<32xf32>, vector<32xf32>
// CHECK:         vector.transfer_read {{.*}} : tensor<32xf32>, vector<32xf32>
// CHECK:         arith.select {{.*}} : vector<32xi1>, vector<32xf32>
// CHECK:         vector.transfer_write {{.*}} : vector<32xf32>, tensor<32xf32>
// CHECK-NOT:     linalg.generic
// NOTVEC-LABEL: func.func @pattern_f_where_f32
// NOTVEC:        linalg.generic
// NOTVEC-NOT:    vector.transfer_write
// EXPANDVEC-LABEL: func.func @pattern_f_where_f32
// EXPANDVEC:        vector.transfer_write {{.*}} : vector<32xf32>, tensor<32xf32>
// EXPANDVEC-NOT:    linalg.generic
func.func @pattern_f_where_f32(%mask: tensor<32xi1>, %a: tensor<32xf32>,
                                %b: tensor<32xf32>, %out: tensor<32xf32>) -> tensor<32xf32> {
  %result = linalg.generic {
      indexing_maps = [#map, #map, #map, #map], iterator_types = ["parallel"]}
      ins(%mask, %a, %b : tensor<32xi1>, tensor<32xf32>, tensor<32xf32>) outs(%out : tensor<32xf32>) {
    ^bb0(%m: i1, %in: f32, %in1: f32, %o: f32):
      %sel = arith.select %m, %in, %in1 : f32
      linalg.yield %sel : f32
  } -> tensor<32xf32>
  return %result : tensor<32xf32>
}
