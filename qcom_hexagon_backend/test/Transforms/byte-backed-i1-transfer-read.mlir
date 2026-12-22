// RUN: linalg-hexagon-opt %s -hexagon-scalarize-byte-backed-i1-transfers | FileCheck %s

func.func @byte_backed_i1_transfer_read(
    %arg0: memref<4xi1>, %base: index) -> vector<4xi1> {
  %false = arith.constant false
  %mask = vector.transfer_read %arg0[%base], %false {in_bounds = [true]}
      : memref<4xi1>, vector<4xi1>
  return %mask : vector<4xi1>
}

func.func @byte_backed_i1_transfer_read_at_limit(
    %arg0: memref<128xi1>, %base: index) -> vector<128xi1> {
  %false = arith.constant false
  %mask = vector.transfer_read %arg0[%base], %false {in_bounds = [true]}
      : memref<128xi1>, vector<128xi1>
  return %mask : vector<128xi1>
}

func.func @byte_backed_i1_transfer_read_over_limit(
    %arg0: memref<1024xi1>, %base: index) -> vector<1024xi1> {
  %false = arith.constant false
  %mask = vector.transfer_read %arg0[%base], %false {in_bounds = [true]}
      : memref<1024xi1>, vector<1024xi1>
  return %mask : vector<1024xi1>
}

func.func @byte_backed_i1_transfer_write_at_limit(
    %values: vector<128xi1>, %arg0: memref<128xi1>, %base: index) {
  vector.transfer_write %values, %arg0[%base] {in_bounds = [true]}
      : vector<128xi1>, memref<128xi1>
  return
}

func.func @byte_backed_i1_transfer_write_over_limit(
    %values: vector<1024xi1>, %arg0: memref<1024xi1>, %base: index) {
  vector.transfer_write %values, %arg0[%base] {in_bounds = [true]}
      : vector<1024xi1>, memref<1024xi1>
  return
}

// CHECK-LABEL: func.func @byte_backed_i1_transfer_read
// CHECK-DAG: %[[C1:.*]] = arith.constant 1 : index
// CHECK-DAG: %[[C2:.*]] = arith.constant 2 : index
// CHECK-DAG: %[[C3:.*]] = arith.constant 3 : index

// Lane 0: load directly at %base (no offset).
// CHECK: %[[B0:.*]] = memref.load %arg0[%arg1] : memref<4xi1>

// Lane 1: add 1 to %base before loading.
// CHECK: %[[I1:.*]] = arith.addi %arg1, %[[C1]] : index
// CHECK: %[[B1:.*]] = memref.load %arg0[%[[I1]]] : memref<4xi1>

// Lane 2: add 2 to %base before loading.
// CHECK: %[[I2:.*]] = arith.addi %arg1, %[[C2]] : index
// CHECK: %[[B2:.*]] = memref.load %arg0[%[[I2]]] : memref<4xi1>

// Lane 3: add 3 to %base before loading.
// CHECK: %[[I3:.*]] = arith.addi %arg1, %[[C3]] : index
// CHECK: %[[B3:.*]] = memref.load %arg0[%[[I3]]] : memref<4xi1>

// Assemble the lanes; the original transfer_read must be gone.
// CHECK: %[[MASK:.*]] = vector.from_elements %[[B0]], %[[B1]], %[[B2]], %[[B3]] : vector<4xi1>
// CHECK-NOT: vector.transfer_read
// CHECK: return %[[MASK]] : vector<4xi1>

// At the default limit, all 128 lanes are scalarized.
// CHECK-LABEL: func.func @byte_backed_i1_transfer_read_at_limit
// CHECK-COUNT-128: memref.load %arg0
// CHECK: vector.from_elements
// CHECK-NOT: vector.transfer_read
// CHECK: return

// Above the limit, preserve the transfer_read instead of expanding its lanes.
// CHECK-LABEL: func.func @byte_backed_i1_transfer_read_over_limit
// CHECK: %[[LARGE_MASK:.*]] = vector.transfer_read
// CHECK-NOT: memref.load
// CHECK: return %[[LARGE_MASK]] : vector<1024xi1>

// Writes scalarize at the same 128-lane limit as reads.
// CHECK-LABEL: func.func @byte_backed_i1_transfer_write_at_limit
// CHECK-COUNT-128: memref.store
// CHECK-NOT: vector.transfer_write
// CHECK: return

// Above the shared limit, leave the transfer_write intact.
// CHECK-LABEL: func.func @byte_backed_i1_transfer_write_over_limit
// CHECK: vector.transfer_write
// CHECK-NOT: memref.store
// CHECK: return
