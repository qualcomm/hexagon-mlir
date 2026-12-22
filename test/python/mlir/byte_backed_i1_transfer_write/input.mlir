func.func @byte_backed_i1_transfer_write(
    %arg0: memref<*xi1>, %arg1: memref<*xi1>, %arg2: memref<*xi8>) {
  %c0 = arith.constant 0 : index
  %src = memref.reinterpret_cast %arg0 to offset: [%c0], sizes: [8], strides: [1]
      : memref<*xi1> to memref<8xi1, strided<[1], offset: ?>>
  %dst = memref.reinterpret_cast %arg1 to offset: [%c0], sizes: [8], strides: [1]
      : memref<*xi1> to memref<8xi1, strided<[1], offset: ?>>
  %out = memref.reinterpret_cast %arg2 to offset: [%c0], sizes: [8], strides: [1]
      : memref<*xi8> to memref<8xi8, strided<[1], offset: ?>>

  %false = arith.constant false
  %values = vector.transfer_read %src[%c0], %false {in_bounds = [true]}
      : memref<8xi1, strided<[1], offset: ?>>, vector<8xi1>
  vector.transfer_write %values, %dst[%c0] {in_bounds = [true]}
      : vector<8xi1>, memref<8xi1, strided<[1], offset: ?>>
  %written = vector.transfer_read %dst[%c0], %false {in_bounds = [true]}
      : memref<8xi1, strided<[1], offset: ?>>, vector<8xi1>

  %v0 = vector.extract %written[0] : i1 from vector<8xi1>
  %b0 = arith.extui %v0 : i1 to i8
  memref.store %b0, %out[%c0] : memref<8xi8, strided<[1], offset: ?>>
  %c1 = arith.constant 1 : index
  %v1 = vector.extract %written[1] : i1 from vector<8xi1>
  %b1 = arith.extui %v1 : i1 to i8
  memref.store %b1, %out[%c1] : memref<8xi8, strided<[1], offset: ?>>
  %c2 = arith.constant 2 : index
  %v2 = vector.extract %written[2] : i1 from vector<8xi1>
  %b2 = arith.extui %v2 : i1 to i8
  memref.store %b2, %out[%c2] : memref<8xi8, strided<[1], offset: ?>>
  %c3 = arith.constant 3 : index
  %v3 = vector.extract %written[3] : i1 from vector<8xi1>
  %b3 = arith.extui %v3 : i1 to i8
  memref.store %b3, %out[%c3] : memref<8xi8, strided<[1], offset: ?>>
  %c4 = arith.constant 4 : index
  %v4 = vector.extract %written[4] : i1 from vector<8xi1>
  %b4 = arith.extui %v4 : i1 to i8
  memref.store %b4, %out[%c4] : memref<8xi8, strided<[1], offset: ?>>
  %c5 = arith.constant 5 : index
  %v5 = vector.extract %written[5] : i1 from vector<8xi1>
  %b5 = arith.extui %v5 : i1 to i8
  memref.store %b5, %out[%c5] : memref<8xi8, strided<[1], offset: ?>>
  %c6 = arith.constant 6 : index
  %v6 = vector.extract %written[6] : i1 from vector<8xi1>
  %b6 = arith.extui %v6 : i1 to i8
  memref.store %b6, %out[%c6] : memref<8xi8, strided<[1], offset: ?>>
  %c7 = arith.constant 7 : index
  %v7 = vector.extract %written[7] : i1 from vector<8xi1>
  %b7 = arith.extui %v7 : i1 to i8
  memref.store %b7, %out[%c7] : memref<8xi8, strided<[1], offset: ?>>
  return
}
