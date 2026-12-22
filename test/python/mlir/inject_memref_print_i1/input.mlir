// RUN: linalg-hexagon-opt -hexagon-inject-memref-print %s

module {
  func.func @test_i1_memref(%arg0: memref<128xi1>) {
    return
  }
}
