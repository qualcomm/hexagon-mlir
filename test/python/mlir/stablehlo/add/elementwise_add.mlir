module {
  func.func public @elementwise_add(
      %lhs: tensor<8x16xf32>, %rhs: tensor<8x16xf32>) -> tensor<8x16xf32> {
    %sum = stablehlo.add %lhs, %rhs : tensor<8x16xf32>
    return %sum : tensor<8x16xf32>
  }
}
