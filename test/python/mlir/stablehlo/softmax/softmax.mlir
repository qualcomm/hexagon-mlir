module {
  func.func public @softmax(%input: tensor<8x16xf32>) -> tensor<8x16xf32> {
    %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %row_max = stablehlo.reduce(%input init: %neg_inf) applies stablehlo.maximum across dimensions = [1] : (tensor<8x16xf32>, tensor<f32>) -> tensor<8xf32>
    %row_max_2d = stablehlo.broadcast_in_dim %row_max, dims = [0] : (tensor<8xf32>) -> tensor<8x1xf32>
    %row_max_full = stablehlo.broadcast_in_dim %row_max_2d, dims = [0, 1] : (tensor<8x1xf32>) -> tensor<8x16xf32>
    %shifted = stablehlo.subtract %input, %row_max_full : tensor<8x16xf32>
    %exp = stablehlo.exponential %shifted : tensor<8x16xf32>
    %row_sum = stablehlo.reduce(%exp init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<8x16xf32>, tensor<f32>) -> tensor<8xf32>
    %row_sum_2d = stablehlo.broadcast_in_dim %row_sum, dims = [0] : (tensor<8xf32>) -> tensor<8x1xf32>
    %row_sum_full = stablehlo.broadcast_in_dim %row_sum_2d, dims = [0, 1] : (tensor<8x1xf32>) -> tensor<8x16xf32>
    %result = stablehlo.divide %exp, %row_sum_full : tensor<8x16xf32>
    return %result : tensor<8x16xf32>
  }
}
