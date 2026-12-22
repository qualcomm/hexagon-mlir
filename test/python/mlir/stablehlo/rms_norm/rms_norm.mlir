module {
  func.func public @rms_norm(%input: tensor<8x32xf32>) -> tensor<8x32xf32> {
    %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %scale = stablehlo.constant dense<3.125000e-02> : tensor<f32>
    %epsilon = stablehlo.constant dense<1.000000e-05> : tensor<f32>
    %squared = stablehlo.multiply %input, %input : tensor<8x32xf32>
    %sum_squares = stablehlo.reduce(%squared init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<8x32xf32>, tensor<f32>) -> tensor<8xf32>
    %scale_rows = stablehlo.broadcast_in_dim %scale, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %mean_square = stablehlo.multiply %sum_squares, %scale_rows : tensor<8xf32>
    %epsilon_rows = stablehlo.broadcast_in_dim %epsilon, dims = [] : (tensor<f32>) -> tensor<8xf32>
    %mean_plus_epsilon = stablehlo.add %mean_square, %epsilon_rows : tensor<8xf32>
    %rms = stablehlo.sqrt %mean_plus_epsilon : tensor<8xf32>
    %rms_2d = stablehlo.broadcast_in_dim %rms, dims = [0] : (tensor<8xf32>) -> tensor<8x1xf32>
    %rms_full = stablehlo.broadcast_in_dim %rms_2d, dims = [0, 1] : (tensor<8x1xf32>) -> tensor<8x32xf32>
    %result = stablehlo.divide %input, %rms_full : tensor<8x32xf32>
    return %result : tensor<8x32xf32>
  }
}
