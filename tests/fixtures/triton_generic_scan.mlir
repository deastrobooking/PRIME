%result = "tt.scan"(%input) <{axis = 0 : i32, reverse = true}> ({
^bb0(%left: f32, %right: f32):
  %sum = arith.addf %left, %right : f32
  tt.scan.return %sum : f32
}) : (tensor<32xf32, #blocked>) -> tensor<32xf32, #blocked>
