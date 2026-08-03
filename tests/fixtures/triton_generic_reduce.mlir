%result = "tt.reduce" (%input) ({
^bb0(%left: f16, %right: f16):
  %sum = arith.addf %left, %right : f16
  tt.reduce.return %sum : f16
}) {axis = 0 : i32} : (tensor<16x16xf16, #blocked>) -> tensor<16xf16, #slice>
