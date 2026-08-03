// Candidate introduces an additional intermediate layout conversion.
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#intermediate = #ttg.blocked<{sizePerThread = [4, 1], threadsPerWarp = [4, 8], warpsPerCTA = [1, 4], order = [0, 1]}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 2}>

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:80"} {
  tt.func @layout_example(%arg0: tensor<128x64xf16, #blocked>) -> tensor<128x64xf16, #dot> {
    %0 = ttg.convert_layout %arg0 : tensor<128x64xf16, #blocked> -> tensor<128x64xf16, #intermediate> loc(#loc1)
    %1 = ttg.convert_layout %0 : tensor<128x64xf16, #intermediate> -> tensor<128x64xf16, #dot> loc(#loc3)
    %2 = tt.reduce %1 {axis = 1 : i32} : tensor<128x64xf16, #dot> -> tensor<128xf16, #ttg.slice<{dim = 1, parent = #dot}>> loc(#loc2)
    tt.return %1 : tensor<128x64xf16, #dot>
  } loc(#loc)
} loc(#loc)

#loc = loc("fixtures/layout_example.py":10:0)
#loc1 = loc("fixtures/layout_example.py":12:8)
#loc2 = loc("fixtures/layout_example.py":13:8)
#loc3 = loc("fixtures/layout_example.py":14:8)
