// Reduced TTGIR fixture for offline extraction. It is intentionally not linked
// to a target-specific lowering pipeline.
#blocked = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#dot = #ttg.dot_op<{opIdx = 0, parent = #blocked, kWidth = 2}>

module attributes {"ttg.num-warps" = 4 : i32, ttg.target = "cuda:80"} {
  tt.func @layout_example(%arg0: tensor<128x64xf16, #blocked>) -> tensor<128x64xf16, #dot> {
    %0 = ttg.convert_layout %arg0 : tensor<128x64xf16, #blocked> -> tensor<128x64xf16, #dot> loc(#loc1)
    %1 = tt.reduce %0 {axis = 1 : i32} : tensor<128x64xf16, #dot> -> tensor<128xf16, #ttg.slice<{dim = 1, parent = #dot}>> loc(#loc2)
    tt.return %0 : tensor<128x64xf16, #dot>
  } loc(#loc)
} loc(#loc)

#loc = loc("fixtures/layout_example.py":10:0)
#loc1 = loc("fixtures/layout_example.py":12:8)
#loc2 = loc("fixtures/layout_example.py":13:8)

