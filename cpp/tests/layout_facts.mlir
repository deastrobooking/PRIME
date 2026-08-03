#blocked0 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 4],
                          warpsPerCTA = [1, 1], order = [1, 0]}>
#blocked1 = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 8],
                          warpsPerCTA = [1, 1], order = [0, 1]}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32,
                   "ttg.threads-per-warp" = 32 : i32,
                   ttg.target = "cuda:80"} {
  tt.func public @layout_fixture(
      %arg0: tensor<16x16xf32, #blocked0>)
      -> tensor<16x16xf32, #blocked1> {
    %0 = ttg.convert_layout %arg0
        : tensor<16x16xf32, #blocked0>
          -> tensor<16x16xf32, #blocked1> loc(#kernel_loc)
    tt.return %0 : tensor<16x16xf32, #blocked1>
  }
}

#kernel_loc = loc("fixture.py":10:5)
