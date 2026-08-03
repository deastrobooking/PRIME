#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32],
                         warpsPerCTA = [1], order = [0]}>

module {
  tt.func public @store(
      %pointer: tensor<256x!tt.ptr<f32>, #blocked>,
      %value: tensor<256xf32, #blocked>) {
    tt.store %pointer, %value : tensor<256x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
