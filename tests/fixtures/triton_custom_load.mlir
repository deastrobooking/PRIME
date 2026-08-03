#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>

module {
  tt.func @load_fixture(%pointer: tensor<256x!tt.ptr<f32>, #blocked>) {
    %loaded = tt.load %pointer : tensor<256x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
