%transposed = ttg.memdesc_trans %source {order = array<i32: 1, 0>}
  : !ttg.memdesc<16x32xf16, #shared, #smem, mutable> ->
  !ttg.memdesc<32x16xf16, #shared_t, #smem, mutable>
