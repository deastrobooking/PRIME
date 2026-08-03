%next = tt.dot %lhs, %rhs, %acc : tensor<32x128xbf16, #lhs> *
                                   tensor<128x32xbf16, #rhs>
                                -> tensor<32x32xf32, #mma>
