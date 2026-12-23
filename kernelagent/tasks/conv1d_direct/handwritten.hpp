// Plain hand-written conv1d: apply every tap of a filter in one pass over a
// cache-sized piece of the output. Kernel sizes 3 and 5 get a fixed-size loop.
template <int TAPS>
static inline void add_taps(int n, const float* __restrict x, const float* __restrict w,
                            float* __restrict out) {
  for (int l = 0; l < n; ++l) {
    float acc = out[l];
    for (int k = 0; k < TAPS; ++k) acc += x[l + k] * w[k];
    out[l] = acc;
  }
}

static void conv1d(int c_in, int c_out, int length, int kernel, const float* __restrict x,
                   const float* __restrict w, float* __restrict out) {
  constexpr int kPiece = 4096;
  const int l_out = length - kernel + 1;
  std::fill(out, out + static_cast<size_t>(c_out) * l_out, 0.0f);
  for (int l0 = 0; l0 < l_out; l0 += kPiece) {
    const int n = std::min(kPiece, l_out - l0);
    for (int oc = 0; oc < c_out; ++oc) {
      float* dst = out + static_cast<size_t>(oc) * l_out + l0;
      for (int ci = 0; ci < c_in; ++ci) {
        const float* src = x + static_cast<size_t>(ci) * length + l0;
        const float* taps = w + (static_cast<size_t>(oc) * c_in + ci) * kernel;
        if (kernel == 3) {
          add_taps<3>(n, src, taps, dst);
        } else if (kernel == 5) {
          add_taps<5>(n, src, taps, dst);
        } else {
          for (int k = 0; k < kernel; ++k) add_taps<1>(n, src + k, taps + k, dst);
        }
      }
    }
  }
}
