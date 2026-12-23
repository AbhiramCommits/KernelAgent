// Plain hand-written transpose: square blocks, contiguous writes, no buffer.
static void transpose(int m, int n, const float* __restrict in, float* __restrict out) {
  constexpr int kBlock = 16;
  for (int i0 = 0; i0 < m; i0 += kBlock) {
    const int i1 = std::min(i0 + kBlock, m);
    for (int j0 = 0; j0 < n; j0 += kBlock) {
      const int j1 = std::min(j0 + kBlock, n);
      for (int j = j0; j < j1; ++j) {
        float* __restrict dst = out + static_cast<size_t>(j) * m;
        for (int i = i0; i < i1; ++i) dst[i] = in[static_cast<size_t>(i) * n + j];
      }
    }
  }
}
