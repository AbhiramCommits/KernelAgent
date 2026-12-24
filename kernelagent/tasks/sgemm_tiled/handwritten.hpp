// Plain hand-written GEMM: walk K in cache-sized slabs and fold four rows of B
// into each row of C per pass, which quarters the loads and stores of C.
static void sgemm(int M, int N, int K, const float* __restrict A, const float* __restrict B,
                  float* __restrict C) {
  constexpr int kSlab = 128;
  std::fill(C, C + static_cast<size_t>(M) * N, 0.0f);
  for (int k0 = 0; k0 < K; k0 += kSlab) {
    const int k1 = std::min(k0 + kSlab, K);
    for (int i = 0; i < M; ++i) {
      float* __restrict c = C + static_cast<size_t>(i) * N;
      const float* a = A + static_cast<size_t>(i) * K;
      int k = k0;
      for (; k + 3 < k1; k += 4) {
        const float* __restrict b0 = B + static_cast<size_t>(k) * N;
        const float* __restrict b1 = b0 + N;
        const float* __restrict b2 = b1 + N;
        const float* __restrict b3 = b2 + N;
        const float a0 = a[k], a1 = a[k + 1], a2 = a[k + 2], a3 = a[k + 3];
        for (int j = 0; j < N; ++j) c[j] += a0 * b0[j] + a1 * b1[j] + a2 * b2[j] + a3 * b3[j];
      }
      for (; k < k1; ++k) {
        const float* __restrict b = B + static_cast<size_t>(k) * N;
        for (int j = 0; j < N; ++j) c[j] += a[k] * b[j];
      }
    }
  }
}
