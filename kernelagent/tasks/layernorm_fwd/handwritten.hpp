// Plain hand-written layernorm: mean and variance use 32 independent partial
// sums so both reductions vectorise without -ffast-math.
template <typename F>
static inline float lane_sum(int n, F term) {
  constexpr int kLanes = 32;
  float lanes[kLanes] = {};
  int i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    for (int k = 0; k < kLanes; ++k) lanes[k] += term(i + k);
  }
  float sum = 0.0f;
  for (float lane : lanes) sum += lane;
  for (; i < n; ++i) sum += term(i);
  return sum;
}

static void layernorm(int rows, int cols, float eps, const float* __restrict x,
                      const float* __restrict gamma, const float* __restrict beta,
                      float* __restrict out) {
  for (int r = 0; r < rows; ++r) {
    const float* __restrict row = x + static_cast<size_t>(r) * cols;
    float* __restrict dst = out + static_cast<size_t>(r) * cols;
    const float mean = lane_sum(cols, [=](int i) { return row[i]; }) / cols;
    const float var = lane_sum(cols, [=](int i) { return (row[i] - mean) * (row[i] - mean); }) / cols;
    const float inv = 1.0f / std::sqrt(var + eps);
    for (int c = 0; c < cols; ++c) dst[c] = (row[c] - mean) * inv * gamma[c] + beta[c];
  }
}
