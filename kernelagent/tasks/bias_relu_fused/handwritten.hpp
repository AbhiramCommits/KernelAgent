// Plain hand-written bias + ReLU: one loop with a compare instead of fmax.
static void bias_relu(int rows, int cols, const float* __restrict x, const float* __restrict bias,
                      float* __restrict out) {
  for (int r = 0; r < rows; ++r) {
    const float b = bias[r];
    const float* __restrict src = x + static_cast<size_t>(r) * cols;
    float* __restrict dst = out + static_cast<size_t>(r) * cols;
    for (int c = 0; c < cols; ++c) {
      const float v = src[c] + b;
      dst[c] = v > 0.0f ? v : 0.0f;
    }
  }
}
