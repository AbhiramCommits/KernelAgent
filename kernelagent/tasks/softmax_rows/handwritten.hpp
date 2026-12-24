// Plain hand-written softmax: a polynomial exp the compiler can vectorise, in
// place of a libm call per element, and one exp per element instead of two.
static inline float exp_nonpositive(float v) {
  // exp(v) = 2^n * exp(r), with |r| <= ln(2)/2. Results below 2^-126 clamp there.
  v = v < -87.0f ? -87.0f : v;
  const float n = static_cast<float>(static_cast<int>(v * 1.44269504f - 0.5f));
  const float r = (v - n * 0.693359375f) + n * 2.12194440e-4f;
  const float p =
      1.0f +
      r * (1.0f +
           r * (0.5f +
                r * (1.6666667e-1f + r * (4.1666667e-2f + r * (8.3333333e-3f + r * 1.3888889e-3f)))));
  const int32_t bits = (static_cast<int32_t>(n) + 127) << 23;
  float scale;
  std::memcpy(&scale, &bits, sizeof(scale));
  return p * scale;
}

static void softmax(int rows, int cols, const float* __restrict x, float* __restrict out) {
  constexpr int kLanes = 32;
  for (int r = 0; r < rows; ++r) {
    const float* __restrict row = x + static_cast<size_t>(r) * cols;
    float* __restrict dst = out + static_cast<size_t>(r) * cols;

    float peaks[kLanes];
    std::fill(peaks, peaks + kLanes, -INFINITY);
    int c = 0;
    for (; c + kLanes <= cols; c += kLanes) {
      for (int k = 0; k < kLanes; ++k) peaks[k] = row[c + k] > peaks[k] ? row[c + k] : peaks[k];
    }
    float peak = *std::max_element(peaks, peaks + kLanes);
    for (; c < cols; ++c) peak = std::max(peak, row[c]);

    for (int i = 0; i < cols; ++i) dst[i] = exp_nonpositive(row[i] - peak);

    float lanes[kLanes] = {};
    for (c = 0; c + kLanes <= cols; c += kLanes) {
      for (int k = 0; k < kLanes; ++k) lanes[k] += dst[c + k];
    }
    float sum = 0.0f;
    for (float lane : lanes) sum += lane;
    for (; c < cols; ++c) sum += dst[c];

    const float inv = 1.0f / sum;
    for (int i = 0; i < cols; ++i) dst[i] *= inv;
  }
}
