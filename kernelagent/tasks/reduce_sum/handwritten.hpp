// Plain hand-written row sum: 32 independent partial sums, so the compiler can
// keep several vector accumulators in flight without -ffast-math.
static void reduce_rows(int rows, int cols, const float* __restrict x, float* __restrict y) {
  constexpr int kLanes = 32;
  for (int r = 0; r < rows; ++r) {
    const float* row = x + static_cast<size_t>(r) * cols;
    float lanes[kLanes] = {};
    int c = 0;
    for (; c + kLanes <= cols; c += kLanes) {
      for (int k = 0; k < kLanes; ++k) lanes[k] += row[c + k];
    }
    float sum = 0.0f;
    for (float lane : lanes) sum += lane;
    for (; c < cols; ++c) sum += row[c];
    y[r] = sum;
  }
}
