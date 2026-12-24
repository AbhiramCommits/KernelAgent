// Plain hand-written CSR matvec: the textbook loop with four partial sums.
static void spmv(int m, int /*nnz*/, const int32_t* __restrict rowptr,
                 const int32_t* __restrict cols, const float* __restrict vals,
                 const float* __restrict x, float* __restrict y) {
  for (int row = 0; row < m; ++row) {
    const int end = rowptr[row + 1];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int j = rowptr[row];
    for (; j + 3 < end; j += 4) {
      s0 += vals[j] * x[cols[j]];
      s1 += vals[j + 1] * x[cols[j + 1]];
      s2 += vals[j + 2] * x[cols[j + 2]];
      s3 += vals[j + 3] * x[cols[j + 3]];
    }
    for (; j < end; ++j) s0 += vals[j] * x[cols[j]];
    y[row] = (s0 + s1) + (s2 + s3);
  }
}
