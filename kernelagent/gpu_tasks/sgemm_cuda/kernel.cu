// sgemm_cuda: C = A * B on the GPU with row-major float32 matrices.
//
// A block owns BLOCK rows and BLOCK * COLS columns of C; each thread keeps COLS
// adjacent outputs in registers. With USE_SHARED the operands are staged through
// shared memory one BLOCK-deep slice at a time, otherwise every thread reads
// global memory directly.
#include "../harness_cuda.hpp"

#ifndef BLOCK
#define BLOCK 16
#endif
#ifndef COLS
#define COLS 1
#endif
#ifndef UNROLL
#define UNROLL 1
#endif
#ifndef USE_SHARED
#define USE_SHARED 1
#endif

constexpr int kUnroll = UNROLL;

__global__ void sgemm(int M, int N, int K, const float* __restrict__ A,
                      const float* __restrict__ B, float* __restrict__ C) {
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int row = blockIdx.y * BLOCK + ty;
  const int col = (blockIdx.x * BLOCK + tx) * COLS;
  float acc[COLS] = {};

#if USE_SHARED
  __shared__ float a_tile[BLOCK][BLOCK];
  __shared__ float b_tile[BLOCK][BLOCK * COLS];
  for (int k0 = 0; k0 < K; k0 += BLOCK) {
    a_tile[ty][tx] = (row < M && k0 + tx < K) ? A[row * K + k0 + tx] : 0.0f;
    for (int c = 0; c < COLS; ++c) {
      b_tile[ty][tx * COLS + c] = (k0 + ty < K && col + c < N) ? B[(k0 + ty) * N + col + c] : 0.0f;
    }
    __syncthreads();
#pragma unroll kUnroll
    for (int k = 0; k < BLOCK; ++k) {
      const float a = a_tile[ty][k];
      for (int c = 0; c < COLS; ++c) acc[c] += a * b_tile[k][tx * COLS + c];
    }
    __syncthreads();
  }
#else
  if (row < M) {
#pragma unroll kUnroll
    for (int k = 0; k < K; ++k) {
      const float a = A[row * K + k];
      for (int c = 0; c < COLS; ++c) {
        if (col + c < N) acc[c] += a * B[k * N + col + c];
      }
    }
  }
#endif

  if (row < M) {
    for (int c = 0; c < COLS; ++c) {
      if (col + c < N) C[row * N + col + c] = acc[c];
    }
  }
}

int main(int argc, char** argv) {
  ka::Args args = ka::parse_args(argc, argv);
  const int M = static_cast<int>(args.dim("M", 512));
  const int N = static_cast<int>(args.dim("N", 512));
  const int K = static_cast<int>(args.dim("K", 512));

  std::vector<float> a(static_cast<size_t>(M) * K);
  std::vector<float> b(static_cast<size_t>(K) * N);
  std::vector<float> c(static_cast<size_t>(M) * N, 0.0f);
  ka::load_or_random(a.data(), a.size(), args.input_dir, "a.bin", 1234);
  ka::load_or_random(b.data(), b.size(), args.input_dir, "b.bin", 5678);
  ka::maybe_dump_input(args, "a.bin", a.data(), a.size() * sizeof(float));
  ka::maybe_dump_input(args, "b.bin", b.data(), b.size() * sizeof(float));

  const float* A = ka::to_device(a);
  const float* B = ka::to_device(b);
  float* C = ka::to_device(c);
  const dim3 block(BLOCK, BLOCK);
  const dim3 grid((N + BLOCK * COLS - 1) / (BLOCK * COLS), (M + BLOCK - 1) / BLOCK);
  ka::run_and_report(args, [&] { sgemm<<<grid, block>>>(M, N, K, A, B, C); }, C, c);
  return 0;
}
