// reduce_sum_cuda: row-wise sum of a row-major float32 matrix on the GPU.
//
// PER_ROW_BLOCK=1 gives each row its own block: threads take strided elements
// and combine partial sums through shared memory. PER_ROW_BLOCK=0 gives each row
// a single thread. LANES is the number of adjacent floats read per load.
#include "../harness_cuda.hpp"

#ifndef THREADS
#define THREADS 128
#endif
#ifndef LANES
#define LANES 1
#endif
#ifndef UNROLL
#define UNROLL 1
#endif
#ifndef PER_ROW_BLOCK
#define PER_ROW_BLOCK 1
#endif

constexpr int kUnroll = UNROLL;

// Sum of LANES adjacent elements starting at x[i]; reads past `n` count as zero.
__device__ inline float load(const float* x, int i, int n) {
#if LANES == 4
  if (i + 4 <= n) {
    const float4 v = *reinterpret_cast<const float4*>(x + i);
    return v.x + v.y + v.z + v.w;
  }
#endif
  float sum = 0.0f;
  for (int lane = 0; lane < LANES && i + lane < n; ++lane) sum += x[i + lane];
  return sum;
}

__global__ void reduce_sum(int M, int N, const float* __restrict__ X, float* __restrict__ out) {
#if PER_ROW_BLOCK
  __shared__ float partial[THREADS];
  const int row = blockIdx.x;
  const int start = threadIdx.x * LANES;
#else
  const int row = blockIdx.x * THREADS + threadIdx.x;
  const int start = 0;
  if (row >= M) return;
#endif
  const float* x = X + static_cast<size_t>(row) * N;
  float acc = 0.0f;
#if PER_ROW_BLOCK
#pragma unroll kUnroll
  for (int i = start; i < N; i += THREADS * LANES) acc += load(x, i, N);
  partial[threadIdx.x] = acc;
  __syncthreads();
  for (int half = THREADS / 2; half > 0; half /= 2) {
    if (static_cast<int>(threadIdx.x) < half) partial[threadIdx.x] += partial[threadIdx.x + half];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[row] = partial[0];
#else
#pragma unroll kUnroll
  for (int i = start; i < N; i += LANES) acc += load(x, i, N);
  out[row] = acc;
#endif
}

int main(int argc, char** argv) {
  ka::Args args = ka::parse_args(argc, argv);
  const int M = static_cast<int>(args.dim("M", 4096));
  const int N = static_cast<int>(args.dim("N", 4096));
#if LANES == 4
  if (N % 4 != 0) {
    std::fprintf(stderr, "LANES=4 needs N to be a multiple of 4\n");
    return 2;
  }
#endif

  std::vector<float> x(static_cast<size_t>(M) * N);
  std::vector<float> sums(static_cast<size_t>(M), 0.0f);
  ka::load_or_random(x.data(), x.size(), args.input_dir, "x.bin", 4321);
  ka::maybe_dump_input(args, "x.bin", x.data(), x.size() * sizeof(float));

  const float* X = ka::to_device(x);
  float* out = ka::to_device(sums);
  const int blocks = PER_ROW_BLOCK ? M : (M + THREADS - 1) / THREADS;
  ka::run_and_report(args, [&] { reduce_sum<<<blocks, THREADS>>>(M, N, X, out); }, out, sums);
  return 0;
}
