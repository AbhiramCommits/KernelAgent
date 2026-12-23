// CUDA additions to the shared benchmark harness.
//
// Timing covers the kernel launch plus a device synchronise, with the inputs
// already on the device. Host transfers are not part of the measurement.
#pragma once

#include <cuda_runtime.h>

#include "../tasks/harness.hpp"

namespace ka {

inline void cuda_check(cudaError_t status, const char* what) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(status));
  std::exit(4);
}

inline float* to_device(const std::vector<float>& host) {
  float* device = nullptr;
  cuda_check(cudaMalloc(&device, host.size() * sizeof(float)), "cudaMalloc");
  cuda_check(cudaMemcpy(device, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice),
             "copy to device");
  return device;
}

// Time `launch`, copy `device_out` back, and report and dump the result.
template <typename F>
inline void run_and_report(const Args& args, F launch, const float* device_out,
                           std::vector<float>& host_out) {
  auto timed = [&]() -> double {
    launch();
    cuda_check(cudaDeviceSynchronize(), "kernel");
    return 0.0;
  };
  BenchResult result = time_kernel(timed, args.warmup, args.reps);
  cuda_check(cudaMemcpy(host_out.data(), device_out, host_out.size() * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "copy from device");
  result.checksum = host_out.empty() ? 0.0 : static_cast<double>(host_out[0]);
  emit_result(result);
  dump_output(args, "out.bin", host_out.data(), host_out.size());
}

}  // namespace ka
