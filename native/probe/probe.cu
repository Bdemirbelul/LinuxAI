// Minimal on-device check. Prints the GPU identity, confirms the binary
// was built for the architecture nvcc selected, and adds one to a buffer.

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CHECK(call)                                                                 \
    do {                                                                            \
        cudaError_t status_ = (call);                                               \
        if (status_ != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status_)); \
            return 1;                                                               \
        }                                                                           \
    } while (0)

__device__ int compiled_architecture() {
#if defined(__CUDA_ARCH__)
    return __CUDA_ARCH__;
#else
    return 0;
#endif
}

__global__ void identify_and_increment(int* values, int n, int* compiled_arch) {
    int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index == 0) {
        *compiled_arch = compiled_architecture();
    }
    if (index < n) {
        values[index] += 1;
    }
}

int main() {
    int device_count = 0;
    CHECK(cudaGetDeviceCount(&device_count));
    if (device_count < 1) {
        std::fprintf(stderr, "No CUDA device is visible.\n");
        return 1;
    }

    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    CHECK(cudaSetDevice(0));

    const unsigned long long vram_bytes = static_cast<unsigned long long>(prop.totalGlobalMem);
    std::printf("device_name=%s\n", prop.name);
    std::printf("compute_capability=%d.%d\n", prop.major, prop.minor);
    std::printf("vram_bytes=%llu\n", vram_bytes);
    std::printf("vram_mib=%.2f\n", static_cast<double>(vram_bytes) / (1024.0 * 1024.0));
    std::printf("multiprocessors=%d\n", prop.multiProcessorCount);

    if (prop.major != 12 || prop.minor != 0) {
        std::fprintf(
            stderr,
            "This probe binary is for sm_120. The visible device is %d.%d.\n",
            prop.major,
            prop.minor);
        return 2;
    }

    constexpr int n = 256;
    int host[n];
    for (int i = 0; i < n; ++i) {
        host[i] = i;
    }

    int* device_values = nullptr;
    int* device_arch = nullptr;
    CHECK(cudaMalloc(&device_values, sizeof(host)));
    CHECK(cudaMalloc(&device_arch, sizeof(int)));
    CHECK(cudaMemcpy(device_values, host, sizeof(host), cudaMemcpyHostToDevice));

    identify_and_increment<<<1, n>>>(device_values, n, device_arch);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    int compiled_arch = 0;
    CHECK(cudaMemcpy(host, device_values, sizeof(host), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&compiled_arch, device_arch, sizeof(compiled_arch), cudaMemcpyDeviceToHost));
    std::printf("compiled_cuda_arch=%d\n", compiled_arch);

    if (compiled_arch != (prop.major * 100 + prop.minor)) {
        std::fprintf(
            stderr,
            "Compiled architecture %d does not match device %d.%d.\n",
            compiled_arch,
            prop.major,
            prop.minor);
        return 3;
    }

    for (int i = 0; i < n; ++i) {
        if (host[i] != i + 1) {
            std::fprintf(stderr, "Kernel result mismatch at %d: got %d\n", i, host[i]);
            return 4;
        }
    }

    cudaFree(device_values);
    cudaFree(device_arch);
    std::printf("kernel=identify_and_increment\n");
    std::printf("kernel_result=ok\n");
    return 0;
}
