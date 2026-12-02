// GEMM comparison for the architecture study. Prints one JSON object.
// Variants: sequential CPU, naive CUDA, tiled 8, tiled 16, tiled 32, and cuBLAS.
// active_blocks_per_sm is cudaOccupancyMaxActiveBlocksPerMultiprocessor, an estimate.

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK(call)                                                                 \
    do {                                                                            \
        cudaError_t status_ = (call);                                               \
        if (status_ != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(status_)); \
            return 1;                                                               \
        }                                                                           \
    } while (0)

__global__ void naive_gemm(const float* a, const float* b, float* c, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= n) {
        return;
    }
    float acc = 0.f;
    for (int k = 0; k < n; ++k) {
        acc += a[row * n + k] * b[k * n + col];
    }
    c[row * n + col] = acc;
}

template <int TILE>
__global__ void tiled_gemm(const float* a, const float* b, float* c, int n) {
    __shared__ float tile_a[TILE][TILE];
    __shared__ float tile_b[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.f;
    int tiles = (n + TILE - 1) / TILE;
    for (int tile = 0; tile < tiles; ++tile) {
        int a_col = tile * TILE + threadIdx.x;
        int b_row = tile * TILE + threadIdx.y;
        tile_a[threadIdx.y][threadIdx.x] = (row < n && a_col < n) ? a[row * n + a_col] : 0.f;
        tile_b[threadIdx.y][threadIdx.x] = (b_row < n && col < n) ? b[b_row * n + col] : 0.f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k) {
            acc += tile_a[threadIdx.y][k] * tile_b[k][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < n && col < n) {
        c[row * n + col] = acc;
    }
}

template <int TILE>
__global__ void tiled_rect(const float* a, const float* b, float* c, int m, int n, int k) {
    __shared__ float tile_a[TILE][TILE];
    __shared__ float tile_b[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.f;
    int tiles = (k + TILE - 1) / TILE;
    for (int tile = 0; tile < tiles; ++tile) {
        int a_col = tile * TILE + threadIdx.x;
        int b_row = tile * TILE + threadIdx.y;
        tile_a[threadIdx.y][threadIdx.x] = (row < m && a_col < k) ? a[row * k + a_col] : 0.f;
        tile_b[threadIdx.y][threadIdx.x] = (b_row < k && col < n) ? b[b_row * n + col] : 0.f;
        __syncthreads();
        for (int inner = 0; inner < TILE; ++inner) {
            acc += tile_a[threadIdx.y][inner] * tile_b[inner][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        c[row * n + col] = acc;
    }
}

void cpu_gemm(const std::vector<float>& a, const std::vector<float>& b, std::vector<float>& c, int n) {
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            float acc = 0.f;
            for (int k = 0; k < n; ++k) {
                acc += a[row * n + k] * b[k * n + col];
            }
            c[row * n + col] = acc;
        }
    }
}

float max_abs(const std::vector<float>& got, const std::vector<float>& ref) {
    float peak = 0.f;
    for (size_t i = 0; i < got.size(); ++i) {
        peak = std::max(peak, std::fabs(got[i] - ref[i]));
    }
    return peak;
}

struct LaunchStats {
    float mean;
    float median;
    float stdev;
};

template <typename Launch>
LaunchStats time_each(Launch launch, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        launch();
    }
    cudaDeviceSynchronize();
    std::vector<float> samples(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start);
        launch();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&samples[static_cast<size_t>(i)], start, stop);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
    float sum = 0.f;
    for (float value : samples) {
        sum += value;
    }
    float mean = sum / static_cast<float>(iters);
    std::vector<float> ordered = samples;
    std::sort(ordered.begin(), ordered.end());
    float median = ordered[static_cast<size_t>(iters / 2)];
    float variance = 0.f;
    for (float value : samples) {
        float delta = value - mean;
        variance += delta * delta;
    }
    return LaunchStats{mean, median, std::sqrt(variance / static_cast<float>(iters))};
}

template <typename Launch>
float time_cuda(Launch launch, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        launch();
    }
    cudaDeviceSynchronize();
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) {
        launch();
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / static_cast<float>(iters);
}

int main() {
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 0) {
        std::fprintf(stderr, "gemm bench expected compute capability 12.0\n");
        return 2;
    }
    std::printf("{\n  \"device\": \"%s\",\n  \"compute_capability\": \"%d.%d\",\n  \"results\": [\n", prop.name, prop.major, prop.minor);
    const int sizes[] = {128, 256, 512, 1024};
    bool first = true;
    for (int n : sizes) {
        std::vector<float> host_a(n * n), host_b(n * n), cpu(n * n), gpu(n * n);
        for (int i = 0; i < n * n; ++i) {
            host_a[i] = std::sin(0.01f * i);
            host_b[i] = std::cos(0.013f * i);
        }
        auto cpu_start = std::chrono::steady_clock::now();
        cpu_gemm(host_a, host_b, cpu, n);
        double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpu_start).count();

        float *a = nullptr, *b = nullptr, *c = nullptr;
        CHECK(cudaMalloc(&a, host_a.size() * sizeof(float)));
        CHECK(cudaMalloc(&b, host_b.size() * sizeof(float)));
        CHECK(cudaMalloc(&c, host_a.size() * sizeof(float)));
        CHECK(cudaMemcpy(a, host_a.data(), host_a.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(b, host_b.data(), host_b.size() * sizeof(float), cudaMemcpyHostToDevice));

        dim3 naive_block(16, 16);
        dim3 naive_grid((n + 15) / 16, (n + 15) / 16);
        auto launch_naive = [&]() { naive_gemm<<<naive_grid, naive_block>>>(a, b, c, n); };
        float naive_ms = time_cuda(launch_naive, 2, 5);
        CHECK(cudaMemcpy(gpu.data(), c, gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float naive_err = max_abs(gpu, cpu);

        auto launch_8 = [&]() {
            dim3 block(8, 8);
            dim3 grid((n + 7) / 8, (n + 7) / 8);
            tiled_gemm<8><<<grid, block>>>(a, b, c, n);
        };
        float tile8_ms = time_cuda(launch_8, 3, 10);
        CHECK(cudaMemcpy(gpu.data(), c, gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float tile8_err = max_abs(gpu, cpu);
        int occ8 = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ8, tiled_gemm<8>, 64, 0);

        auto launch_16 = [&]() {
            dim3 block(16, 16);
            dim3 grid((n + 15) / 16, (n + 15) / 16);
            tiled_gemm<16><<<grid, block>>>(a, b, c, n);
        };
        float tile16_ms = time_cuda(launch_16, 3, 10);
        CHECK(cudaMemcpy(gpu.data(), c, gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float tile16_err = max_abs(gpu, cpu);
        int occ16 = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ16, tiled_gemm<16>, 256, 0);

        auto launch_32 = [&]() {
            dim3 block(32, 32);
            dim3 grid((n + 31) / 32, (n + 31) / 32);
            tiled_gemm<32><<<grid, block>>>(a, b, c, n);
        };
        float tile32_ms = time_cuda(launch_32, 3, 10);
        CHECK(cudaMemcpy(gpu.data(), c, gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float tile32_err = max_abs(gpu, cpu);
        int occ32 = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ32, tiled_gemm<32>, 1024, 0);

        cublasHandle_t handle;
        cublasCreate(&handle);
        float alpha = 1.f, beta = 0.f;
        auto launch_cublas = [&]() {
            cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, b, n, a, n, &beta, c, n);
        };
        float cublas_ms = time_cuda(launch_cublas, 3, 10);
        LaunchStats tile16_each = time_each(launch_16, 3, 10);
        LaunchStats cublas_each = time_each(launch_cublas, 3, 10);
        CHECK(cudaMemcpy(gpu.data(), c, gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float cublas_err = max_abs(gpu, cpu);
        cublasDestroy(handle);

        double flops = 2.0 * static_cast<double>(n) * n * n;
        auto gflops = [&](float ms) { return flops / (static_cast<double>(ms) * 1e6); };
        double bytes = 4.0 * (2.0 * n * n + static_cast<double>(n) * n);
        if (!first) {
            std::printf(",\n");
        }
        first = false;
        std::printf(
            "    {\"n\": %d, \"cpu_ms\": %.4f, \"cpu_gflops\": %.3f, \"naive_ms\": %.4f, \"naive_gflops\": %.3f, "
            "\"naive_max_abs\": %.3e, \"tile8_ms\": %.4f, \"tile8_gflops\": %.3f, \"tile8_max_abs\": %.3e, "
            "\"tile8_active_blocks_per_sm\": %d, \"tile16_ms\": %.4f, \"tile16_gflops\": %.3f, \"tile16_max_abs\": %.3e, "
            "\"tile16_active_blocks_per_sm\": %d, \"tile16_launch_median_ms\": %.4f, \"tile16_launch_stdev_ms\": %.4f, "
            "\"tile32_ms\": %.4f, \"tile32_gflops\": %.3f, \"tile32_max_abs\": %.3e, "
            "\"tile32_active_blocks_per_sm\": %d, \"cublas_ms\": %.4f, \"cublas_gflops\": %.3f, \"cublas_max_abs\": %.3e, "
            "\"cublas_launch_median_ms\": %.4f, \"cublas_launch_stdev_ms\": %.4f, "
            "\"naive_to_tile16_speedup\": %.3f, \"cpu_to_tile16_speedup\": %.3f, \"arithmetic_intensity_flops_per_byte\": %.3f}",
            n, cpu_ms, gflops(static_cast<float>(cpu_ms)), naive_ms, gflops(naive_ms), naive_err, tile8_ms, gflops(tile8_ms),
            tile8_err, occ8, tile16_ms, gflops(tile16_ms),
            tile16_err, occ16, tile16_each.median, tile16_each.stdev, tile32_ms, gflops(tile32_ms), tile32_err, occ32, cublas_ms,
            gflops(cublas_ms), cublas_err, cublas_each.median, cublas_each.stdev,
            naive_ms / tile16_ms, cpu_ms / tile16_ms, flops / bytes);
        cudaFree(a);
        cudaFree(b);
        cudaFree(c);
    }
    std::printf("\n  ],\n  \"rectangular\": [\n");
    struct Shape {
        int m;
        int n;
        int k;
    };
    const Shape shapes[] = {{1024, 256, 256}, {2048, 64, 64}, {512, 128, 512}};
    bool first_shape = true;
    for (Shape shape : shapes) {
        int m = shape.m;
        int n = shape.n;
        int k = shape.k;
        std::vector<float> host_a(static_cast<size_t>(m) * k), host_b(static_cast<size_t>(k) * n);
        std::vector<float> cpu(static_cast<size_t>(m) * n), gpu(cpu.size());
        for (size_t i = 0; i < host_a.size(); ++i) {
            host_a[i] = std::sin(0.01f * static_cast<float>(i));
        }
        for (size_t i = 0; i < host_b.size(); ++i) {
            host_b[i] = std::cos(0.01f * static_cast<float>(i));
        }
        for (int row = 0; row < m; ++row) {
            for (int col = 0; col < n; ++col) {
                float acc = 0.f;
                for (int inner = 0; inner < k; ++inner) {
                    acc += host_a[static_cast<size_t>(row) * k + inner] * host_b[static_cast<size_t>(inner) * n + col];
                }
                cpu[static_cast<size_t>(row) * n + col] = acc;
            }
        }
        float *a = nullptr, *b = nullptr, *c = nullptr;
        CHECK(cudaMalloc(&a, host_a.size() * sizeof(float)));
        CHECK(cudaMalloc(&b, host_b.size() * sizeof(float)));
        CHECK(cudaMalloc(&c, cpu.size() * sizeof(float)));
        CHECK(cudaMemcpy(a, host_a.data(), host_a.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(b, host_b.data(), host_b.size() * sizeof(float), cudaMemcpyHostToDevice));
        auto launch_rect = [&]() {
            dim3 block(16, 16);
            dim3 grid((n + 15) / 16, (m + 15) / 16);
            tiled_rect<16><<<grid, block>>>(a, b, c, m, n, k);
        };
        float tile16_ms = time_cuda(launch_rect, 3, 10);
        CHECK(cudaMemcpy(gpu.data(), c, gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float tile16_err = max_abs(gpu, cpu);
        cublasHandle_t handle;
        cublasCreate(&handle);
        float alpha = 1.f, beta = 0.f;
        auto launch_cublas = [&]() {
            cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, b, n, a, k, &beta, c, n);
        };
        float cublas_ms = time_cuda(launch_cublas, 3, 10);
        CHECK(cudaMemcpy(gpu.data(), c, gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float cublas_err = max_abs(gpu, cpu);
        cublasDestroy(handle);
        if (!first_shape) {
            std::printf(",\n");
        }
        first_shape = false;
        std::printf(
            "    {\"m\": %d, \"n\": %d, \"k\": %d, \"tile16_ms\": %.4f, \"tile16_max_abs\": %.3e, "
            "\"cublas_ms\": %.4f, \"cublas_max_abs\": %.3e}",
            m, n, k, tile16_ms, tile16_err, cublas_ms, cublas_err);
        cudaFree(a);
        cudaFree(b);
        cudaFree(c);
    }
    std::printf("\n  ]\n}\n");
    return 0;
}
