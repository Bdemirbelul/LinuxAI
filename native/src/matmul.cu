// Tiled GEMM for the Transformer matmul sites.
//
// Each thread writes one output element. A 16x16 thread block stages tiles of
// A and B in shared memory and accumulates in fp32, including for fp16 and
// bf16 inputs. The host compiler check is nvcc's own; this file does not
// request an unsupported-compiler override.

#include "linuxai_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <type_traits>

constexpr int kTile = 16;

struct Layout {
    int rank;
    int batch_bias;
    int M;
    int N;
    int K;
    int sizes[LINUXAI_MAX_BATCH_RANK];
    long long divisors[LINUXAI_MAX_BATCH_RANK];
    long long a_batch[LINUXAI_MAX_BATCH_RANK];
    long long b_batch[LINUXAI_MAX_BATCH_RANK];
    long long c_batch[LINUXAI_MAX_BATCH_RANK];
    long long a_row;
    long long a_col;
    long long b_row;
    long long b_col;
    long long c_row;
    long long c_col;
};

static int fail(char* error, int error_len, const char* message) {
    if (error != nullptr && error_len > 0) {
        std::snprintf(error, static_cast<size_t>(error_len), "%s", message);
    }
    return 1;
}

__device__ long long batch_offset(int batch_index, int rank, const long long* divisors, const long long* strides) {
    long long offset = 0;
    long long rest = batch_index;
    for (int dim = 0; dim < rank; ++dim) {
        long long index = rest / divisors[dim];
        rest -= index * divisors[dim];
        offset += index * strides[dim];
    }
    return offset;
}

template <typename T>
__device__ float to_accumulator(T value) {
    if constexpr (std::is_same_v<T, float>) {
        return value;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __half2float(value);
    } else {
        return __bfloat162float(value);
    }
}

template <typename T>
__device__ T from_accumulator(float value) {
    if constexpr (std::is_same_v<T, float>) {
        return value;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __float2half(value);
    } else {
        return __float2bfloat16(value);
    }
}

template <typename T>
__global__ void tiled_matmul(const T* a, const T* b, T* c, Layout layout) {
    __shared__ float tile_a[kTile][kTile];
    __shared__ float tile_b[kTile][kTile];

    const int row = static_cast<int>(blockIdx.y) * kTile + static_cast<int>(threadIdx.y);
    const int col = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);
    const int batch_index = static_cast<int>(blockIdx.z) + layout.batch_bias;
    const long long a_base = batch_offset(batch_index, layout.rank, layout.divisors, layout.a_batch);
    const long long b_base = batch_offset(batch_index, layout.rank, layout.divisors, layout.b_batch);
    const long long c_base = batch_offset(batch_index, layout.rank, layout.divisors, layout.c_batch);

    float acc = 0.f;
    const int tiles = (layout.K + kTile - 1) / kTile;
    for (int tile = 0; tile < tiles; ++tile) {
        const int a_col = tile * kTile + static_cast<int>(threadIdx.x);
        const int b_row = tile * kTile + static_cast<int>(threadIdx.y);
        float a_value = 0.f;
        float b_value = 0.f;
        if (row < layout.M && a_col < layout.K) {
            a_value = to_accumulator(a[a_base + static_cast<long long>(row) * layout.a_row + static_cast<long long>(a_col) * layout.a_col]);
        }
        if (b_row < layout.K && col < layout.N) {
            b_value = to_accumulator(b[b_base + static_cast<long long>(b_row) * layout.b_row + static_cast<long long>(col) * layout.b_col]);
        }
        tile_a[threadIdx.y][threadIdx.x] = a_value;
        tile_b[threadIdx.y][threadIdx.x] = b_value;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTile; ++k) {
            acc = fmaf(tile_a[threadIdx.y][k], tile_b[k][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < layout.M && col < layout.N) {
        c[c_base + static_cast<long long>(row) * layout.c_row + static_cast<long long>(col) * layout.c_col] = from_accumulator<T>(acc);
    }
}

template <typename T>
static int launch_tiled(const void* a, const void* b, void* c, const Layout& layout, long long batch_count, cudaStream_t stream, char* error, int error_len) {
    const dim3 block(kTile, kTile, 1);
    constexpr int z_limit = 65535;
    for (long long start = 0; start < batch_count; start += z_limit) {
        Layout chunk = layout;
        chunk.batch_bias = static_cast<int>(start);
        const int z = static_cast<int>(std::min<long long>(z_limit, batch_count - start));
        const dim3 grid((layout.N + kTile - 1) / kTile, (layout.M + kTile - 1) / kTile, z);
        tiled_matmul<T><<<grid, block, 0, stream>>>(
            static_cast<const T*>(a),
            static_cast<const T*>(b),
            static_cast<T*>(c),
            chunk);
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess) {
            char message[256];
            std::snprintf(message, sizeof(message), "matmul launch failed: %s", cudaGetErrorString(status));
            return fail(error, error_len, message);
        }
    }
    return 0;
}

extern "C" int linuxai_kernel_abi(void) { return 3; }

extern "C" int linuxai_matmul(
    const void* a,
    const void* b,
    void* c,
    int dtype,
    int device_index,
    int batch_rank,
    const int32_t* batch_sizes,
    const int64_t* a_batch_strides,
    const int64_t* b_batch_strides,
    const int64_t* c_batch_strides,
    int M,
    int N,
    int K,
    int64_t a_row_stride,
    int64_t a_col_stride,
    int64_t b_row_stride,
    int64_t b_col_stride,
    int64_t c_row_stride,
    int64_t c_col_stride,
    uint64_t stream,
    char* error,
    int error_len) {
    if (M < 0 || N < 0 || K < 0) {
        return fail(error, error_len, "matmul dimensions must be non-negative");
    }
    if (batch_rank < 0 || batch_rank > LINUXAI_MAX_BATCH_RANK) {
        return fail(error, error_len, "matmul batch rank is outside the supported range");
    }
    if (batch_rank > 0 && (batch_sizes == nullptr || a_batch_strides == nullptr || b_batch_strides == nullptr || c_batch_strides == nullptr)) {
        return fail(error, error_len, "matmul batch layout is missing");
    }
    if (dtype != LINUXAI_DTYPE_F32 && dtype != LINUXAI_DTYPE_F16 && dtype != LINUXAI_DTYPE_BF16) {
        return fail(error, error_len, "matmul dtype must be float32, float16, or bfloat16");
    }

    int device_count = 0;
    const cudaError_t count_status = cudaGetDeviceCount(&device_count);
    if (count_status != cudaSuccess) {
        return fail(error, error_len, cudaGetErrorString(count_status));
    }
    if (device_index < 0 || device_index >= device_count) {
        return fail(error, error_len, "matmul device index is not visible");
    }
    const cudaError_t device_status = cudaSetDevice(device_index);
    if (device_status != cudaSuccess) {
        return fail(error, error_len, cudaGetErrorString(device_status));
    }

    cudaDeviceProp prop{};
    const cudaError_t prop_status = cudaGetDeviceProperties(&prop, device_index);
    if (prop_status != cudaSuccess) {
        return fail(error, error_len, cudaGetErrorString(prop_status));
    }
    if (prop.major != 12 || prop.minor != 0) {
        char message[256];
        std::snprintf(
            message,
            sizeof(message),
            "matmul binary is sm_120, but device %d is %s with compute capability %d.%d",
            device_index,
            prop.name,
            prop.major,
            prop.minor);
        return fail(error, error_len, message);
    }

    Layout layout{};
    layout.rank = batch_rank;
    layout.M = M;
    layout.N = N;
    layout.K = K;
    layout.a_row = a_row_stride;
    layout.a_col = a_col_stride;
    layout.b_row = b_row_stride;
    layout.b_col = b_col_stride;
    layout.c_row = c_row_stride;
    layout.c_col = c_col_stride;

    long long batch_count = 1;
    for (int dim = batch_rank - 1; dim >= 0; --dim) {
        const int size = batch_sizes[dim];
        if (size <= 0) {
            return fail(error, error_len, "matmul batch sizes must be positive");
        }
        layout.sizes[dim] = size;
        layout.divisors[dim] = batch_count;
        layout.a_batch[dim] = a_batch_strides[dim];
        layout.b_batch[dim] = b_batch_strides[dim];
        layout.c_batch[dim] = c_batch_strides[dim];
        if (batch_count > (1LL << 62) / size) {
            return fail(error, error_len, "matmul batch is too large");
        }
        batch_count *= size;
    }

    if (M == 0 || N == 0 || batch_count == 0) {
        return 0;
    }
    if (a == nullptr || b == nullptr || c == nullptr) {
        return fail(error, error_len, "matmul received a null tensor");
    }
    if (batch_count > 0x7fffffffLL) {
        return fail(error, error_len, "matmul batch is too large");
    }

    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (dtype == LINUXAI_DTYPE_F32) {
        return launch_tiled<float>(a, b, c, layout, batch_count, cuda_stream, error, error_len);
    }
    if (dtype == LINUXAI_DTYPE_F16) {
        return launch_tiled<__half>(a, b, c, layout, batch_count, cuda_stream, error, error_len);
    }
    return launch_tiled<__nv_bfloat16>(a, b, c, layout, batch_count, cuda_stream, error, error_len);
}
