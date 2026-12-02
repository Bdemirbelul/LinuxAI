// Elementwise ops, reductions, softmax, layer norm, GELU, embedding,
// masked cross-entropy, and AdamW. Accumulation is fp32. The host-compiler
// check stays enabled; this file does not request an override.

#include "linuxai_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdio>
#include <type_traits>

namespace {

constexpr int kThreads = 256;

int fail(char* error, int error_len, const char* message) {
    if (error != nullptr && error_len > 0) {
        std::snprintf(error, static_cast<size_t>(error_len), "%s", message);
    }
    return 1;
}

int prepare_device(int device_index, cudaStream_t stream, char* error, int error_len) {
    (void)stream;
    int device_count = 0;
    cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess) {
        return fail(error, error_len, cudaGetErrorString(status));
    }
    if (device_index < 0 || device_index >= device_count) {
        return fail(error, error_len, "kernel device index is not visible");
    }
    status = cudaSetDevice(device_index);
    if (status != cudaSuccess) {
        return fail(error, error_len, cudaGetErrorString(status));
    }
    cudaDeviceProp prop{};
    status = cudaGetDeviceProperties(&prop, device_index);
    if (status != cudaSuccess) {
        return fail(error, error_len, cudaGetErrorString(status));
    }
    if (prop.major != 12 || prop.minor != 0) {
        char message[256];
        std::snprintf(
            message,
            sizeof(message),
            "kernel binary is sm_120, but device %d is %s with compute capability %d.%d",
            device_index,
            prop.name,
            prop.major,
            prop.minor);
        return fail(error, error_len, message);
    }
    return 0;
}

int check_launch(char* error, int error_len, const char* what) {
    cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess) {
        return 0;
    }
    char message[256];
    std::snprintf(message, sizeof(message), "%s failed: %s", what, cudaGetErrorString(status));
    return fail(error, error_len, message);
}

template <typename T>
__device__ float load_as_float(T value) {
    if constexpr (std::is_same_v<T, float>) {
        return value;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __half2float(value);
    } else {
        return __bfloat162float(value);
    }
}

template <typename T>
__device__ T store_from_float(float value) {
    if constexpr (std::is_same_v<T, float>) {
        return value;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __float2half(value);
    } else {
        return __float2bfloat16(value);
    }
}

__device__ float gelu_forward(float x) {
    const float inv_sqrt2 = 0.7071067811865476f;
    return 0.5f * x * (1.f + erff(x * inv_sqrt2));
}

__device__ float gelu_gradient(float x) {
    const float inv_sqrt2 = 0.7071067811865476f;
    const float sqrt_2_over_pi = 0.7978845608028654f;
    float cdf = 0.5f * (1.f + erff(x * inv_sqrt2));
    float pdf = expf(-0.5f * x * x);
    return cdf + 0.5f * x * sqrt_2_over_pi * pdf;
}

__device__ float block_reduce_sum(float value) {
    __shared__ float shared[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    if (lane == 0) {
        shared[warp] = value;
    }
    __syncthreads();
    int warps = (blockDim.x + 31) >> 5;
    value = (threadIdx.x < warps) ? shared[lane] : 0.f;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffff, value, offset);
        }
        if (lane == 0) {
            shared[0] = value;
        }
    }
    __syncthreads();
    return shared[0];
}

__device__ float block_reduce_max(float value) {
    __shared__ float shared[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
    }
    if (lane == 0) {
        shared[warp] = value;
    }
    __syncthreads();
    int warps = (blockDim.x + 31) >> 5;
    value = (threadIdx.x < warps) ? shared[lane] : -CUDART_INF_F;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
        }
        if (lane == 0) {
            shared[0] = value;
        }
    }
    __syncthreads();
    return shared[0];
}

int grid_for(int64_t n) {
    int64_t blocks = (n + kThreads - 1) / kThreads;
    if (blocks < 1) {
        blocks = 1;
    }
    if (blocks > 2048) {
        blocks = 2048;
    }
    return static_cast<int>(blocks);
}

template <typename T>
__global__ void add_kernel(const T* a, const T* b, T* y, int64_t n) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        y[index] = store_from_float<T>(load_as_float(a[index]) + load_as_float(b[index]));
    }
}

template <typename T>
__global__ void add_inplace_kernel(T* destination, const T* source, int64_t n) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        destination[index] = store_from_float<T>(load_as_float(destination[index]) + load_as_float(source[index]));
    }
}

struct Stride8 {
    int rank;
    int64_t sizes[8];
    int64_t stride_a[8];
    int64_t stride_b[8];
    int64_t stride_y[8];
    int64_t numel;
};

__device__ int64_t strided_offset(int64_t index, int rank, const int64_t* sizes, const int64_t* strides) {
    int64_t offset = 0;
    for (int dim = rank - 1; dim >= 0; --dim) {
        int64_t coord = index % sizes[dim];
        index /= sizes[dim];
        offset += coord * strides[dim];
    }
    return offset;
}

__global__ void add_strided_kernel(const float* a, const float* b, float* y, Stride8 layout) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < layout.numel;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        int64_t a_index = strided_offset(index, layout.rank, layout.sizes, layout.stride_a);
        int64_t b_index = strided_offset(index, layout.rank, layout.sizes, layout.stride_b);
        int64_t y_index = strided_offset(index, layout.rank, layout.sizes, layout.stride_y);
        y[y_index] = a[a_index] + b[b_index];
    }
}

template <typename In, typename Out>
__global__ void cast_kernel(const In* x, Out* y, int64_t n) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        y[index] = store_from_float<Out>(load_as_float(x[index]));
    }
}

template <typename T>
__global__ void scale_kernel(const T* x, T* y, int64_t n, float scalar) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        y[index] = store_from_float<T>(load_as_float(x[index]) * scalar);
    }
}

template <typename T>
__global__ void scale_inplace_kernel(T* x, int64_t n, float scalar) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        x[index] = store_from_float<T>(load_as_float(x[index]) * scalar);
    }
}

template <typename T>
__global__ void masked_fill_kernel(const T* x, const uint8_t* keep, T* y, int64_t n, float fill) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        y[index] = keep[index] ? x[index] : store_from_float<T>(fill);
    }
}

template <typename T>
__global__ void gelu_kernel(const T* x, T* y, int64_t n) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        y[index] = store_from_float<T>(gelu_forward(load_as_float(x[index])));
    }
}

template <typename T>
__global__ void gelu_backward_kernel(const T* x, const T* grad, T* grad_x, int64_t n) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        float slope = gelu_gradient(load_as_float(x[index]));
        grad_x[index] = store_from_float<T>(slope * load_as_float(grad[index]));
    }
}

template <typename T>
__global__ void softmax_kernel(const T* x, T* y, int64_t cols) {
    const T* row_x = x + static_cast<int64_t>(blockIdx.x) * cols;
    T* row_y = y + static_cast<int64_t>(blockIdx.x) * cols;
    float maximum = -CUDART_INF_F;
    for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
        maximum = fmaxf(maximum, load_as_float(row_x[col]));
    }
    maximum = block_reduce_max(maximum);
    float sum = 0.f;
    for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
        sum += expf(load_as_float(row_x[col]) - maximum);
    }
    sum = block_reduce_sum(sum);
    float inv = 1.f / sum;
    for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
        row_y[col] = store_from_float<T>(expf(load_as_float(row_x[col]) - maximum) * inv);
    }
}

template <typename T>
__global__ void softmax_backward_kernel(const T* probs, const T* grad, T* grad_x, int64_t cols) {
    const T* row_p = probs + static_cast<int64_t>(blockIdx.x) * cols;
    const T* row_g = grad + static_cast<int64_t>(blockIdx.x) * cols;
    T* row_dx = grad_x + static_cast<int64_t>(blockIdx.x) * cols;
    float dot = 0.f;
    for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
        dot += load_as_float(row_p[col]) * load_as_float(row_g[col]);
    }
    dot = block_reduce_sum(dot);
    for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
        float probability = load_as_float(row_p[col]);
        row_dx[col] = store_from_float<T>(probability * (load_as_float(row_g[col]) - dot));
    }
}

__global__ void layernorm_forward_kernel(
    const float* x, const float* weight, const float* bias, float* y, float* mean, float* rstd, int64_t cols, float eps) {
    const float* row_x = x + static_cast<int64_t>(blockIdx.x) * cols;
    float* row_y = y + static_cast<int64_t>(blockIdx.x) * cols;
    float sum = 0.f;
    for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
        sum += row_x[col];
    }
    sum = block_reduce_sum(sum);
    float mu = sum / static_cast<float>(cols);
    float var = 0.f;
    for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
        float delta = row_x[col] - mu;
        var += delta * delta;
    }
    var = block_reduce_sum(var);
    float inv_std = rsqrtf(var / static_cast<float>(cols) + eps);
    if (threadIdx.x == 0) {
        mean[blockIdx.x] = mu;
        rstd[blockIdx.x] = inv_std;
    }
    for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
        float normalized = (row_x[col] - mu) * inv_std;
        row_y[col] = normalized * weight[col] + bias[col];
    }
}

__global__ void layernorm_backward_dx_kernel(
    const float* grad, const float* x, const float* weight, const float* mean, const float* rstd, float* grad_x, int64_t cols) {
    const int64_t row = blockIdx.x;
    const float* row_g = grad + row * cols;
    const float* row_x = x + row * cols;
    float* row_dx = grad_x + row * cols;
    float mu = mean[row];
    float inv_std = rstd[row];
    float sum_dy = 0.f;
    float sum_dy_xhat = 0.f;
    for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
        float xhat = (row_x[col] - mu) * inv_std;
        float dy_hat = row_g[col] * weight[col];
        sum_dy += dy_hat;
        sum_dy_xhat += dy_hat * xhat;
    }
    sum_dy = block_reduce_sum(sum_dy);
    sum_dy_xhat = block_reduce_sum(sum_dy_xhat);
    float inv_cols = 1.f / static_cast<float>(cols);
    for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
        float xhat = (row_x[col] - mu) * inv_std;
        float dy_hat = row_g[col] * weight[col];
        row_dx[col] = inv_std * (dy_hat - sum_dy * inv_cols - xhat * sum_dy_xhat * inv_cols);
    }
}

__global__ void layernorm_backward_dw_kernel(
    const float* grad, const float* x, const float* mean, const float* rstd, float* grad_weight, float* grad_bias, int64_t rows, int64_t cols) {
    int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= cols) {
        return;
    }
    float weight_grad = 0.f;
    float bias_grad = 0.f;
    for (int64_t row = 0; row < rows; ++row) {
        float xhat = (x[row * cols + col] - mean[row]) * rstd[row];
        float dy = grad[row * cols + col];
        weight_grad += dy * xhat;
        bias_grad += dy;
    }
    grad_weight[col] = weight_grad;
    grad_bias[col] = bias_grad;
}

__global__ void embedding_forward_kernel(
    const int64_t* ids, const float* weight, float* out, int64_t width, int padding_idx) {
    int64_t token = blockIdx.x;
    int64_t id = ids[token];
    for (int64_t col = threadIdx.x; col < width; col += blockDim.x) {
        out[token * width + col] = (id == padding_idx) ? 0.f : weight[id * width + col];
    }
}

__global__ void embedding_backward_kernel(
    const int64_t* ids, const float* grad, float* grad_weight, int64_t width, int padding_idx) {
    int64_t token = blockIdx.x;
    int64_t id = ids[token];
    if (id == padding_idx) {
        return;
    }
    for (int64_t col = threadIdx.x; col < width; col += blockDim.x) {
        atomicAdd(grad_weight + id * width + col, grad[token * width + col]);
    }
}

__global__ void cross_entropy_rows_kernel(
    const float* logits, const int64_t* target, float* loss_sum, int* valid, int64_t cols, int ignore_index) {
    const int64_t row = blockIdx.x;
    int64_t label = target[row];
    bool active = label != static_cast<int64_t>(ignore_index);
    const float* row_logits = logits + row * cols;
    float maximum = -CUDART_INF_F;
    if (active) {
        for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
            maximum = fmaxf(maximum, row_logits[col]);
        }
    }
    maximum = block_reduce_max(maximum);
    float sum = 0.f;
    if (active) {
        for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
            sum += expf(row_logits[col] - maximum);
        }
    }
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0 && active) {
        float nll = (maximum + logf(sum)) - row_logits[label];
        atomicAdd(loss_sum, nll);
        atomicAdd(valid, 1);
    }
}

__global__ void cross_entropy_mean_kernel(const float* loss_sum, const int* valid, float* mean) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int count = *valid;
        *mean = count == 0 ? nanf("") : (*loss_sum / static_cast<float>(count));
    }
}

__global__ void cross_entropy_grad_kernel(
    const float* logits, const int64_t* target, float* grad, int* valid, int64_t cols, int ignore_index) {
    const int64_t row = blockIdx.x;
    int64_t label = target[row];
    bool active = label != static_cast<int64_t>(ignore_index);
    const float* row_logits = logits + row * cols;
    float* row_grad = grad + row * cols;
    if (!active) {
        for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
            row_grad[col] = 0.f;
        }
        return;
    }
    float maximum = -CUDART_INF_F;
    for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
        maximum = fmaxf(maximum, row_logits[col]);
    }
    maximum = block_reduce_max(maximum);
    float sum = 0.f;
    for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
        sum += expf(row_logits[col] - maximum);
    }
    sum = block_reduce_sum(sum);
    float inv = 1.f / sum;
    for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
        float probability = expf(row_logits[col] - maximum) * inv;
        float one_hot = (col == label) ? 1.f : 0.f;
        row_grad[col] = probability - one_hot;
    }
    if (threadIdx.x == 0) {
        atomicAdd(valid, 1);
    }
}

__global__ void scale_by_valid_kernel(float* grad, int64_t n, const int* valid, float grad_output) {
    float scale = 0.f;
    int count = *valid;
    if (count > 0) {
        scale = grad_output / static_cast<float>(count);
    }
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        grad[index] *= scale;
    }
}

__global__ void sum_squares_kernel(const float* x, int64_t n, float* out) {
    float acc = 0.f;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        float value = x[index];
        acc += value * value;
    }
    acc = block_reduce_sum(acc);
    if (threadIdx.x == 0) {
        atomicAdd(out, acc);
    }
}

__global__ void sum_columns_kernel(const float* x, float* out, int64_t rows, int64_t cols) {
    int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= cols) {
        return;
    }
    float acc = 0.f;
    for (int64_t row = 0; row < rows; ++row) {
        acc += x[row * cols + col];
    }
    out[col] = acc;
}

__global__ void adamw_kernel(
    float* param,
    const float* grad,
    float* exp_avg,
    float* exp_avg_sq,
    int64_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float bias_c1,
    float bias_c2) {
    int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= n) {
        return;
    }
    float gradient = grad[index];
    float value = param[index];
    value = value - lr * weight_decay * value;
    float moment = beta1 * exp_avg[index] + (1.f - beta1) * gradient;
    float second = beta2 * exp_avg_sq[index] + (1.f - beta2) * gradient * gradient;
    exp_avg[index] = moment;
    exp_avg_sq[index] = second;
    float denom = sqrtf(second / bias_c2) + eps;
    param[index] = value - (lr / bias_c1) * moment / denom;
}

template <typename T, typename Kernel>
int launch_element(Kernel kernel, int64_t n, cudaStream_t stream, char* error, int error_len, const char* what) {
    if (n == 0) {
        return 0;
    }
    kernel<<<grid_for(n), kThreads, 0, stream>>>();
    return check_launch(error, error_len, what);
}

template <typename T>
int launch_add(const void* a, const void* b, void* y, int64_t n, cudaStream_t stream, char* error, int error_len) {
    if (n == 0) {
        return 0;
    }
    add_kernel<T><<<grid_for(n), kThreads, 0, stream>>>(static_cast<const T*>(a), static_cast<const T*>(b), static_cast<T*>(y), n);
    return check_launch(error, error_len, "add");
}

template <typename T>
int launch_gelu(const void* x, void* y, int64_t n, cudaStream_t stream, char* error, int error_len) {
    if (n == 0) {
        return 0;
    }
    gelu_kernel<T><<<grid_for(n), kThreads, 0, stream>>>(static_cast<const T*>(x), static_cast<T*>(y), n);
    return check_launch(error, error_len, "gelu");
}

template <typename T>
__global__ void mul_kernel(const T* a, const T* b, T* y, int64_t n) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        y[index] = store_from_float<T>(load_as_float(a[index]) * load_as_float(b[index]));
    }
}

__global__ void fill_kernel(float* y, int64_t n, float value) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        y[index] = value;
    }
}

__global__ void store_neg_inf_kernel(float* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out = -CUDART_INF_F;
    }
}

__global__ void reduce_sum_kernel(const float* x, int64_t n, float* out) {
    float acc = 0.f;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        acc += x[index];
    }
    acc = block_reduce_sum(acc);
    if (threadIdx.x == 0) {
        atomicAdd(out, acc);
    }
}

__device__ void atomic_max_float(float* addr, float value) {
    int* bits = reinterpret_cast<int*>(addr);
    int old = *bits;
    while (true) {
        int assumed = old;
        float next = fmaxf(value, __int_as_float(assumed));
        old = atomicCAS(bits, assumed, __float_as_int(next));
        if (old == assumed) {
            return;
        }
    }
}

__global__ void reduce_max_kernel(const float* x, int64_t n, float* out) {
    float acc = -CUDART_INF_F;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        acc = fmaxf(acc, x[index]);
    }
    acc = block_reduce_max(acc);
    if (threadIdx.x == 0) {
        atomic_max_float(out, acc);
    }
}

__global__ void count_max_kernel(const float* x, const float* maximum, int* count, float* grad_x, int64_t n) {
    float peak = *maximum;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        int match = x[index] == peak;
        grad_x[index] = match ? 1.f : 0.f;
        if (match) {
            atomicAdd(count, 1);
        }
    }
}

__global__ void scale_max_grad_kernel(float* grad_x, const int* count, const float* grad_out, int64_t n) {
    int matches = *count;
    float scale = matches > 0 ? (*grad_out / static_cast<float>(matches)) : 0.f;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        grad_x[index] *= scale;
    }
}

__global__ void masked_softmax_kernel(const float* x, const uint8_t* keep, float* y, int64_t cols) {
    const int64_t row = blockIdx.x;
    const float* row_x = x + row * cols;
    const uint8_t* row_keep = keep + row * cols;
    float* row_y = y + row * cols;
    float maximum = -CUDART_INF_F;
    float kept = 0.f;
    for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
        if (row_keep[col]) {
            maximum = fmaxf(maximum, row_x[col]);
            kept += 1.f;
        }
    }
    maximum = block_reduce_max(maximum);
    kept = block_reduce_sum(kept);
    if (kept == 0.f) {
        for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
            row_y[col] = CUDART_NAN_F;
        }
        return;
    }
    float sum = 0.f;
    for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
        if (row_keep[col]) {
            sum += expf(row_x[col] - maximum);
        }
    }
    sum = block_reduce_sum(sum);
    float inv = 1.f / sum;
    for (int64_t col = threadIdx.x; col < cols; col += blockDim.x) {
        if (row_keep[col]) {
            row_y[col] = expf(row_x[col] - maximum) * inv;
        } else {
            row_y[col] = 0.f;
        }
    }
}

__device__ uint32_t mix_index(uint32_t seed, uint64_t index) {
    uint32_t mixed = seed + static_cast<uint32_t>(index) * 0x9E3779B9u;
    mixed ^= static_cast<uint32_t>(index >> 32) * 0x85EBCA6Bu;
    mixed ^= mixed >> 16;
    mixed *= 0x7FEB352Du;
    mixed ^= mixed >> 15;
    mixed *= 0x846CA68Bu;
    mixed ^= mixed >> 16;
    return mixed;
}

__global__ void dropout_kernel(const float* x, float* y, float* mask, int64_t n, float p, uint32_t seed, int training) {
    float keep_scale = 1.f / (1.f - p);
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        float gate = 1.f;
        if (training && p > 0.f) {
            float unit = static_cast<float>(mix_index(seed, static_cast<uint64_t>(index)) >> 8) * (1.f / 16777216.f);
            gate = unit >= p ? keep_scale : 0.f;
        }
        mask[index] = gate;
        y[index] = x[index] * gate;
    }
}

__global__ void dropout_backward_kernel(const float* grad, const float* mask, float* grad_x, int64_t n) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < n;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        grad_x[index] = grad[index] * mask[index];
    }
}

int require_fp32_buffer(const void* ptr, int64_t n, char* error, int error_len, const char* what) {
    if (n < 0) {
        return fail(error, error_len, "negative length");
    }
    if (n > 0 && ptr == nullptr) {
        char message[160];
        std::snprintf(message, sizeof(message), "%s received a null pointer", what);
        return fail(error, error_len, message);
    }
    return 0;
}

int dtype_ok(int dtype, char* error, int error_len) {
    if (dtype == LINUXAI_DTYPE_F32 || dtype == LINUXAI_DTYPE_F16 || dtype == LINUXAI_DTYPE_BF16) {
        return 0;
    }
    return fail(error, error_len, "dtype must be float32, float16, or bfloat16");
}

}  // namespace

extern "C" int linuxai_add(
    const void* a, const void* b, void* y, int64_t n, int dtype, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (int status = dtype_ok(dtype, error, error_len)) return status;
    if (dtype == LINUXAI_DTYPE_F32) return launch_add<float>(a, b, y, n, cuda_stream, error, error_len);
    if (dtype == LINUXAI_DTYPE_F16) return launch_add<__half>(a, b, y, n, cuda_stream, error, error_len);
    return launch_add<__nv_bfloat16>(a, b, y, n, cuda_stream, error, error_len);
}

extern "C" int linuxai_add_inplace(
    void* destination, const void* source, int64_t n, int dtype, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (n == 0) return 0;
    if (dtype == LINUXAI_DTYPE_F32) {
        add_inplace_kernel<float><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<float*>(destination), static_cast<const float*>(source), n);
    } else if (dtype == LINUXAI_DTYPE_F16) {
        add_inplace_kernel<__half><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<__half*>(destination), static_cast<const __half*>(source), n);
    } else if (dtype == LINUXAI_DTYPE_BF16) {
        add_inplace_kernel<__nv_bfloat16><<<grid_for(n), kThreads, 0, cuda_stream>>>(
            static_cast<__nv_bfloat16*>(destination), static_cast<const __nv_bfloat16*>(source), n);
    } else {
        return fail(error, error_len, "dtype must be float32, float16, or bfloat16");
    }
    return check_launch(error, error_len, "add inplace");
}

extern "C" int linuxai_add_strided(
    const void* a, const void* b, void* y, int dtype, int device_index, int rank, const int64_t* sizes, const int64_t* stride_a,
    const int64_t* stride_b, const int64_t* stride_y, int64_t numel, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (dtype != LINUXAI_DTYPE_F32) return fail(error, error_len, "strided add is implemented for float32");
    if (rank < 1 || rank > 8) return fail(error, error_len, "strided add rank is outside 1..8");
    if (numel == 0) return 0;
    Stride8 layout{};
    layout.rank = rank;
    layout.numel = numel;
    for (int dim = 0; dim < rank; ++dim) {
        layout.sizes[dim] = sizes[dim];
        layout.stride_a[dim] = stride_a[dim];
        layout.stride_b[dim] = stride_b[dim];
        layout.stride_y[dim] = stride_y[dim];
    }
    add_strided_kernel<<<grid_for(numel), kThreads, 0, cuda_stream>>>(
        static_cast<const float*>(a), static_cast<const float*>(b), static_cast<float*>(y), layout);
    return check_launch(error, error_len, "strided add");
}

extern "C" int linuxai_cast(
    const void* x, void* y, int64_t n, int src_dtype, int dst_dtype, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (n == 0) return 0;
    auto go = [&](auto* in_tag, auto* out_tag) {
        using In = std::remove_pointer_t<decltype(in_tag)>;
        using Out = std::remove_pointer_t<decltype(out_tag)>;
        cast_kernel<In, Out><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<const In*>(x), static_cast<Out*>(y), n);
    };
    float* f = nullptr;
    __half* h = nullptr;
    __nv_bfloat16* b = nullptr;
    auto src = src_dtype == LINUXAI_DTYPE_F32 ? 0 : src_dtype == LINUXAI_DTYPE_F16 ? 1 : src_dtype == LINUXAI_DTYPE_BF16 ? 2 : -1;
    auto dst = dst_dtype == LINUXAI_DTYPE_F32 ? 0 : dst_dtype == LINUXAI_DTYPE_F16 ? 1 : dst_dtype == LINUXAI_DTYPE_BF16 ? 2 : -1;
    if (src < 0 || dst < 0) return fail(error, error_len, "cast dtype must be float32, float16, or bfloat16");
    if (src == 0 && dst == 0) go(f, f);
    else if (src == 0 && dst == 1) go(f, h);
    else if (src == 0 && dst == 2) go(f, b);
    else if (src == 1 && dst == 0) go(h, f);
    else if (src == 1 && dst == 1) go(h, h);
    else if (src == 1 && dst == 2) go(h, b);
    else if (src == 2 && dst == 0) go(b, f);
    else if (src == 2 && dst == 1) go(b, h);
    else go(b, b);
    return check_launch(error, error_len, "cast");
}

extern "C" int linuxai_scale(
    const void* x, void* y, int64_t n, float scalar, int dtype, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (n == 0) return 0;
    if (dtype == LINUXAI_DTYPE_F32) scale_kernel<float><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<const float*>(x), static_cast<float*>(y), n, scalar);
    else if (dtype == LINUXAI_DTYPE_F16) scale_kernel<__half><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<const __half*>(x), static_cast<__half*>(y), n, scalar);
    else if (dtype == LINUXAI_DTYPE_BF16) scale_kernel<__nv_bfloat16><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(y), n, scalar);
    else return fail(error, error_len, "dtype must be float32, float16, or bfloat16");
    return check_launch(error, error_len, "scale");
}

extern "C" int linuxai_scale_inplace(
    void* x, int64_t n, float scalar, int dtype, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (n == 0) return 0;
    if (dtype == LINUXAI_DTYPE_F32) scale_inplace_kernel<float><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<float*>(x), n, scalar);
    else if (dtype == LINUXAI_DTYPE_F16) scale_inplace_kernel<__half><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<__half*>(x), n, scalar);
    else if (dtype == LINUXAI_DTYPE_BF16) scale_inplace_kernel<__nv_bfloat16><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<__nv_bfloat16*>(x), n, scalar);
    else return fail(error, error_len, "dtype must be float32, float16, or bfloat16");
    return check_launch(error, error_len, "scale inplace");
}

extern "C" int linuxai_masked_fill_kept(
    const void* x, const uint8_t* keep, void* y, int64_t n, float fill, int dtype, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (n == 0) return 0;
    if (dtype == LINUXAI_DTYPE_F32) masked_fill_kernel<float><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<const float*>(x), keep, static_cast<float*>(y), n, fill);
    else if (dtype == LINUXAI_DTYPE_F16) masked_fill_kernel<__half><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<const __half*>(x), keep, static_cast<__half*>(y), n, fill);
    else if (dtype == LINUXAI_DTYPE_BF16) masked_fill_kernel<__nv_bfloat16><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<const __nv_bfloat16*>(x), keep, static_cast<__nv_bfloat16*>(y), n, fill);
    else return fail(error, error_len, "dtype must be float32, float16, or bfloat16");
    return check_launch(error, error_len, "masked fill");
}

extern "C" int linuxai_gelu(
    const void* x, void* y, int64_t n, int dtype, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (dtype == LINUXAI_DTYPE_F32) return launch_gelu<float>(x, y, n, cuda_stream, error, error_len);
    if (dtype == LINUXAI_DTYPE_F16) return launch_gelu<__half>(x, y, n, cuda_stream, error, error_len);
    if (dtype == LINUXAI_DTYPE_BF16) return launch_gelu<__nv_bfloat16>(x, y, n, cuda_stream, error, error_len);
    return fail(error, error_len, "dtype must be float32, float16, or bfloat16");
}

extern "C" int linuxai_gelu_backward(
    const void* x, const void* grad, void* grad_x, int64_t n, int dtype, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (n == 0) return 0;
    if (dtype == LINUXAI_DTYPE_F32) gelu_backward_kernel<float><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<const float*>(x), static_cast<const float*>(grad), static_cast<float*>(grad_x), n);
    else if (dtype == LINUXAI_DTYPE_F16) gelu_backward_kernel<__half><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<const __half*>(x), static_cast<const __half*>(grad), static_cast<__half*>(grad_x), n);
    else if (dtype == LINUXAI_DTYPE_BF16) gelu_backward_kernel<__nv_bfloat16><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(grad), static_cast<__nv_bfloat16*>(grad_x), n);
    else return fail(error, error_len, "dtype must be float32, float16, or bfloat16");
    return check_launch(error, error_len, "gelu backward");
}

extern "C" int linuxai_softmax(
    const void* x, void* y, int64_t rows, int64_t cols, int dtype, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (rows == 0 || cols == 0) return 0;
    if (dtype == LINUXAI_DTYPE_F32) softmax_kernel<float><<<static_cast<int>(rows), kThreads, 0, cuda_stream>>>(static_cast<const float*>(x), static_cast<float*>(y), cols);
    else if (dtype == LINUXAI_DTYPE_F16) softmax_kernel<__half><<<static_cast<int>(rows), kThreads, 0, cuda_stream>>>(static_cast<const __half*>(x), static_cast<__half*>(y), cols);
    else if (dtype == LINUXAI_DTYPE_BF16) softmax_kernel<__nv_bfloat16><<<static_cast<int>(rows), kThreads, 0, cuda_stream>>>(static_cast<const __nv_bfloat16*>(x), static_cast<__nv_bfloat16*>(y), cols);
    else return fail(error, error_len, "dtype must be float32, float16, or bfloat16");
    return check_launch(error, error_len, "softmax");
}

extern "C" int linuxai_softmax_backward(
    const void* probs, const void* grad, void* grad_x, int64_t rows, int64_t cols, int dtype, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (rows == 0 || cols == 0) return 0;
    if (dtype == LINUXAI_DTYPE_F32) softmax_backward_kernel<float><<<static_cast<int>(rows), kThreads, 0, cuda_stream>>>(static_cast<const float*>(probs), static_cast<const float*>(grad), static_cast<float*>(grad_x), cols);
    else if (dtype == LINUXAI_DTYPE_F16) softmax_backward_kernel<__half><<<static_cast<int>(rows), kThreads, 0, cuda_stream>>>(static_cast<const __half*>(probs), static_cast<const __half*>(grad), static_cast<__half*>(grad_x), cols);
    else if (dtype == LINUXAI_DTYPE_BF16) softmax_backward_kernel<__nv_bfloat16><<<static_cast<int>(rows), kThreads, 0, cuda_stream>>>(static_cast<const __nv_bfloat16*>(probs), static_cast<const __nv_bfloat16*>(grad), static_cast<__nv_bfloat16*>(grad_x), cols);
    else return fail(error, error_len, "dtype must be float32, float16, or bfloat16");
    return check_launch(error, error_len, "softmax backward");
}

extern "C" int linuxai_layernorm(
    const float* x, const float* weight, const float* bias, float* y, float* mean, float* rstd, int64_t rows, int64_t cols, float eps,
    int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (rows == 0 || cols == 0) return 0;
    layernorm_forward_kernel<<<static_cast<int>(rows), kThreads, 0, cuda_stream>>>(x, weight, bias, y, mean, rstd, cols, eps);
    return check_launch(error, error_len, "layer norm");
}

extern "C" int linuxai_layernorm_backward(
    const float* grad, const float* x, const float* weight, const float* mean, const float* rstd, float* grad_x, float* grad_weight,
    float* grad_bias, int64_t rows, int64_t cols, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (rows == 0 || cols == 0) return 0;
    layernorm_backward_dx_kernel<<<static_cast<int>(rows), kThreads, 0, cuda_stream>>>(grad, x, weight, mean, rstd, grad_x, cols);
    if (int status = check_launch(error, error_len, "layer norm input backward")) return status;
    int blocks = static_cast<int>((cols + kThreads - 1) / kThreads);
    layernorm_backward_dw_kernel<<<blocks, kThreads, 0, cuda_stream>>>(grad, x, mean, rstd, grad_weight, grad_bias, rows, cols);
    return check_launch(error, error_len, "layer norm parameter backward");
}

extern "C" int linuxai_embedding(
    const int64_t* ids, const float* weight, float* out, int64_t tokens, int64_t vocab, int64_t width, int padding_idx, int device_index,
    uint64_t stream, char* error, int error_len) {
    (void)vocab;
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (tokens == 0) return 0;
    embedding_forward_kernel<<<static_cast<int>(tokens), kThreads, 0, cuda_stream>>>(ids, weight, out, width, padding_idx);
    return check_launch(error, error_len, "embedding");
}

extern "C" int linuxai_embedding_backward(
    const int64_t* ids, const float* grad, float* grad_weight, int64_t tokens, int64_t width, int padding_idx, int device_index, uint64_t stream,
    char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (tokens == 0) return 0;
    embedding_backward_kernel<<<static_cast<int>(tokens), kThreads, 0, cuda_stream>>>(ids, grad, grad_weight, width, padding_idx);
    return check_launch(error, error_len, "embedding backward");
}

extern "C" int linuxai_cross_entropy_forward(
    const float* logits, const int64_t* target, float* loss_sum, int* valid, float* mean, int64_t rows, int64_t vocab, int ignore_index,
    int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    cudaMemsetAsync(loss_sum, 0, sizeof(float), cuda_stream);
    cudaMemsetAsync(valid, 0, sizeof(int), cuda_stream);
    if (rows > 0 && vocab > 0) {
        cross_entropy_rows_kernel<<<static_cast<int>(rows), kThreads, 0, cuda_stream>>>(logits, target, loss_sum, valid, vocab, ignore_index);
        if (int status = check_launch(error, error_len, "cross entropy")) return status;
    }
    cross_entropy_mean_kernel<<<1, 1, 0, cuda_stream>>>(loss_sum, valid, mean);
    return check_launch(error, error_len, "cross entropy mean");
}

extern "C" int linuxai_cross_entropy_backward(
    const float* logits, const int64_t* target, float* grad, int* valid, float grad_output, int64_t rows, int64_t vocab, int ignore_index,
    int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    cudaMemsetAsync(valid, 0, sizeof(int), cuda_stream);
    if (rows == 0 || vocab == 0) return 0;
    cross_entropy_grad_kernel<<<static_cast<int>(rows), kThreads, 0, cuda_stream>>>(logits, target, grad, valid, vocab, ignore_index);
    if (int status = check_launch(error, error_len, "cross entropy backward")) return status;
    scale_by_valid_kernel<<<grid_for(rows * vocab), kThreads, 0, cuda_stream>>>(grad, rows * vocab, valid, grad_output);
    return check_launch(error, error_len, "cross entropy scale");
}

extern "C" int linuxai_sum_squares(
    const float* x, float* out, int64_t n, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (n == 0) return 0;
    sum_squares_kernel<<<grid_for(n), kThreads, 0, cuda_stream>>>(x, n, out);
    return check_launch(error, error_len, "sum of squares");
}

extern "C" int linuxai_sum_columns(
    const float* x, float* out, int64_t rows, int64_t cols, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (rows == 0 || cols == 0) return 0;
    int blocks = static_cast<int>((cols + kThreads - 1) / kThreads);
    sum_columns_kernel<<<blocks, kThreads, 0, cuda_stream>>>(x, out, rows, cols);
    return check_launch(error, error_len, "sum columns");
}

extern "C" int linuxai_adamw(
    float* param, const float* grad, float* exp_avg, float* exp_avg_sq, int64_t n, float lr, float beta1, float beta2, float eps,
    float weight_decay, float bias_c1, float bias_c2, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (n == 0) return 0;
    int64_t blocks = (n + kThreads - 1) / kThreads;
    adamw_kernel<<<static_cast<int>(blocks), kThreads, 0, cuda_stream>>>(param, grad, exp_avg, exp_avg_sq, n, lr, beta1, beta2, eps, weight_decay, bias_c1, bias_c2);
    return check_launch(error, error_len, "adamw");
}

extern "C" int linuxai_mul(
    const void* a, const void* b, void* y, int64_t n, int dtype, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (int status = dtype_ok(dtype, error, error_len)) return status;
    if (n < 0) return fail(error, error_len, "negative length");
    if (n == 0) return 0;
    if (a == nullptr || b == nullptr || y == nullptr) return fail(error, error_len, "mul received a null pointer");
    if (dtype == LINUXAI_DTYPE_F32) mul_kernel<float><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<const float*>(a), static_cast<const float*>(b), static_cast<float*>(y), n);
    else if (dtype == LINUXAI_DTYPE_F16) mul_kernel<__half><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<const __half*>(a), static_cast<const __half*>(b), static_cast<__half*>(y), n);
    else mul_kernel<__nv_bfloat16><<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<const __nv_bfloat16*>(a), static_cast<const __nv_bfloat16*>(b), static_cast<__nv_bfloat16*>(y), n);
    return check_launch(error, error_len, "mul");
}

extern "C" int linuxai_fill(void* y, int64_t n, float value, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (n < 0) return fail(error, error_len, "negative length");
    if (n == 0) return 0;
    if (y == nullptr) return fail(error, error_len, "fill received a null pointer");
    fill_kernel<<<grid_for(n), kThreads, 0, cuda_stream>>>(static_cast<float*>(y), n, value);
    return check_launch(error, error_len, "fill");
}

extern "C" int linuxai_reduce_sum(
    const float* x, float* out, int64_t n, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (int status = require_fp32_buffer(x, n, error, error_len, "reduce sum")) return status;
    if (out == nullptr) return fail(error, error_len, "reduce sum output is null");
    cudaMemsetAsync(out, 0, sizeof(float), cuda_stream);
    if (n == 0) return check_launch(error, error_len, "reduce sum");
    reduce_sum_kernel<<<grid_for(n), kThreads, 0, cuda_stream>>>(x, n, out);
    return check_launch(error, error_len, "reduce sum");
}

extern "C" int linuxai_reduce_max(
    const float* x, float* out, int64_t n, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (int status = require_fp32_buffer(x, n, error, error_len, "reduce max")) return status;
    if (out == nullptr) return fail(error, error_len, "reduce max output is null");
    store_neg_inf_kernel<<<1, 1, 0, cuda_stream>>>(out);
    if (int status = check_launch(error, error_len, "reduce max init")) return status;
    if (n == 0) return 0;
    reduce_max_kernel<<<grid_for(n), kThreads, 0, cuda_stream>>>(x, n, out);
    return check_launch(error, error_len, "reduce max");
}

extern "C" int linuxai_reduce_max_backward(
    const float* x, const float* maximum, float* grad_x, const float* grad_out, int64_t n, int device_index, uint64_t stream,
    char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (n < 0) return fail(error, error_len, "negative length");
    if (n == 0) return 0;
    if (x == nullptr || maximum == nullptr || grad_x == nullptr || grad_out == nullptr) {
        return fail(error, error_len, "reduce max backward received a null pointer");
    }
    int* count = nullptr;
    cudaError_t malloc_status = cudaMalloc(&count, sizeof(int));
    if (malloc_status != cudaSuccess) return fail(error, error_len, cudaGetErrorString(malloc_status));
    cudaMemsetAsync(count, 0, sizeof(int), cuda_stream);
    count_max_kernel<<<grid_for(n), kThreads, 0, cuda_stream>>>(x, maximum, count, grad_x, n);
    int launch = check_launch(error, error_len, "reduce max backward");
    if (launch == 0) {
        scale_max_grad_kernel<<<grid_for(n), kThreads, 0, cuda_stream>>>(grad_x, count, grad_out, n);
        launch = check_launch(error, error_len, "reduce max backward scale");
    }
    cudaFree(count);
    return launch;
}

extern "C" int linuxai_masked_softmax(
    const float* x, const uint8_t* keep, float* y, int64_t rows, int64_t cols, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (rows < 0 || cols < 0) return fail(error, error_len, "masked softmax shape is negative");
    if (rows == 0 || cols == 0) return 0;
    if (rows > 2147483647LL) return fail(error, error_len, "masked softmax row count exceeds the grid limit");
    if (x == nullptr || keep == nullptr || y == nullptr) return fail(error, error_len, "masked softmax received a null pointer");
    masked_softmax_kernel<<<static_cast<int>(rows), kThreads, 0, cuda_stream>>>(x, keep, y, cols);
    return check_launch(error, error_len, "masked softmax");
}

extern "C" int linuxai_dropout(
    const float* x, float* y, float* mask, int64_t n, float p, uint32_t seed, int training, int device_index, uint64_t stream,
    char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (!(p >= 0.f && p < 1.f)) return fail(error, error_len, "dropout probability must be in [0, 1)");
    if (n < 0) return fail(error, error_len, "negative length");
    if (n == 0) return 0;
    if (x == nullptr || y == nullptr || mask == nullptr) return fail(error, error_len, "dropout received a null pointer");
    dropout_kernel<<<grid_for(n), kThreads, 0, cuda_stream>>>(x, y, mask, n, p, seed, training);
    return check_launch(error, error_len, "dropout");
}

extern "C" int linuxai_dropout_backward(
    const float* grad, const float* mask, float* grad_x, int64_t n, int device_index, uint64_t stream, char* error, int error_len) {
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (int status = prepare_device(device_index, cuda_stream, error, error_len)) return status;
    if (n < 0) return fail(error, error_len, "negative length");
    if (n == 0) return 0;
    if (grad == nullptr || mask == nullptr || grad_x == nullptr) return fail(error, error_len, "dropout backward received a null pointer");
    dropout_backward_kernel<<<grid_for(n), kThreads, 0, cuda_stream>>>(grad, mask, grad_x, n);
    return check_launch(error, error_len, "dropout backward");
}
