#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LINUXAI_MAX_BATCH_RANK 8
#define LINUXAI_DTYPE_F32 0
#define LINUXAI_DTYPE_F16 1
#define LINUXAI_DTYPE_BF16 2

/* Row-major strided batched GEMM.
   C[..., m, n] = sum_k A[..., m, k] * B[..., k, n]
   Batch dimensions are broadcast with an explicit stride of 0.
   stream is a cudaStream_t passed as an integer. device_index selects the GPU.
   Returns 0 on success. */
__declspec(dllexport) int linuxai_matmul(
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
    int error_len);

__declspec(dllexport) int linuxai_kernel_abi(void);

__declspec(dllexport) int linuxai_add(
    const void* a, const void* b, void* y, int64_t n, int dtype, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_add_inplace(
    void* destination, const void* source, int64_t n, int dtype, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_add_strided(
    const void* a, const void* b, void* y, int dtype, int device_index, int rank, const int64_t* sizes,
    const int64_t* stride_a, const int64_t* stride_b, const int64_t* stride_y, int64_t numel, uint64_t stream,
    char* error, int error_len);
__declspec(dllexport) int linuxai_cast(
    const void* x, void* y, int64_t n, int src_dtype, int dst_dtype, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_scale(
    const void* x, void* y, int64_t n, float scalar, int dtype, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_scale_inplace(
    void* x, int64_t n, float scalar, int dtype, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_masked_fill_kept(
    const void* x, const uint8_t* keep, void* y, int64_t n, float fill, int dtype, int device_index, uint64_t stream,
    char* error, int error_len);
__declspec(dllexport) int linuxai_gelu(
    const void* x, void* y, int64_t n, int dtype, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_gelu_backward(
    const void* x, const void* grad, void* grad_x, int64_t n, int dtype, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_softmax(
    const void* x, void* y, int64_t rows, int64_t cols, int dtype, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_softmax_backward(
    const void* probs, const void* grad, void* grad_x, int64_t rows, int64_t cols, int dtype, int device_index, uint64_t stream,
    char* error, int error_len);
__declspec(dllexport) int linuxai_layernorm(
    const float* x, const float* weight, const float* bias, float* y, float* mean, float* rstd, int64_t rows, int64_t cols,
    float eps, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_layernorm_backward(
    const float* grad, const float* x, const float* weight, const float* mean, const float* rstd, float* grad_x, float* grad_weight,
    float* grad_bias, int64_t rows, int64_t cols, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_embedding(
    const int64_t* ids, const float* weight, float* out, int64_t tokens, int64_t vocab, int64_t width, int padding_idx,
    int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_embedding_backward(
    const int64_t* ids, const float* grad, float* grad_weight, int64_t tokens, int64_t width, int padding_idx, int device_index,
    uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_cross_entropy_forward(
    const float* logits, const int64_t* target, float* loss_sum, int* valid, float* mean, int64_t rows, int64_t vocab,
    int ignore_index, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_cross_entropy_backward(
    const float* logits, const int64_t* target, float* grad, int* valid, float grad_output, int64_t rows, int64_t vocab,
    int ignore_index, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_sum_squares(
    const float* x, float* out, int64_t n, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_sum_columns(
    const float* x, float* out, int64_t rows, int64_t cols, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_adamw(
    float* param, const float* grad, float* exp_avg, float* exp_avg_sq, int64_t n, float lr, float beta1, float beta2, float eps,
    float weight_decay, float bias_c1, float bias_c2, int device_index, uint64_t stream, char* error, int error_len);

__declspec(dllexport) int linuxai_mul(
    const void* a, const void* b, void* y, int64_t n, int dtype, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_fill(
    void* y, int64_t n, float value, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_reduce_sum(
    const float* x, float* out, int64_t n, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_reduce_max(
    const float* x, float* out, int64_t n, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_reduce_max_backward(
    const float* x, const float* maximum, float* grad_x, const float* grad_out, int64_t n, int device_index, uint64_t stream,
    char* error, int error_len);
__declspec(dllexport) int linuxai_masked_softmax(
    const float* x, const uint8_t* keep, float* y, int64_t rows, int64_t cols, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_dropout(
    const float* x, float* y, float* mask, int64_t n, float p, uint32_t seed, int training, int device_index, uint64_t stream,
    char* error, int error_len);
__declspec(dllexport) int linuxai_dropout_backward(
    const float* grad, const float* mask, float* grad_x, int64_t n, int device_index, uint64_t stream, char* error, int error_len);

/* Caller owns the pointer returned by linuxai_device_alloc until linuxai_device_free.
   Scratch-pool pointers are borrowed and become invalid at reset or destroy. */
__declspec(dllexport) int linuxai_device_alloc(void** ptr, int64_t bytes, int device_index, char* error, int error_len);
__declspec(dllexport) int linuxai_device_free(void* ptr, int device_index, char* error, int error_len);
__declspec(dllexport) int linuxai_memcpy_h2d(
    void* dst, const void* src, int64_t bytes, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_memcpy_d2h(
    void* dst, const void* src, int64_t bytes, int device_index, uint64_t stream, char* error, int error_len);
__declspec(dllexport) int linuxai_device_synchronize(int device_index, char* error, int error_len);
__declspec(dllexport) int linuxai_pool_create(void** pool, int64_t bytes, int device_index, char* error, int error_len);
__declspec(dllexport) int linuxai_pool_acquire(void* pool, void** ptr, int64_t bytes, char* error, int error_len);
__declspec(dllexport) int linuxai_pool_reset(void* pool, char* error, int error_len);
__declspec(dllexport) int linuxai_pool_destroy(void* pool, char* error, int error_len);

typedef struct LinuxaiTensorInfo {
    int64_t sizes[8];
    int64_t strides[8];
    int32_t rank;
    int32_t dtype;
    int64_t numel;
    int64_t nbytes;
} LinuxaiTensorInfo;

__declspec(dllexport) int linuxai_tensor_describe(
    const int64_t* sizes, int rank, int dtype, LinuxaiTensorInfo* info, char* error, int error_len);

/* PyTorch pluggable allocator. Every block is cudaMalloc'd by this library and
   returned to a size-class freelist on free. Signatures match torch.cuda.memory.CUDAPluggableAllocator. */
__declspec(dllexport) void* linuxai_pluggable_alloc(int64_t size, int device, void* stream);
__declspec(dllexport) void linuxai_pluggable_free(void* ptr, int64_t size, void* stream);
__declspec(dllexport) int linuxai_allocator_stats(
    int64_t* live_bytes, int64_t* reserved_bytes, int64_t* alloc_calls, int64_t* free_calls, int64_t* errors);

#ifdef __cplusplus
}
#endif
