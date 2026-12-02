// Device allocation, a bump allocator, and host-side tensor metadata.
// Pointers returned by linuxai_device_alloc are owned by the caller.
// Pool acquisitions are borrowed views into one RAII-backed block.

#include "linuxai_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

int fail(char* error, int error_len, const char* message) {
    if (error != nullptr && error_len > 0) {
        std::snprintf(error, static_cast<size_t>(error_len), "%s", message);
    }
    return 1;
}

int select_device(int device_index, char* error, int error_len) {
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
    return 0;
}

class DeviceAllocation {
public:
    DeviceAllocation() = default;
    explicit DeviceAllocation(void* ptr) : ptr_(ptr) {}
    ~DeviceAllocation() { reset(); }
    DeviceAllocation(const DeviceAllocation&) = delete;
    DeviceAllocation& operator=(const DeviceAllocation&) = delete;
    DeviceAllocation(DeviceAllocation&& other) noexcept : ptr_(other.ptr_) { other.ptr_ = nullptr; }
    DeviceAllocation& operator=(DeviceAllocation&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            other.ptr_ = nullptr;
        }
        return *this;
    }

    void reset() {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
            ptr_ = nullptr;
        }
    }

    void* get() const { return ptr_; }

private:
    void* ptr_ = nullptr;
};

struct Pool {
    DeviceAllocation block;
    int64_t capacity = 0;
    int64_t offset = 0;
    int device_index = 0;
};

int element_bytes(int dtype, int64_t* bytes, char* error, int error_len) {
    if (dtype == LINUXAI_DTYPE_F32) {
        *bytes = 4;
        return 0;
    }
    if (dtype == LINUXAI_DTYPE_F16 || dtype == LINUXAI_DTYPE_BF16) {
        *bytes = 2;
        return 0;
    }
    return fail(error, error_len, "dtype must be float32, float16, or bfloat16");
}

}  // namespace

extern "C" int linuxai_device_alloc(void** ptr, int64_t bytes, int device_index, char* error, int error_len) {
    if (ptr == nullptr) {
        return fail(error, error_len, "allocation output pointer is null");
    }
    *ptr = nullptr;
    if (bytes <= 0) {
        return fail(error, error_len, "allocation size must be positive");
    }
    if (int status = select_device(device_index, error, error_len)) {
        return status;
    }
    void* raw = nullptr;
    cudaError_t status = cudaMalloc(&raw, static_cast<size_t>(bytes));
    if (status != cudaSuccess) {
        return fail(error, error_len, cudaGetErrorString(status));
    }
    *ptr = raw;
    return 0;
}

extern "C" int linuxai_device_free(void* ptr, int device_index, char* error, int error_len) {
    if (ptr == nullptr) {
        return 0;
    }
    if (int status = select_device(device_index, error, error_len)) {
        return status;
    }
    cudaError_t status = cudaFree(ptr);
    if (status != cudaSuccess) {
        return fail(error, error_len, cudaGetErrorString(status));
    }
    return 0;
}

extern "C" int linuxai_memcpy_h2d(
    void* dst, const void* src, int64_t bytes, int device_index, uint64_t stream, char* error, int error_len) {
    if (bytes == 0) {
        return 0;
    }
    if (dst == nullptr || src == nullptr || bytes < 0) {
        return fail(error, error_len, "host-to-device copy has a null pointer or a negative size");
    }
    if (int status = select_device(device_index, error, error_len)) {
        return status;
    }
    cudaError_t status = cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream));
    if (status != cudaSuccess) {
        return fail(error, error_len, cudaGetErrorString(status));
    }
    return 0;
}

extern "C" int linuxai_memcpy_d2h(
    void* dst, const void* src, int64_t bytes, int device_index, uint64_t stream, char* error, int error_len) {
    if (bytes == 0) {
        return 0;
    }
    if (dst == nullptr || src == nullptr || bytes < 0) {
        return fail(error, error_len, "device-to-host copy has a null pointer or a negative size");
    }
    if (int status = select_device(device_index, error, error_len)) {
        return status;
    }
    cudaError_t status = cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDeviceToHost, reinterpret_cast<cudaStream_t>(stream));
    if (status != cudaSuccess) {
        return fail(error, error_len, cudaGetErrorString(status));
    }
    return 0;
}

extern "C" int linuxai_device_synchronize(int device_index, char* error, int error_len) {
    if (int status = select_device(device_index, error, error_len)) {
        return status;
    }
    cudaError_t status = cudaDeviceSynchronize();
    if (status != cudaSuccess) {
        return fail(error, error_len, cudaGetErrorString(status));
    }
    return 0;
}

extern "C" int linuxai_pool_create(void** pool, int64_t bytes, int device_index, char* error, int error_len) {
    if (pool == nullptr) {
        return fail(error, error_len, "pool output pointer is null");
    }
    *pool = nullptr;
    if (bytes <= 0) {
        return fail(error, error_len, "pool capacity must be positive");
    }
    if (int status = select_device(device_index, error, error_len)) {
        return status;
    }
    void* raw = nullptr;
    cudaError_t status = cudaMalloc(&raw, static_cast<size_t>(bytes));
    if (status != cudaSuccess) {
        return fail(error, error_len, cudaGetErrorString(status));
    }
    Pool* created = new Pool();
    created->block = DeviceAllocation(raw);
    created->capacity = bytes;
    created->offset = 0;
    created->device_index = device_index;
    *pool = created;
    return 0;
}

extern "C" int linuxai_pool_acquire(void* pool, void** ptr, int64_t bytes, char* error, int error_len) {
    if (pool == nullptr || ptr == nullptr) {
        return fail(error, error_len, "pool acquire received a null pointer");
    }
    *ptr = nullptr;
    if (bytes < 0) {
        return fail(error, error_len, "pool acquire size is negative");
    }
    Pool* body = static_cast<Pool*>(pool);
    const int64_t align = 256;
    int64_t aligned = (body->offset + align - 1) & ~(align - 1);
    if (bytes > body->capacity || aligned > body->capacity - bytes) {
        return fail(error, error_len, "scratch pool is out of capacity");
    }
    *ptr = static_cast<char*>(body->block.get()) + aligned;
    body->offset = aligned + bytes;
    return 0;
}

extern "C" int linuxai_pool_reset(void* pool, char* error, int error_len) {
    if (pool == nullptr) {
        return fail(error, error_len, "pool reset received a null pointer");
    }
    static_cast<Pool*>(pool)->offset = 0;
    (void)error;
    (void)error_len;
    return 0;
}

extern "C" int linuxai_pool_destroy(void* pool, char* error, int error_len) {
    if (pool == nullptr) {
        return 0;
    }
    delete static_cast<Pool*>(pool);
    (void)error;
    (void)error_len;
    return 0;
}

extern "C" int linuxai_tensor_describe(
    const int64_t* sizes, int rank, int dtype, LinuxaiTensorInfo* info, char* error, int error_len) {
    if (info == nullptr) {
        return fail(error, error_len, "tensor info output is null");
    }
    std::fill(info->sizes, info->sizes + 8, 0);
    std::fill(info->strides, info->strides + 8, 0);
    info->rank = 0;
    info->dtype = dtype;
    info->numel = 0;
    info->nbytes = 0;
    if (sizes == nullptr) {
        return fail(error, error_len, "tensor sizes pointer is null");
    }
    if (rank < 1 || rank > 8) {
        return fail(error, error_len, "tensor rank is outside 1..8");
    }
    int64_t width = 0;
    if (int status = element_bytes(dtype, &width, error, error_len)) {
        return status;
    }
    int64_t numel = 1;
    for (int dim = 0; dim < rank; ++dim) {
        int64_t size = sizes[dim];
        if (size < 0) {
            return fail(error, error_len, "tensor size is negative");
        }
        if (size != 0 && numel > std::numeric_limits<int64_t>::max() / size) {
            return fail(error, error_len, "tensor numel overflows int64");
        }
        numel *= size;
        info->sizes[dim] = size;
    }
    int64_t stride = 1;
    for (int dim = rank - 1; dim >= 0; --dim) {
        info->strides[dim] = stride;
        if (info->sizes[dim] != 0 && stride > std::numeric_limits<int64_t>::max() / info->sizes[dim]) {
            return fail(error, error_len, "tensor stride overflows int64");
        }
        stride *= info->sizes[dim] == 0 ? 1 : info->sizes[dim];
    }
    if (numel != 0 && width > std::numeric_limits<int64_t>::max() / numel) {
        return fail(error, error_len, "tensor byte size overflows int64");
    }
    info->rank = rank;
    info->dtype = dtype;
    info->numel = numel;
    info->nbytes = numel * width;
    return 0;
}

namespace {

struct AllocatorState {
    std::mutex mutex;
    std::unordered_map<void*, int64_t> live;
    std::unordered_map<int64_t, std::vector<void*>> freelist;
    int64_t live_bytes = 0;
    int64_t reserved_bytes = 0;
    int64_t alloc_calls = 0;
    int64_t free_calls = 0;
    int64_t errors = 0;
};

AllocatorState& allocator_state() {
    static AllocatorState state;
    return state;
}

int64_t align_block(int64_t size) {
    // Round up to a power of two so nearby tensor shapes reuse one freelist bucket.
    // The block still stores its actual size, and free returns that block.
    if (size < 512) {
        return 512;
    }
    if (size > (int64_t{1} << 62)) {
        return size;
    }
    int64_t block = 512;
    while (block < size) {
        block <<= 1;
    }
    return block;
}

}  // namespace

extern "C" void* linuxai_pluggable_alloc(int64_t size, int device, void* stream) {
    (void)stream;
    if (device < 0) {
        device = 0;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        AllocatorState& state = allocator_state();
        std::lock_guard<std::mutex> guard(state.mutex);
        state.errors += 1;
        return nullptr;
    }
    const int64_t bytes = align_block(size);
    AllocatorState& state = allocator_state();
    std::lock_guard<std::mutex> guard(state.mutex);
    state.alloc_calls += 1;
    auto found = state.freelist.find(bytes);
    if (found != state.freelist.end() && !found->second.empty()) {
        void* ptr = found->second.back();
        found->second.pop_back();
        state.live[ptr] = bytes;
        state.live_bytes += bytes;
        return ptr;
    }
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, static_cast<size_t>(bytes)) != cudaSuccess || ptr == nullptr) {
        state.errors += 1;
        return nullptr;
    }
    state.live[ptr] = bytes;
    state.live_bytes += bytes;
    state.reserved_bytes += bytes;
    return ptr;
}

extern "C" void linuxai_pluggable_free(void* ptr, int64_t size, void* stream) {
    (void)size;
    (void)stream;
    if (ptr == nullptr) {
        return;
    }
    AllocatorState& state = allocator_state();
    std::lock_guard<std::mutex> guard(state.mutex);
    state.free_calls += 1;
    auto found = state.live.find(ptr);
    if (found == state.live.end()) {
        state.errors += 1;
        return;
    }
    const int64_t bytes = found->second;
    state.live.erase(found);
    state.live_bytes -= bytes;
    state.freelist[bytes].push_back(ptr);
}

extern "C" int linuxai_allocator_stats(
    int64_t* live_bytes, int64_t* reserved_bytes, int64_t* alloc_calls, int64_t* free_calls, int64_t* errors) {
    if (live_bytes == nullptr || reserved_bytes == nullptr || alloc_calls == nullptr || free_calls == nullptr || errors == nullptr) {
        return 1;
    }
    AllocatorState& state = allocator_state();
    std::lock_guard<std::mutex> guard(state.mutex);
    *live_bytes = state.live_bytes;
    *reserved_bytes = state.reserved_bytes;
    *alloc_calls = state.alloc_calls;
    *free_calls = state.free_calls;
    *errors = state.errors;
    return 0;
}
