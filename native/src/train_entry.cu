// PyTorch-free training step. Owns every buffer with cudaMalloc, runs the
// native embedding, matmul, cross-entropy, and AdamW kernels, and prints JSON.

#include "linuxai_kernels.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

bool ok(int status, char* error, const char* what) {
    if (status == 0) {
        return true;
    }
    std::fprintf(stderr, "%s failed: %s\n", what, error);
    return false;
}

void* alloc_bytes(int64_t bytes, char* error) {
    void* ptr = nullptr;
    if (linuxai_device_alloc(&ptr, bytes, 0, error, 512) != 0) {
        std::fprintf(stderr, "alloc failed: %s\n", error);
        return nullptr;
    }
    return ptr;
}

}  // namespace

int main() {
    constexpr int kBatch = 4;
    constexpr int kTime = 4;
    constexpr int kVocab = 16;
    constexpr int kWidth = 8;
    constexpr int kTokens = kBatch * kTime;
    constexpr int kSteps = 30;
    char error[512] = {};

    std::vector<int64_t> ids(kTokens);
    std::vector<int64_t> target(kTokens);
    std::vector<float> weight(static_cast<size_t>(kVocab) * kWidth);
    uint32_t rng = 11;
    for (int token = 0; token < kTokens; ++token) {
        ids[token] = (token * 3 + 1) % kVocab;
        target[token] = (ids[token] + 2) % kVocab;
    }
    for (float& value : weight) {
        rng = rng * 1664525u + 1013904223u;
        value = (static_cast<int32_t>(rng >> 8) % 2000 - 1000) / 10000.f;
    }

    int64_t* device_ids = static_cast<int64_t*>(alloc_bytes(kTokens * sizeof(int64_t), error));
    int64_t* device_target = static_cast<int64_t*>(alloc_bytes(kTokens * sizeof(int64_t), error));
    float* device_weight = static_cast<float*>(alloc_bytes(static_cast<int64_t>(weight.size() * sizeof(float)), error));
    float* grad_weight = static_cast<float*>(alloc_bytes(static_cast<int64_t>(weight.size() * sizeof(float)), error));
    float* moment = static_cast<float*>(alloc_bytes(static_cast<int64_t>(weight.size() * sizeof(float)), error));
    float* second = static_cast<float*>(alloc_bytes(static_cast<int64_t>(weight.size() * sizeof(float)), error));
    float* hidden = static_cast<float*>(alloc_bytes(kTokens * kWidth * sizeof(float), error));
    float* logits = static_cast<float*>(alloc_bytes(kTokens * kVocab * sizeof(float), error));
    float* grad_logits = static_cast<float*>(alloc_bytes(kTokens * kVocab * sizeof(float), error));
    float* grad_hidden = static_cast<float*>(alloc_bytes(kTokens * kWidth * sizeof(float), error));
    float* proj_grad = static_cast<float*>(alloc_bytes(static_cast<int64_t>(weight.size() * sizeof(float)), error));
    float* loss_sum = static_cast<float*>(alloc_bytes(sizeof(float), error));
    int* valid = static_cast<int*>(alloc_bytes(sizeof(int), error));
    float* mean = static_cast<float*>(alloc_bytes(sizeof(float), error));
    if (device_ids == nullptr || mean == nullptr) {
        return 1;
    }
    auto copy_in = [&](void* dst, const void* src, size_t bytes) {
        return linuxai_memcpy_h2d(dst, src, static_cast<int64_t>(bytes), 0, 0, error, 512) == 0;
    };
    std::vector<float> zeros(weight.size(), 0.f);
    if (!copy_in(device_ids, ids.data(), ids.size() * sizeof(int64_t)) ||
        !copy_in(device_target, target.data(), target.size() * sizeof(int64_t)) ||
        !copy_in(device_weight, weight.data(), weight.size() * sizeof(float)) ||
        !copy_in(moment, zeros.data(), zeros.size() * sizeof(float)) ||
        !copy_in(second, zeros.data(), zeros.size() * sizeof(float))) {
        return 1;
    }

    std::printf("{\"steps\":[");
    float first = 0.f;
    float last = 0.f;
    bool finite = true;
    for (int step = 0; step < kSteps; ++step) {
        if (!ok(linuxai_embedding(device_ids, device_weight, hidden, kTokens, kVocab, kWidth, -1, 0, 0, error, 512), error, "embedding")) return 1;
        // logits[m, n] = sum_k hidden[m, k] * weight[n, k]
        if (!ok(linuxai_matmul(
                    hidden, device_weight, logits, LINUXAI_DTYPE_F32, 0, 0, nullptr, nullptr, nullptr, nullptr, kTokens, kVocab, kWidth,
                    kWidth, 1, 1, kWidth, kVocab, 1, 0, error, 512),
                error, "project")) {
            return 1;
        }
        if (!ok(linuxai_cross_entropy_forward(logits, device_target, loss_sum, valid, mean, kTokens, kVocab, -100, 0, 0, error, 512), error, "loss")) return 1;
        if (linuxai_device_synchronize(0, error, 512) != 0) return 1;
        float loss = 0.f;
        if (cudaMemcpy(&loss, mean, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
        if (!std::isfinite(loss)) finite = false;
        if (step == 0) first = loss;
        last = loss;
        if (step) std::printf(",");
        std::printf("%.8f", loss);

        if (!ok(linuxai_cross_entropy_backward(logits, device_target, grad_logits, valid, 1.f, kTokens, kVocab, -100, 0, 0, error, 512), error, "loss backward")) return 1;
        // dHidden[m, k] = sum_n dLogits[m, n] * weight[n, k]
        if (!ok(linuxai_matmul(
                    grad_logits, device_weight, grad_hidden, LINUXAI_DTYPE_F32, 0, 0, nullptr, nullptr, nullptr, nullptr, kTokens, kWidth, kVocab,
                    kVocab, 1, kWidth, 1, kWidth, 1, 0, error, 512),
                error, "hidden grad")) {
            return 1;
        }
        // dW[n, k] = sum_m dLogits[m, n] * hidden[m, k]
        if (!ok(linuxai_matmul(
                    grad_logits, hidden, proj_grad, LINUXAI_DTYPE_F32, 0, 0, nullptr, nullptr, nullptr, nullptr, kVocab, kWidth, kTokens, 1,
                    kVocab, kWidth, 1, kWidth, 1, 0, error, 512),
                error, "projection grad")) {
            return 1;
        }
        if (cudaMemset(grad_weight, 0, weight.size() * sizeof(float)) != cudaSuccess) return 1;
        if (!ok(linuxai_embedding_backward(device_ids, grad_hidden, grad_weight, kTokens, kWidth, -1, 0, 0, error, 512), error, "embedding backward")) return 1;
        if (!ok(linuxai_add_inplace(grad_weight, proj_grad, static_cast<int64_t>(weight.size()), LINUXAI_DTYPE_F32, 0, 0, error, 512), error, "tie grads")) return 1;
        const float beta1 = 0.9f;
        const float beta2 = 0.999f;
        const int t = step + 1;
        const float bias1 = 1.f - std::pow(beta1, t);
        const float bias2 = 1.f - std::pow(beta2, t);
        if (!ok(linuxai_adamw(
                    device_weight, grad_weight, moment, second, static_cast<int64_t>(weight.size()), 0.05f, beta1, beta2, 1e-8f, 0.f, bias1, bias2, 0,
                    0, error, 512),
                error, "adamw")) {
            return 1;
        }
    }
    std::printf("],\"first\":%.8f,\"last\":%.8f,\"decreased\":%s,\"finite\":%s}\n", first, last, last < first ? "true" : "false", finite ? "true" : "false");
    linuxai_device_free(device_ids, 0, error, 512);
    linuxai_device_free(device_target, 0, error, 512);
    linuxai_device_free(device_weight, 0, error, 512);
    linuxai_device_free(grad_weight, 0, error, 512);
    linuxai_device_free(moment, 0, error, 512);
    linuxai_device_free(second, 0, error, 512);
    linuxai_device_free(hidden, 0, error, 512);
    linuxai_device_free(logits, 0, error, 512);
    linuxai_device_free(grad_logits, 0, error, 512);
    linuxai_device_free(grad_hidden, 0, error, 512);
    linuxai_device_free(proj_grad, 0, error, 512);
    linuxai_device_free(loss_sum, 0, error, 512);
    linuxai_device_free(valid, 0, error, 512);
    linuxai_device_free(mean, 0, error, 512);
    return (finite && last < first) ? 0 : 2;
}
