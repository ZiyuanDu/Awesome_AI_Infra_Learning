#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

#define CEIL(x, y) (((x) + (y) - 1) / (y))

constexpr int THREADS = 256;
constexpr int MAX_BLOCKS = 4096;

__global__ void adamw_kernel(float* params, const float* grad, float* m, float* v,
                            int N, float lr, float beta1, float beta2, float decay, 
                            float sqrt_v_scale, float denom_eps) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    for (int i = tid; i < N; i += stride) {
        const float g = grad[i];
        const float m_new = beta1 * m[i] + (1.0f - beta1) * g;
        const float v_new = beta2 * v[i] + (1.0f - beta2) * (g * g);
        const float denom = sqrt_v_scale * sqrtf(v_new) + denom_eps;

        params[i] = params[i] * decay - (lr * m_new) / denom;
        m[i] = m_new;
        v[i] = v_new;
    }
}

void solve(float* params, const float* grad, float* m, float* v, int N,
           float lr, float beta1, float beta2, float eps, float weight_decay, int t) {
    if (N <= 0) return;

    const double bias1 = 1.0 - std::pow(static_cast<double>(beta1), t);
    const double sqrt_bias2 = std::sqrt(1.0 - std::pow(static_cast<double>(beta2), t));
    // denom = bias1 * (sqrt(v_new) / sqrt_bias2 + eps)
    const float sqrt_v_scale = static_cast<float>(bias1 / sqrt_bias2);
    const float denom_eps = static_cast<float>(bias1 * eps);
    const float decay = 1.0f - lr * weight_decay;

    const int blocks = std::min(CEIL(N, THREADS), MAX_BLOCKS);
    adamw_kernel<<<blocks, THREADS>>>(params, grad, m, v, N, lr, beta1, beta2,
                                      decay, sqrt_v_scale, denom_eps);
}
