#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

#define CEIL(x, y) (((x) + (y) - 1) / (y))

constexpr int THREADS = 256;
constexpr int MAX_BLOCKS = 4096;

__global__ void adamw_kernel(
    float* params, 
    const float* grad, 
    float* m, float* v,
    int N, float lr, float beta1, float beta2, 
    float decay_factor, 
    float decay_scale, 
    float scaled_eps
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;



    for (size_t i = tid; i < N; i += stride) {
        // 1. Load gradient
        const float g = grad[i];
        // 2. Update first and second moments
        const float m_new = beta1 * m[i] + (1.0f - beta1) * g;
        const float v_new = beta2 * v[i] + (1.0f - beta2) * (g * g);
        // 3. Apply bias correction
        const float denom = decay_scale * sqrtf(v_new) + scaled_eps;
        // 4. apply Adam update and decoupled weight decay
        params[i] = params[i] * decay_factor - (lr * m_new) / denom;
        // 5. save optimizer states
        m[i] = m_new;
        v[i] = v_new;
    }
}

void solve(
    float* params, 
    const float* grad, 
    float* m, float* v, 
    int N, float lr, float beta1, float beta2, float eps, 
    float weight_decay, 
    int t
) {
    const double bias1 = 1.0 - std::pow(static_cast<double>(beta1), t);
    const double bias2 = 1.0 - std::pow(static_cast<double>(beta2), t);

    const float demon_scale = static_cast<float>(bias1 / std::sqrt(bias2));
    const float scaled_eps = static_cast<float>(bias1 * eps);

    const float decay_factor = 1.0f - lr * weight_decay;
    const size_t blocks = std::min(CEIL(N, THREADS), MAX_BLOCKS);

    adamw_kernel<<<blocks, THREADS>>>(
        params, grad, m, v, N, lr, beta1, beta2, decay_factor, demon_scale, scaled_eps
    );
}
