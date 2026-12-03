# Fused AdamW
> 难度中等 |  [官方题目与参考](https://github.com/AlphaGPU/leetgpu-challenges/tree/main/challenges/medium/127_fused_adamw)


## 题目
给定长度为 N 的参数 `params`、梯度 `grad`、一阶矩 `m` 和二阶矩 `v`。   
完成第 `t` 步 AdamW 更新并将结果写回，其中 `grad` 只读。


- $\eta$ 表示学习率 `lr`
- $\lambda$、权重衰减的正则化方案`weight_decay`，防止模型过拟合
- $\beta_1$ 表示一阶矩的指数移动平均衰减率，控制历史梯度方向，通常为0.9
- $\beta_2$ 表示二阶矩的指数移动平均衰减率，控制历史梯度的自适应步长，通常为0.999
- $\epsilon$ 表示防止误差项

**权重衰减**: 
$$
\theta_{\mathrm{decay}} = \theta (1 - \eta \lambda)
$$

**更新一阶矩与二阶矩**: 
$$
m' = \beta_1 m + (1 - \beta_1) g
$$
$$
v' = \beta_2 v + (1 - \beta_2) g^2
$$

**偏差校正**: 
$$
\hat{m} = \frac{m'}{1 - \beta_1^t}, \qquad \hat{v} = \frac{v'}{1 - \beta_2^t}
$$

**更新参数**: 
$$
\theta' = \theta_{\mathrm{decay}} - \eta \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}
$$

> 注意：权重衰减直接作用在参数 $\theta$上；最终写回到显存的是 $\theta'$ 以及校正前的 $m' ,v'$. 其中$\hat{m}\hat{v}$是临时值，不需要保存。




## 示例

**输入**

```text
N = 1, t = 1
params = [2.0], grad = [2.0], m = [0.0], v = [0.0]
lr = 0.25, beta1 = 0.5, beta2 = 0.5, eps = 1e-8, weight_decay = 0.2
```

**输出（原地更新）**

```text
params ≈ [1.65], m = [1.0], v = [2.0]
```


## 约束

- `1 <= N <= 16,777,216`，`1 <= t <= 100,000`
- `-10 <= params[i], grad[i] <= 10`
- `v[i] >= 0`
- `0 < lr <= 1`
- `0 <= beta1, beta2 < 1`
- `0 <= weight_decay <= 1`
- `1e-12 <= eps <= 1e-2`
- 官方计时规模为 `N = 16,777,216`，`t = 1,000`。

四个数组均为 `float32`，由调用方分配在 GPU 上，连续存储且互不重叠。

## 接口

```cuda
void solve(
    float* params,
    const float* grad,
    float* m,
    float* v,
    int N,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    int t
);
```


## 实战

注意到：

- $1 - \eta\lambda$、$1 - \beta_1^t$、$1 - \beta_2^t$ 只和步数 $t$ 有关，与元素下标 `i` 无关。如果放进 Kernel 中会让每个线程都重复算一遍开销很大的 `pow`。
- 哪怕把校正因子提前算好，直接算 $\hat{m}$、$\hat{v}$ 和最终步长，每个元素依然要做 **3 次除法**。



如果令 $b_1 = 1 - \beta_1^t$，$b_2 = 1 - \beta_2^t$，将 $\hat{m} = \frac{m'}{b_1}$ 和 $\hat{v} = \frac{v'}{b_2}$ 代入更新项，把 $b_1$ 乘进分母：

$$
\eta \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}
= \eta \frac{m' / b_1}{\sqrt{v' / b_2} + \epsilon}
= \frac{\eta m'}{\dfrac{b_1}{\sqrt{b_2}} \sqrt{v'} + b_1 \epsilon}
$$

可以看到在启动 Kernel 前，如果先在 CPU 端一次性算出三个常量传进去：

- `decay_factor` $= 1 - \eta\lambda$
- `denom_scale` $= \dfrac{b_1}{\sqrt{b_2}}$
- `scaled_eps` $= b_1 \epsilon$


则最终实际上Kernel本身的除法压力会小很多。每个元素的浮点除法从 3 次降到了 1 次。

