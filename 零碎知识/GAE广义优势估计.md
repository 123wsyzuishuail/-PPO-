# GAE：在蒙特卡洛与 TD 之间的折中（学习笔记）

> 对应代码：`simple_ppo/ppo.py` 的 `compute_advantages`，[点击跳转到第446行](../simple_ppo/ppo.py#L446)。
> 论文：*High-Dimensional Continuous Control Using Generalized Advantage Estimation*（Schulman et al., 2016）。

## 1. 问题背景：优势函数只能"估计"

策略梯度更新需要优势函数 $A(s,a)$，它回答"在状态 s 采取动作 a，比平均水平好多少"：

$$
A(s,a) = Q(s,a) - V(s)
$$

真实的 $Q$、$V$ 我们永远无法精确知道，只能利用**实际采样到的奖励序列**去估计。不同的估计方式，会落在同一条坐标轴的两端，这就是经典的**偏差—方差权衡（bias-variance tradeoff）**：

- **偏差（bias）**：估计值的期望离真实值有多远；
- **方差（variance）**：换一批采样数据，估计值波动有多大。

蒙特卡洛法和 TD 法恰好站在两端，GAE 做的事就是用一个旋钮 $\lambda$ 在两者之间平滑过渡。

## 2. 蒙特卡洛法（Monte Carlo，MC）

### 2.1 做法

等一整个回合结束，用**实际拿到的完整回报**减去价值估计：

$$
\hat A_t^{MC} = G_t - V(s_t), \qquad
G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots
$$

### 2.2 特点

- **无偏**：$G_t$ 是真实回报的采样，期望上就是 $Q$，不依赖任何"猜"的值；
- **高方差**：$G_t$ 由整条轨迹上每一步的随机动作、状态转移、奖励共同决定，任何一处波动都会累加进来，不同回合之间回报差异可能很大；
- **必须等回合结束**才能计算，无法用于没有终止的连续任务。

一句话：**MC 准但抖。**

## 3. 时序差分法（Temporal Difference，TD）

### 3.1 做法

只看一步，用下一个状态的价值估计做**自举（bootstrap）**，单步 TD 误差为：

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

直接拿 $\delta_t$ 当优势估计，就是单步 TD 法。

### 3.2 特点

- **低方差**：只依赖一步的奖励和一次状态转移，随机来源少，估计稳定；
- **有偏**：$V(s_{t+1})$ 本身是个不完美的估计，用它替代真实回报，误差被引入；价值函数没学好时，偏差会很明显；
- **每步立即可算**，不用等回合结束，也能用于无终止任务。

一句话：**TD 稳但偏。**

## 4. 中间桥梁：n-step 回报

把视角从"1 步"和"整条轨迹"之间展开，n-step 优势是连续 n 个 TD 误差的和：

$$
\hat A_t^{(n)} = \delta_t + \gamma \delta_{t+1} + \cdots + \gamma^{n-1}\delta_{t+n-1}
$$

- $n=1$：就是单步 TD；
- $n$ 增大：纳入更多真实奖励、减少对自举的依赖，**偏差逐渐变小，方差逐渐变大**；
- $n$ 一直延伸到回合结束：退化成 MC。

n-step 给出了离散的中间档位，但只能整数取值、不够灵活。GAE 进一步把它做成了**指数加权的连续组合**。

## 5. GAE：对所有 n-step 优势做指数加权

### 5.1 定义

GAE 把任意长度的 TD 误差序列，用衰减因子 $(\gamma\lambda)^l$ 加权求和：

$$
\hat A_t^{GAE} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \, \delta_{t+l}
$$

其中 $\lambda \in [0,1]$ 就是 GAE 的调节旋钮（项目默认 0.95，[点击跳转到第95行](../simple_ppo/ppo.py#L95)，main.py 中对应 [点击跳转到第174行](../simple_ppo/main.py#L174)）。

### 5.2 工程上的递推形式

直接算无穷级数不现实，注意到定义可改写为反向递推，这正是代码采用的形式：

$$
\hat A_t = \delta_t + \gamma\lambda \, \hat A_{t+1}
$$

越往后的 TD 误差，权重以 $\gamma\lambda$ 为底指数衰减——近期的误差最受重视，远期的误差影响被快速压小。

## 6. 两个极端：λ 如何精确对应 TD 与 MC

### 6.1 λ = 0：退化为单步 TD

$$
\hat A_t = \delta_t
$$

只有当前一步的 TD 误差，**偏差最大、方差最小**。

### 6.2 λ = 1：退化为蒙特卡洛

此时 $\hat A_t = \sum_{l} \gamma^l \delta_{t+l}$。对这个级数做**望远镜求和（telescoping）**：

$$
\sum_{l=0}^{n}\gamma^l\delta_{t+l}
= \sum_{l=0}^{n}\gamma^l r_{t+l} - V(s_t) + \gamma^{n+1}V(s_{t+n+1})
$$

回合结束时末项价值为 0，于是：

$$
\hat A_t = G_t - V(s_t) = \hat A_t^{MC}
$$

即**无偏、高方差的 MC 估计**。

### 6.3 0 < λ < 1：折中

| λ 取值 | 等价方法 | 偏差 | 方差 |
| --- | --- | --- | --- |
| 0 | 单步 TD | 最大 | 最小 |
| 0.95（项目默认） | 偏向 MC 的折中 | 较小 | 可控 |
| 1 | 蒙特卡洛 | 0 | 最大 |

实践中 0.95 是被广泛验证的取值：保留大部分真实回报信息（低偏差），又靠指数衰减抑制远期噪声（控制方差）。

## 7. 对应 ppo.py 代码逐行看

`compute_advantages` 内部（[点击跳转到第446行](../simple_ppo/ppo.py#L446)）：

```python
advantages = torch.zeros_like(rewards)   # L491
gae_running_value = 0                    # L494，GAE 累加器

for t in reversed(range(self.num_rollout_steps)):   # L498，反向递推
    if t == self.num_rollout_steps - 1:
        episode_continues = 1.0 - is_next_observation_terminal  # L501
        next_values = next_value
    else:
        episode_continues = 1.0 - is_observation_terminal[t + 1] # L505
        next_values = values[t + 1]

    delta = (rewards[t] + self.gamma * next_values * episode_continues
             - values[t])                            # L513，TD 误差

    advantages[t] = gae_running_value = (
        delta + self.gamma * self.gae_lambda
        * episode_continues * gae_running_value      # L523，A_t = δ + γλ·A_{t+1}
    )

returns = advantages + values                        # L536，还原 critic 目标
```

两个细节：

1. **`episode_continues` 开关**：在真正终止处变成 0，递推被切断，等价于上面"回合结束、末项价值为 0"的处理；截断（truncation）不切断，仍可 bootstrap。
2. **`returns = advantages + values`**：优势加回价值基线，得到 critic 要拟合的回报目标。

## 8. 三种方法总对比

| 对比维度 | 单步 TD | GAE（λ=0.95） | 蒙特卡洛 |
| --- | --- | --- | --- |
| 用到的信息 | 一步奖励 + 自举 | 指数加权的多步 TD | 整条轨迹的真实回报 |
| 偏差 | 大 | 小 | 无偏 |
| 方差 | 小 | 可控 | 大 |
| 是否需要等回合结束 | 否 | 否 | 是 |
| 对应 λ | 0 | 0.95 | 1 |

## 9. 小结

- 策略梯度需要优势估计，而估计天然面临**偏差—方差权衡**：MC 无偏但高方差，单步 TD 低方差但有偏；
- n-step 是两者间的离散过渡，GAE 用 $(\gamma\lambda)^l$ 对所有步的 TD 误差做指数加权，把过渡变成连续可调；
- 一个递推式 $A_t = \delta_t + \gamma\lambda A_{t+1}$ 即可实现：λ=0 是 TD，λ=1 是 MC，中间值就是折中；
- 项目默认 λ=0.95，在"低偏差"和"稳方差"之间取了经过广泛验证的平衡点。
