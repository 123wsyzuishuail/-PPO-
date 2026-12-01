# PPO 损失函数分析笔记（配合 ppo.py）

> 对应代码：`simple_ppo/ppo.py` 的 `update_policy`、`calculate_policy_gradient_loss`、`calculate_value_function_loss`。
> 总损失的组装位置在 [点击跳转到第697行](../simple_ppo/ppo.py#L697)。

## 1. 总览：一个损失，三项组成

PPO 每个 minibatch 实际优化的总损失如下（[点击跳转到第697行](../simple_ppo/ppo.py#L697)）：

```python
loss = (
    policy_gradient_loss
    - self.entropy_loss_coefficient * entropy_loss
    + value_function_loss * self.value_function_loss_coefficient
)
```

写成数学公式：

$$
L = L^{CLIP} - c_1 \cdot H + c_2 \cdot L^{VF}
$$

| 项       | 代码变量                 | 符号         | 作用                              | 系数（CartPole 默认）                     |
| -------- | ------------------------ | ------------ | --------------------------------- | ----------------------------------------- |
| 策略损失 | `policy_gradient_loss` | 正           | 裁剪目标，更新 actor 选动作的概率 | 系数 1（隐式）                            |
| 熵奖励   | `entropy_loss`         | **减** | 鼓励探索，防止策略过早确定        | `entropy_loss_coefficient = 0.01`       |
| 价值损失 | `value_function_loss`  | 正           | 训练 critic 准确预测回报          | `value_function_loss_coefficient = 0.5` |

默认超参定义在 [点击跳转到第96行](../simple_ppo/ppo.py#L96)，main.py 中同样有一份：[点击跳转到第175行](../simple_ppo/main.py#L175)。

读这份笔记前先记住一个总原则：**三项里只有价值损失是普通意义上的"误差"，策略损失和熵都是在对概率分布做文章。**

## 2. 先修知识：策略梯度在干什么

最朴素的策略梯度目标是：

$$
L^{PG} = \mathbb{E}[\log \pi(a|s) \cdot A(s,a)]
$$

含义直白：

- 优势 $A > 0$：这个动作比预期好，梯度上升提高它的 log 概率；
- 优势 $A < 0$：这个动作比预期差，降低它的概率。

朴素做法的问题是**没有任何约束**，一步更新可能让新策略偏离旧策略很远，训练容易崩。PPO 的全部设计都围绕"如何在这个目标上加安全锁"展开。

## 3. 第一项：策略损失 $L^{CLIP}$（核心）

对应函数：[点击跳转到第740行](../simple_ppo/ppo.py#L740)。

### 3.1 概率比 ratio

先看 ratio 怎么来的（[点击跳转到第651行](../simple_ppo/ppo.py#L651)）：

```python
log_probability_ratio = current_policy_log_probs - collected_action_log_probs[...]
probability_ratio = log_probability_ratio.exp()
```

数学上：

- ```math
  r(\theta) = \frac{\pi_\theta(a|s)}{\pi_{\theta_{old}}(a|s)} = \exp(\log\pi_\theta - \log\pi_{old})
  ```
- $r = 1$：新策略和旧策略完全一样；
- $r > 1$：新策略提高了这个动作的概率；
- $r < 1$：降低了这个动作的概率。

### 3.2 两个目标，取悲观值

函数内部先算未裁剪目标（[点击跳转到第768行](../simple_ppo/ppo.py#L768)）：

```python
unclipped_pg_obj = minibatch_advantages * probability_ratio
```

$$
L^{PG} = r \cdot A
$$

再算裁剪目标（[点击跳转到第775行](../simple_ppo/ppo.py#L775)）：

```python
clipped_pg_obj = minibatch_advantages * torch.clamp(
    probability_ratio,
    1 - self.surrogate_clip_threshold,
    1 + self.surrogate_clip_threshold,
)
```

$$
L^{CLIP\_raw} = \operatorname{clip}(r, 1-\epsilon, 1+\epsilon) \cdot A
$$

最后取两者的最小值再取负（[点击跳转到第792行](../simple_ppo/ppo.py#L792)）：

$$
L^{CLIP} = -\mathbb{E}[\min(rA,\; \operatorname{clip}(r,1-\epsilon,1+\epsilon)A)]
$$

其中 $\epsilon$ 就是 `surrogate_clip_threshold`，默认 0.2，即把 ratio 限制在 `[0.8, 1.2]`。

### 3.3 分情况理解 min 为什么是"安全锁"

**情况一：$A > 0$（好动作，想提高它的概率）**

- 未裁剪项 $rA$ 随 r 增大而增大，理论上可以无限奖励；
- 裁剪项在 $r > 1.2$ 后被钉死在 $1.2A$；
- 取 min 后，r 超过 1.2 就不再有任何额外收益——**好动作也不允许一步涨太多**。

**情况二：$A < 0$（差动作，想降低它的概率）**

- 注意 A 是负数，r 越小（越压这个动作），$rA$ 反而越大（负得越少）；
- 裁剪项在 $r < 0.8$ 后被钉死；
- 取 min 后，r 低于 0.8 就不再继续奖励——**压动作同样不允许一步压太狠**。

两种方向都被限制，这就是"信任域"思想：**每次只允许在旧策略附近做小步调整。**

## 4. 第二项：熵奖励

熵在 minibatch 里的计算（[点击跳转到第694行](../simple_ppo/ppo.py#L694)）：

```python
entropy_loss = entropy.mean()
```

熵的公式：

$$
H = -\sum_i p_i \log p_i
$$

- 概率越均匀，熵越大（最大为 $\log K$）；
- 概率越集中，熵越小（某个动作概率为 1 时熵为 0）。

注意总损失里它前面是**减号**：优化器做的是最小化 loss，减去熵等价于**最大化熵**，迫使策略保持随机性、持续探索，避免过早收敛到"只会一个动作"。把系数设为 0（如 HalfCheetah 配置）就关闭这项。

## 5. 第三项：价值损失 $L^{VF}$

对应函数：[点击跳转到第796行](../simple_ppo/ppo.py#L796)。

### 5.1 为什么需要它

critic 要回答"状态 s 未来大概能拿多少回报"，训练目标就是 GAE 算出的 `returns`（$R = A + V_{old}$）。让预测值逼近 R，本质是回归问题，所以用平方误差。

### 5.2 未裁剪版本

关闭裁剪时（[点击跳转到第868行](../simple_ppo/ppo.py#L868)）：

$$
L^{VF} = 0.5 \cdot \mathbb{E}[(V_\theta(s) - R)^2]
$$

0.5 只是为了和平方求导后的因子 2 抵消，不影响优化方向。

### 5.3 裁剪版本（默认开启）

先算未裁剪误差（[点击跳转到第836行](../simple_ppo/ppo.py#L836)）：

```python
unclipped_vf_loss = (new_value - computed_returns[minibatch_indices]) ** 2
```

再把"新价值相对旧价值的变化量"裁剪（[点击跳转到第841行](../simple_ppo/ppo.py#L841)）：

```python
clipped_value_diff = torch.clamp(
    new_value - previous_value_estimates[minibatch_indices],
    -self.surrogate_clip_threshold,
    self.surrogate_clip_threshold,
)
clipped_value = previous_value_estimates[minibatch_indices] + clipped_value_diff
clipped_vf_loss = (clipped_value - computed_returns[minibatch_indices]) ** 2
```

最后取 **max**（[点击跳转到第858行](../simple_ppo/ppo.py#L858)）：

$$
L^{VF} = 0.5 \cdot \mathbb{E}[\max((V_\theta-R)^2,\;(V_{clipped}-R)^2)]
$$

### 5.4 为什么策略取 min、价值取 max

两者都在选"悲观值"，但悲观的方向相反：

- 策略项是**奖励/回报**，悲观 = 选更小的奖励 → min；
- 价值项是**误差**，悲观 = 选更大的误差 → max。

价值裁剪防止 critic 单步漂移过大，但如果新价值确实离目标很远，max 会保留那个大误差、不会被裁剪掩盖，保证 critic 最终仍能学到位。

## 6. 损失计算前后的两个关键处理

### 6.1 优势归一化（在算策略损失之前）

[点击跳转到第678行](../simple_ppo/ppo.py#L678)：

```python
minibatch_advantages = (minibatch_advantages - minibatch_advantages.mean()) / \
                       (minibatch_advantages.std() + 1e-8)
```

归一化后优势均值为 0、标准差为 1，让策略损失的尺度在不同环境间保持稳定，是 PPO 的标准操作。

### 6.2 梯度裁剪（在 backward 之后、step 之前）

[点击跳转到第708行](../simple_ppo/ppo.py#L708)：

```python
nn.utils.clip_grad_norm_(self.agent.parameters(), self.max_grad_norm)
```

注意区分：**损失裁剪（clip 目标函数）限制的是"更新意愿"，梯度裁剪限制的是"实际梯度大小"**，两者是两道独立的安全锁。

完整的单步更新四件套在 [点击跳转到第705行](../simple_ppo/ppo.py#L705)：`zero_grad → backward → clip_grad_norm → optimizer.step`。

## 7. 用监控指标判断损失是否健康

`update_policy` 末尾返回的统计量（[点击跳转到第730行](../simple_ppo/ppo.py#L730)）：

| 指标                   | 含义                                                                 | 健康参考                                                |
| ---------------------- | -------------------------------------------------------------------- | ------------------------------------------------------- |
| `clipping_fractions` | 被裁剪的样本比例，[点击跳转到第666行](../simple_ppo/ppo.py#L666)      | 长期接近 0 说明更新太保守；长期很高（>0.3）说明步长太大 |
| `approx_kl`          | 新旧策略的近似 KL，[点击跳转到第662行](../simple_ppo/ppo.py#L662)     | 缓慢增大正常；骤增说明策略跑飞，可配合 target_kl 早停   |
| `explained_variance` | critic 解释回报的程度，[点击跳转到第723行](../simple_ppo/ppo.py#L723) | 应逐步上升接近 1；长期为负说明价值函数没学到东西        |
| `entropy_loss`       | 策略随机性                                                           | 缓慢下降正常；骤降到 0 说明探索过早消失                 |

## 8. 常见疑问速查

1. **为什么总损失里熵是减号、另外两项是加号？** 因为最小化 loss 时，减熵 = 最大化熵（探索）；另外两项是要最小化的成本。
2. **策略和价值裁剪用的是同一个 ε 吗？** 是，都用 `surrogate_clip_threshold`（默认 0.2）。
3. **actor 和 critic 是一起更新的吗？** 是，总损失对整个 agent 的参数反向传播；但价值损失只影响 critic 路径、策略损失只影响 actor 路径，因为两条网络独立。
4. **为什么不直接用监督学习的交叉熵？** 策略损失的权重是优势 A 而非 0/1 标签，且需要 ratio 做重要性采样，这是 RL 与监督分类的根本区别。

## 9. 小结

- PPO 损失 = **裁剪策略损失 − 熵系数 × 熵 + 价值系数 × 裁剪价值损失**；
- 灵魂是两道裁剪：策略裁剪（min，限制概率变化）与价值裁剪（max，限制价值漂移），共同把每次更新锁在旧策略附近；
- 再加上优势归一化和梯度裁剪，一共四重稳定手段；
- 读代码时沿 `ratio → 两个 PG 项 → min → 两个 VF 项 → max → 总损失组装` 的顺序，对照本笔记的行号链接走一遍即可。
