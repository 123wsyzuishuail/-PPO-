# Categorical 分类分布学习笔记（配合 agent.py）

> 对应代码：`simple_ppo/agent.py` 中的 `DiscreteAgent`。项目导入语句在 [点击跳转到第8行](../simple_ppo/agent.py#L8)。

## 1. 一句话理解 Categorical 是什么

**Categorical（分类分布）表示"一次随机试验，有 K 个互斥类别，每个类别各有一个概率"的离散概率分布。**

生活中的例子：

- 掷一个不均匀的骰子：6 个类别，每个面朝上的概率加起来等于 1；
- 餐厅转盘抽奖：指针停在哪个奖项上。

在强化学习里，它专门用来描述**离散动作空间下的策略** π(a|s)：

- actor 网络针对当前状态输出 K 个动作各自的"倾向分数"；
- `Categorical` 把这些分数变成一个合法的概率分布，之后就能从中采样动作、计算动作的对数概率。

注意区分两个容易混淆的东西：

| 概念                                | 作用                                                           | 归属      |
| ----------------------------------- | -------------------------------------------------------------- | --------- |
| `gym.spaces.Discrete(n)`          | 描述动作空间"长什么样"：有几个合法动作、编号范围               | Gymnasium |
| `torch.distributions.Categorical` | 描述策略在这些动作上的**概率分布**：每个动作被选中的概率 | PyTorch   |

前者是"菜单上有几道菜"，后者是"你点每道菜的概率分别是多少"。

## 2. 两种创建方式

### 2.1 用 logits 创建（项目采用的方式）

`logits` 是 actor 网络的**原始输出**，是未归一化的实数（可正可负、和不需要为 1）。`Categorical` 内部会自动做 softmax 把它转成概率：

```
probs = softmax(logits)
```

项目中的写法：[点击跳转到第102行](../simple_ppo/agent.py#L102)

```python
def get_action_distribution(self, observation):
    logits = self.actor(observation)   # 形状 (batch_size, 动作个数)
    return Categorical(logits=logits)  # 直接把 logits 交给它
```

### 2.2 用 probs 创建

也可以直接传入已经归一化、和为 1 的概率：

```python
probs = torch.tensor([[0.6590, 0.2424, 0.0986]])
dist = Categorical(probs=probs)
```

两种方式数学上等价，但**不能同时传 logits 和 probs**。项目选择 logits 方式，是因为网络直接输出的就是 logits，少一步手动 softmax，且数值稳定性由 PyTorch 内部保证。

## 3. 核心 API 一览

| API                   | 作用                                       | 项目中的位置                                    |
| --------------------- | ------------------------------------------ | ----------------------------------------------- |
| `.sample()`         | 按概率随机采样一个动作，返回动作的整数索引 | [点击跳转到第108行](../simple_ppo/agent.py#L108) |
| `.log_prob(action)` | 返回指定动作的**对数概率** log π(a  | s)                                              |
| `.entropy()`        | 返回分布的熵，衡量随机性大小               | [点击跳转到第115行](../simple_ppo/agent.py#L115) |
| `.probs`            | 查看 softmax 后的概率张量                  | —                                              |
| `.logits`           | 查看原始 logits 张量                       | —                                              |

## 4. 项目中的完整使用链路

### 4.1 第一步：actor 网络输出 logits

`DiscreteAgent` 的 actor 是一个 MLP，最后一层输出维度等于动作个数 `envs.single_action_space.n`：[点击跳转到第96行](../simple_ppo/agent.py#L96)

```python
self.actor = nn.Sequential(
    ...
    layer_init(nn.Linear(64, envs.single_action_space.n), std=0.01),
)
```

注意最后一层没有接 Softmax——因为 `Categorical(logits=...)` 会处理，**手动再接一次 softmax 反而会出错**。

### 4.2 第二步：采样阶段构造分布并采样

[点击跳转到第106行](../simple_ppo/agent.py#L106)

```python
def sample_action_and_compute_log_prob(self, observations):
    action_dist = self.get_action_distribution(observations)
    action = action_dist.sample()          # 得到动作索引，如 tensor(2)
    log_prob = action_dist.log_prob(action) # 该动作的对数概率
    return action, log_prob
```

这一步发生在 `collect_rollouts` 与环境交互时，采样出的动作被送去 `env.step()`，同时保存旧 log_prob，供后面 PPO 计算概率比使用。

### 4.3 第三步：更新阶段重新计算 log_prob 和 entropy

[点击跳转到第112行](../simple_ppo/agent.py#L112)

```python
def compute_action_log_probabilities_and_entropy(self, observations, actions):
    action_dist = self.get_action_distribution(observations)
    log_prob = action_dist.log_prob(actions)  # 用"当前新策略"重新评估旧动作
    entropy = action_dist.entropy()
    return log_prob, entropy
```

为什么要重新构造一次分布？因为 PPO 更新时网络权重已经在变，需要用**新策略**对之前采集的动作重新算 log_prob，再和采样时保存的旧 log_prob 组成概率比 `r = exp(log_prob_new − log_prob_old)`。

## 5. 为什么强化学习离不开 log_prob

策略梯度定理指出，策略的梯度形如：

```
∇J = E[ ∇log π(a|s) · A(s,a) ]
```

也就是说，算法需要对"动作的对数概率"求导，再乘以优势 A 来决定更新方向：（梯度 `∇log π(a|s)` 的定义就是"函数 `log π(a|s)` 增长最快的方向"）

- 优势为正的动作：提高它的 log_prob（以后多做）；
- 优势为负的动作：降低它的 log_prob（以后少做）。

两个常见疑问：

1. **为什么用对数概率而不是直接用概率？** 对数把概率的**连乘变成连加**，且 log 在概率接近 0 时数值更稳定，是概率建模的标准做法。
2. **`.sample()` 不可导，梯度怎么回传？** 采样动作本身确实不可导，但不需要它可导——梯度是通过 `log_prob` 这条路径回传到网络的，`log_prob` 的结果保留着完整计算图。

## 6. entropy（熵）有什么用

熵的公式：

```
H = − Σ p_i · log(p_i)
```

- 概率越**均匀**（不确定），熵越大；
- 概率越**集中**在某个动作上（确定），熵越小；
- 两种极端：完全均匀时熵最大，某个动作概率为 1 时熵为 0。

PPO 在总损失里加入熵奖励（`entropy_loss_coefficient`），鼓励策略**保持一定随机性**，**避免过早变成"只会一个动作"而陷入局部最优**。

## 7. 可运行的最小示例

下面代码不依赖项目，可以直接运行，把每个 API 的结果打印出来对照：

```python
import torch
from torch.distributions.categorical import Categorical

# 1. 用 logits 构造分布
logits = torch.tensor([[2.0, 1.0, 0.1]])
dist = Categorical(logits=logits)

# 2. 查看 softmax 后的概率（约为 0.6590 / 0.2424 / 0.0986）
print(dist.probs)

# 3. 采样动作
action = dist.sample()
print("采样到的动作:", action)

# 4. 该动作的对数概率
print("log_prob:", dist.log_prob(action))

# 5. 分布的熵（约为 0.847）
print("entropy:", dist.entropy())

# 6. 验证：logits 方式与 probs 方式等价
dist2 = Categorical(probs=torch.softmax(logits, dim=-1))
print(torch.allclose(dist.probs, dist2.probs))   # True
```

## 8. 常见疑问与注意事项

1. **logits 需要先自己 softmax 吗？** 不需要。传入已 softmax 的结果会被再处理一次，导致概率错误。
2. **批量维度怎么理解？** 输入形状通常是 `(batch_size, K)`，`sample()` 返回 `(batch_size,)`，即每个样本独立采样一个动作。
3. **和 `nn.CrossEntropyLoss` 什么关系？** 分类任务里的交叉熵损失，内部等价于"logits → log_softmax → 与真实类别算 NLL"，和 Categorical 共享同一套 logits 建模逻辑，只是监督学习用标签、强化学习用优势加权。
4. **和 `ContinuousAgent` 里的 `Normal` 对比：**

| 对比项   | 离散：Categorical  | 连续：Normal              |
| -------- | ------------------ | ------------------------- |
| 动作类型 | 整数索引（0~K−1） | 实数向量                  |
| 网络输出 | K 个 logits        | 均值 mean + 可学习 logstd |
| log_prob | 直接取值           | 各维度求和 `.sum(1)`    |

## 9. 小结

- Categorical 是离散动作策略 π(a|s) 的概率分布实现，输入 logits，内部自动 softmax；
- 三个核心方法：`sample()` 选动作、`log_prob()` 供策略梯度更新、`entropy()` 鼓励探索；
- 读项目代码时抓住一条主线：**actor 出 logits → Categorical 成分布 → 采样与环境交互 → 更新时用新分布重算 log_prob/entropy**；
- 配合第 7 节的最小示例动手跑一遍，再点行号链接回 `agent.py` 对照，理解最快。
