# 什么是接口

结合你一直在看的 PPO、Gymnasium 这些内容，“接口”这个词在这里可以理解成一句大白话：**事先约定好的一套“怎么用我”的规矩**。

### 用生活例子理解

你去奶茶店点单，店员不会问你“你用什么语言描述甜度”。店里有固定的规矩：甜度只能选“无糖/三分/五分/七分/全糖”。这个**菜单格式**就是一种接口——它规定了顾客怎么提需求、店员怎么接需求，双方不用临时商量。

在编程里，接口就是**调用方和被调用方之间的契约**：我提供哪些方法、每个方法叫什么名字、要传什么参数、返回什么，都提前定好。你不需要知道它内部怎么实现，只要按规矩调用就行。

### 对应到你正在学的东西

**Gymnasium 就是一个接口标准**。它规定：任何强化学习环境，都必须有 `reset()` 和 `step(action)` 这两个方法，并且 `step` 必须返回 `(obs, reward, terminated, truncated, info)` 这五样东西。

所以你的 PPO 代码里写的是：

```python
obs, reward, terminated, truncated, info = env.step(action)
```

这段代码**不关心** `env` 背后是 CartPole 还是月球着陆器，它只认这个返回格式。这就是接口的价值：**算法和环境解耦**，换个环境不用改算法代码。

### 再往前联系一步

你之前问的 `abc.ABC` 和 `@abstractmethod`，就是 Python 里**定义接口**的一种工具。它强制子类必须实现约定的方法，相当于把“菜单”写死，防止有人交出一个没有 `step` 方法的环境。

一句话总结：**接口 = 约定好的调用方式，让两边各干各的、还能对上号。**

# **Gymnasium接口**

你看到的 **Gymnasium** 是强化学习领域的一个**环境接口标准**，也是 OpenAI Gym 的官方继任者。它本身不是一个算法库，而是定义了智能体与环境交互的“规矩”，让不同的算法（如 PPO、SAC）能通用地跑在各种环境上。

### 核心作用：统一“插座”标准

Gymnasium 的核心是规定了所有强化学习环境必须提供一套标准的 Python 接口。这样一来，你写的算法代码或用的 Stable-Baselines3 等库，只要按这个标准来，就能无缝切换不同的环境（比如从“倒立摆”换到“月球着陆器”），不用改训练逻辑。

### 最关键的几个概念

结合你正在看的 PPO 代码，理解下面几点就够了：

1. **导入方式**：代码里通常写 `import gymnasium as gym`。
2. **创建环境**：用 `gym.make("CartPole-v1")` 就能得到一个标准的“倒立摆”环境。
3. **核心交互循环**：这是你读 PPO 代码时最常看到的模式：
   * **重置**：`obs, info = env.reset(seed=...)` 开始新回合，返回初始观测。
   * **执行动作**：`obs, reward, terminated, truncated, info = env.step(action)` 走一步。
   * **关键变化**：老版 Gym 只返回一个 `done`，Gymnasium 把它拆成了 **`terminated`**（任务完成/失败，真的结束了）和 **`truncated`**（因时间限制等外部原因被截断）。这对 PPO 计算价值函数很重要，代码里通常用 `done = terminated or truncated` 来判断是否结束。
4. **空间定义**：`env.action_space` 和 `env.observation_space` 告诉你的算法，动作和观测的格式、范围是什么（离散还是连续）。

---

# Gymnasium 系统学习笔记（配合 simple-ppo 项目）

> 本项目锁定的版本是 `gymnasium==0.29.1`（见 `pyproject.toml`）。下面每个知识点都尽量挂到项目真实代码，点击行号链接即可对照。

## 1. Gymnasium 是什么、从哪里来

- **前身**：OpenAI 在 2016 年开源的 Gym，长期是强化学习环境的事实标准；后来 OpenAI 停止维护，2022 年起由 Farama Foundation 接管，更名为 **Gymnasium**。
- **它不做什么**：它不提供 PPO、DQN 这类训练算法，只负责"环境"这一侧——接收动作、更新内部状态、返回观测和奖励。
- **它做什么**：提供一整套标准环境（经典控制、MuJoCo 机器人控制、Atari 游戏等）和统一 API，让算法代码与具体环境解耦。
- 项目里的导入语句：[点击跳转到第6行](../simple_ppo/main.py#L6)。

安装方式（对应本项目）：

```bash
pip install gymnasium==0.29.1          # 基础包
pip install "gymnasium[classic-control]" # CartPole 等经典控制环境（需要 pygame）
pip install "gymnasium[mujoco]"        # HalfCheetah 等 MuJoCo 连续控制环境
```

## 2. 最小可用示例：一个完整的交互循环

下面是不依赖项目、可以直接运行的最小例子，先建立感性认识：

```python
import gymnasium as gym

# 1. 创建环境
env = gym.make("CartPole-v1")

# 2. 重置环境，拿到初始观测。reset 返回 (observation, info) 二元组，obs是观测。info是辅助信息字典
obs, info = env.reset(seed=1)

# 3. 交互循环
for _ in range(200):
    action = env.action_space.sample()          # 随机采样一个合法动作
    obs, reward, terminated, truncated, info = env.step(action)  # 执行一步
    if terminated or truncated:                 # 回合结束（真终止或被截断）
        obs, info = env.reset()                 # 手动开启新回合

env.close()
```

项目中对应的真实写法：

- 重置环境（带 seed 保证可复现）：[点击跳转到第284行](../simple_ppo/ppo.py#L284)
- 执行一步、接收五元组：[点击跳转到第351行](../simple_ppo/ppo.py#L351)

## 3. 核心 API 详解

### 3.1 `gym.make()`：按 ID 创建环境

环境 ID 是一个字符串，命名规律为 `名称-版本号`，例如 `CartPole-v1`、`HalfCheetah-v4`。常用关键字参数：

- `render_mode`：设置渲染方式。`"human"` 会弹窗可视化，`"rgb_array"` 返回图像帧（用于录视频）；不设置则不渲染。
- 项目中创建普通环境与渲染环境的分支：[点击跳转到第27行](../simple_ppo/main.py#L27) 和 [点击跳转到第30行](../simple_ppo/main.py#L30)

### 3.2 `reset()`：开启新回合

```python
observation, info = env.reset(seed=None, options=None)
```

- **返回二元组**：初始观测 `observation` + 辅助信息字典 `info`。
- `seed`：固定随机数种子，让每次重置结果可复现。
- 注意：老版本 Gym 的 `reset` 只返回一个观测，这是常见的版本踩坑点。
- 项目中的调用：[点击跳转到第284行](../simple_ppo/ppo.py#L284)；评估代码中也有一处：[点击跳转到第144行](../simple_ppo/main.py#L144)

### 3.3 `step(action)`：执行一个动作（最核心）

```python
observation, reward, terminated, truncated, info = env.step(action)
```

五个返回值逐一理解：

| 返回值          | 含义                                                                   |
| --------------- | ---------------------------------------------------------------------- |
| `observation` | 执行动作后环境的新观测                                                 |
| `reward`      | 这一步拿到的奖励（浮点数）                                             |
| `terminated`  | 是否**真正终止**：任务成功/失败、达到了环境自身定义的终点        |
| `truncated`   | 是否**被截断**：环境本身没结束，但因达到时间上限等外部原因被打断 |
| `info`        | 字典，装调试信息、额外统计等                                           |

项目中接收五元组的代码：[点击跳转到第351行](../simple_ppo/ppo.py#L351)

### 3.4 重点：`terminated` 和 `truncated` 为什么要分开

这是 Gymnasium 相对老版 Gym 最重要的设计变化，直接影响 PPO 的价值估计：

- **terminated（真终止）**：后续没有"下一个状态"了，GAE 计算时不能再 bootstrap，优势递推到此截断。
- **truncated（截断）**：比如 CartPole 撑到 500 步时间上限，杆子其实没倒，下一个状态依然有价值，应当继续 [bootstrap](bootstrap.md)
- 项目里只把 `terminations` 送进 GAE 的终止标记，而忽略 `truncations`，注释写得很清楚：[点击跳转到第357行](../simple_ppo/ppo.py#L357)，具体赋值在 [点击跳转到第360行](../simple_ppo/ppo.py#L360)

判断"这一回合是否结束"时，两者是或的关系：`done = terminated or truncated`。

### 3.5 `render()` 与 `close()`

- `render()`：按 `render_mode` 渲染画面；项目里没有直接调用，而是通过 `RecordVideo` wrapper 自动录制。
- `close()`：释放环境资源。项目训练结束时统一关闭：[点击跳转到第341行](../simple_ppo/main.py#L341)

## 4. Space：动作空间与观测空间

每个环境都有两个 Space 对象，告诉算法"能输出什么动作、会收到什么形状的观测"：

- `env.observation_space`：观测空间
- `env.action_space`：动作空间

常见 Space 类型：

| 类型                      | 含义                               | 典型属性/方法                   |
| ------------------------- | ---------------------------------- | ------------------------------- |
| `Discrete(n)`           | 离散空间，n 个整数动作 `0 ~ n-1` | `.n` 动作个数                 |
| `Box(low, high, shape)` | 连续多维空间，每个维度有上下界     | `.shape`、`.low`、`.high` |
| `MultiDiscrete`         | 多个独立离散动作的组合             | `.nvec`                       |
| `MultiBinary(n)`        | n 个 0/1 变量                      | `.n`                          |
| `Dict` / `Tuple`      | 把多个空间组合成结构化空间         | 嵌套访问                        |

所有 Space 都支持 `.sample()` 随机采样一个合法值。

项目中的真实用法（注意用的是向量化环境的 `single_*` 版本）：

- 取观测维度来定义网络输入层：[点击跳转到第82行](../simple_ppo/agent.py#L82)
- 取离散动作个数 `.n` 来定义 actor 输出层：[点击跳转到第96行](../simple_ppo/agent.py#L96)
- 取连续动作维度 `.shape` 来定义均值网络输出层：[点击跳转到第140行](../simple_ppo/agent.py#L140)
- 用 `isinstance` 断言空间类型（`gym.spaces.Discrete` / `gym.spaces.Box`）：[点击跳转到第83行](../simple_ppo/main.py#L83) 和 [点击跳转到第93行](../simple_ppo/main.py#L93)

## 5. Wrappers：包装器（装饰器模式）

### 5.1 原理

Wrapper 把一个环境"包"起来，对外仍保持同样的 `reset/step` 接口，但可以在中间偷偷做额外处理——改写观测、裁剪奖励、记录统计、录制视频等。这是典型的**装饰器模式**：

- 每个 wrapper 内部用 `self.env` 指向被它包装的那个环境；
- 可以一层套一层，形成一条 wrapper 链；
- 算法完全感知不到差异，因为接口没变。

### 5.2 项目离散环境用到的 wrapper

构造函数：[点击跳转到第24行](../simple_ppo/main.py#L24)

- `RecordVideo`：把 `rgb_array` 帧自动存成视频文件，只在第 0 个环境、且开启录屏时使用：[点击跳转到第28行](../simple_ppo/main.py#L28)
- `RecordEpisodeStatistics`：自动统计每个回合的回报 `r`、长度 `l`、耗时 `t`，放进 info 的 `episode` 字段：[点击跳转到第32行](../simple_ppo/main.py#L32)

### 5.3 项目连续环境用到的 wrapper（重点，一整套）

构造函数：[点击跳转到第40行](../simple_ppo/main.py#L40)，按包装顺序理解：

1. `FlattenObservation`：把 Dict 等结构化观测展平成一维向量：[点击跳转到第47行](../simple_ppo/main.py#L47)
2. `RecordEpisodeStatistics`：回合统计：[点击跳转到第50行](../simple_ppo/main.py#L50)
3. `ClipAction`：把网络输出的动作裁剪到动作空间合法范围内：[点击跳转到第51行](../simple_ppo/main.py#L51)
4. `NormalizeObservation`：用运行中的均值/方差对观测做在线归一化：[点击跳转到第52行](../simple_ppo/main.py#L52)
5. `TransformObservation`：把归一化后的观测再裁剪到 `[-10, 10]`，防止极端值：[点击跳转到第53行](../simple_ppo/main.py#L53)
6. `NormalizeReward`：基于折扣回报的运行方差归一化奖励，稳定不同环境的奖励尺度：[点击跳转到第54行](../simple_ppo/main.py#L54)
7. `TransformReward`：把奖励裁剪到 `[-10, 10]`：[点击跳转到第55行](../simple_ppo/main.py#L55)

### 5.4 如何沿 wrapper 链找到某一层

项目提供了一个工具函数，循环访问 `env.env` 向下找，直到发现 `NormalizeObservation` 那一层（用于把训练环境的归一化统计量迁移给评估环境）：[点击跳转到第61行](../simple_ppo/main.py#L61)，关键的"向下走一层"在 [点击跳转到第68行](../simple_ppo/main.py#L68)



用一个具体数字的例子走一遍。设定三层包装器 + 一个底层环境，每层只做一件事：

### 设定

```
外层 TransformObservation  ：obs = clip(obs, -10, 10)   （只处理观测）
  └─ 中层 NormalizeObservation ：obs = obs / 10          （只处理观测）
       └─ 内层 ClipAction     ：action = clip(action, -1, 1) （只处理动作）
            └─ 底层原始环境   ：obs = action * 200, reward = action
```

注意：**没有一个包装器同时处理动作和观测**，这样能看清顺序。

### 用户调用最外层：`outer.step(2.0)`

**去程（动作往下传）**

| 步骤 | 谁                            | 收到       | 做了什么                                        | 传给谁   |
| ---- | ----------------------------- | ---------- | ----------------------------------------------- | -------- |
| 1    | 用户                          | —         | 调用 `outer.step(2.0)`                        | → outer |
| 2    | outer（TransformObservation） | action=2.0 | 不处理动作，直接转发                            | → mid   |
| 3    | mid（NormalizeObservation）   | action=2.0 | 不处理动作，直接转发                            | → inner |
| 4    | inner（ClipAction）           | action=2.0 | **裁剪：2.0 → 1.0**                      | → core  |
| 5    | core（原始环境）              | action=1.0 | **真正交互**：obs=1.0*200=200, reward=1.0 | 返回     |

到第 5 步，**环境只真正交互了一次**，产生原始结果 `(200, 1.0, False, False, {})`。

**回程（观测/奖励往上返）**

| 步骤 | 谁                            | 收到的五元组        | 做了什么                                 | 返回给谁                               |
| ---- | ----------------------------- | ------------------- | ---------------------------------------- | -------------------------------------- |
| 5'   | core                          | —                  | 产生原始结果                             | 返回 `(200, 1.0, F, F, {})` 给 inner |
| 6    | inner（ClipAction）           | `(200, 1.0, ...)` | 不处理观测/奖励，原样返回                | 返回 `(200, 1.0, ...)` 给 mid        |
| 7    | mid（NormalizeObservation）   | `(200, 1.0, ...)` | **观测归一化：200 / 10 = 20**      | 返回 `(20, 1.0, ...)` 给 outer       |
| 8    | outer（TransformObservation） | `(20, 1.0, ...)`  | **观测裁剪：clip(20,-10,10) = 10** | 返回 `(10, 1.0, ...)` 给用户         |

最终用户拿到 `(10, 1.0, False, False, {})`。

### 看两个顺序

**动作**：`2.0`（用户）→ outer 不处理 → mid 不处理 → inner 裁成 `1.0` → core。顺序是 **outer → mid → inner → core**，即**外层到内层**。

**观测**：`200`（core 原始）→ inner 不处理 → mid 除以 10 得 `20` → outer 裁到 `10` → 用户。顺序是 **core → inner → mid → outer**，即**内层到外层**。

### "每层都返回五元组"到底指什么

看回程：core 返回了 `(200,...)`，inner 返回了 `(200,...)`，mid 返回了 `(20,...)`，outer 返回了 `(10,...)`。**每层都返回了一个五元组**——这是真的。但它们不是四个独立的结果，而是**同一次交互结果被逐层加工后的快照**：

```
core 产生 200
  → inner 原样返回 200     （inner 的"返回"）
    → mid 加工成 20        （mid 的"返回"）
      → outer 加工成 10    （outer 的"返回"，用户拿到这个）
```

返回是**嵌套**的：`core.step` 的 `return` 先发生，它的返回值成为 `inner.step` 里的局部变量 `obs`；`inner.step` 的 `return` 又成为 `mid.step` 的局部变量……所以**内层先返回、外层后返回**，观测自然被内层先加工、外层后加工。

而动作没有"返回"，它只在调用链**下行**时被各层顺手改一下（`inner` 把 2.0 改成 1.0 再往下传），所以是外层先看到、内层后看到。

### 一句话

- **交互次数**：只有 core 真正交互 1 次。
- **每层返回五元组**：是嵌套调用的返回值，内层先返回、外层后返回。
- **动作处理外→内**：去程顺手改。
- **观测/奖励处理内→外**：回程逐层加工。
- 两者方向相反，不是两条规则，而是"去程下行、回程上行"这一个结构的两面。



## 6. Vector Env：向量化环境

### 6.1 为什么需要向量化

PPO 样本消耗量大，一个个环境串行跑很慢。把多个独立环境打包，一次 `step` 同时推进所有环境、批量返回数据，GPU/CPU 都能并行处理。

### 6.2 `SyncVectorEnv`：构造方式

`SyncVectorEnv` 接收的不是环境对象，而是**一组无参的环境构造函数**（工厂闭包），它内部自己逐个调用创建：

- 离散环境的构造：[点击跳转到第76行](../simple_ppo/main.py#L76)
- 连续环境的构造：[点击跳转到第86行](../simple_ppo/main.py#L86)
- 统一入口 `create_envs`：[点击跳转到第74行](../simple_ppo/main.py#L74)

补充：Gymnasium 还有 `AsyncVectorEnv`，用多进程真正并行执行环境；本项目用同步版本，逻辑更简单、便于调试。

### 6.3 向量化环境的关键属性

- `num_envs`：内部环境数量，项目中据此计算 batch 大小：[点击跳转到第171行](../simple_ppo/ppo.py#L171)
- `single_observation_space` / `single_action_space`：单个子环境的空间（定义网络时用它，而不是整体的批量空间）
- `envs`：子环境对象列表，遍历 wrapper 链时用到：[点击跳转到第64行](../simple_ppo/main.py#L64)

### 6.4 批量维度与自动重置

- 普通环境 `step` 返回标量奖励；向量化环境返回的是长度为 `num_envs` 的数组，所有观测多出一个环境维度。
- **自动重置**：某个子环境回合结束后，下一次 `step` 返回的观测会自动变成新回合的初始观测，不需要手动 `reset`；结束回合的统计信息通过 `info["final_info"]` 传递。
- 项目读取自动重置后的回合统计：[点击跳转到第152行](../simple_ppo/main.py#L152)，从 `info["episode"]["r"]` 取回合回报：[点击跳转到第158行](../simple_ppo/main.py#L158)

## 7. 新旧 API 对照速查

| 对比项         | 老版 OpenAI Gym（<0.26）             | Gymnasium（本项目 0.29.1）                            |
| -------------- | ------------------------------------ | ----------------------------------------------------- |
| `reset` 返回 | `obs`                              | `(obs, info)`                                       |
| `step` 返回  | `(obs, reward, done, info)` 四元组 | `(obs, reward, terminated, truncated, info)` 五元组 |
| 结束标志       | 一个 `done`，不区分原因            | 拆成 `terminated` 与 `truncated`                  |
| 随机动作       | `action_space.sample()`            | 相同                                                  |
| 维护方         | OpenAI（已停止维护）                 | Farama Foundation                                     |

网上搜到的旧教程如果出现四元组写法，按上表换算即可。

## 8. 学习建议

1. 先把第 2 节的最小例子在本地跑通，亲手打印五个返回值看看。
2. 回到项目，按 `main.py → ppo.py 的 collect_rollouts → agent.py` 的顺序，把本笔记里的每个行号链接点一遍，确认"笔记概念 ↔ 项目代码"对得上。
3. 重点吃透两个难点：**terminated/truncated 的区别**（第 3.4 节）和 **wrapper 链**（第 5 节），这两处是读 PPO 源码时最容易卡住的地方。
4. 有余力可以尝试自己写一个简单 wrapper（比如对奖励乘以常数），继承 `gym.Wrapper`、重写 `step`，是理解装饰器模式最快的方式。
