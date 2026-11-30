
# 什么是 bootstrap（自举）

在强化学习里，**bootstrap** 指用**价值函数的估计值**去更新**另一个价值估计**，而不是等真正的回报完全算出来再更新。简单说：**用"估计"来更新"估计"**。

这个词借自统计学里的"bootstrap"（用自身样本估计自身），在 RL 里最典型出现在**时序差分（TD）**方法中。

## 用公式直观理解

TD 的目标（target）是：

```
target = r + γ · V(s')
```

这里 `V(s')` 是**下一状态的估计价值**，它本身也是一个估计值，还没有变成真实回报。用这个 target 去更新当前状态的价值：

```
V(s) ← V(s) + α · (target − V(s))
```

注意 target 里含 `V(s')`——这就是 bootstrap：**拿下一步的价值估计来更新当前步的价值估计**。对比之下，蒙特卡洛方法要等整个回合结束、拿到真实累计回报 `G_t` 后才更新，不 bootstrap。

## 回到你之前的截断问题

这就是为什么 `truncated` 和 `terminated` 要分开处理。计算 TD 目标时：

```python
# terminated（真正结束）：下一状态没有未来，不能 bootstrap
target = reward

# truncated（时间到被截断）：下一状态仍然有效，应当 bootstrap
target = reward + γ * V(next_observation)
```

CartPole 撑到 500 步上限时，杆子其实还没倒，`next_observation` 是一个**真实且有未来价值**的状态。此时回合结束只是"外部时间限制"造成的，不代表任务自然终止。如果粗暴地把它当成真正结束、不 bootstrap，就等于人为告诉价值网络"到 500 步时未来价值为 0"，这会**低估**那些接近步数上限的状态价值，引入偏差。

所以正确做法是：`truncated=True` 时仍然用 `V(next_observation)` 做 bootstrap，把"时间到"当成一次普通的状态转移来估值；只有 `terminated=True`（任务真的终结）时才切断 bootstrap。

## 一句话总结

- **bootstrap** = 用下一状态的**估计价值** `V(s')` 参与当前状态的更新目标。
- `terminated` → 不 bootstrap（未来确实没有了）。
- `truncated` → 要 bootstrap（未来还在，只是被时间截断了）。

这也是 Gymnasium 把 `done` 拆成 `terminated` 和 `truncated` 两个标志的核心原因之一。
