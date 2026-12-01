import os
import random
import time
from functools import partial

import gymnasium as gym
import numpy as np
import torch
import torch.optim as optim
from func_to_script import script
#这个库是一个轻量级工具，用来把一个普通的 Python 函数直接变成一个可以在命令行运行的小脚本，目的就是省去手写 argparse 的麻烦

from agent import ContinuousAgent, DiscreteAgent
from ppo import PPO, PPOLogger


def set_seed(seed, torch_deterministic=True):#冻结随机种子
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = torch_deterministic


def make_discrete_env(env_id, idx, capture_video, run_name):#建立离散环境
    def create_configured_env():
        if capture_video and idx == 0:#只在第一个环境中捕获视频，避免重复录制
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)

        env = gym.wrappers.RecordEpisodeStatistics(env)#用 RecordEpisodeStatistics 
        # 包装器包裹环境，用于记录每回合（episode）的回报、长度等统计信息，通常存放在 info["episode"] 中。
        # r：本回合累计奖励（return）l：本回合步数（length）t：本回合耗时（time，秒）
        return env

    return create_configured_env


def make_continuous_env(env_id, idx, capture_video, run_name, gamma):#建立连续环境
    def create_configured_env():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        else:
            env = gym.make(env_id)
        env = gym.wrappers.FlattenObservation(
            env
        )  # deal with dm_control's Dict observation space
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.ClipAction(env)
        env = gym.wrappers.NormalizeObservation(env)
        env = gym.wrappers.TransformObservation(env, lambda obs: np.clip(obs, -10, 10))
        env = gym.wrappers.NormalizeReward(env, gamma=gamma)
        env = gym.wrappers.TransformReward(env, lambda reward: np.clip(reward, -10, 10))
        return env

    return create_configured_env


def _get_normalize_obs_wrapper(envs, env_num=0):
    """Walk the wrapper chain of a SyncVectorEnv sub-environment to find
    the NormalizeObservation wrapper and return it.遍历同步向量环境（SyncVectorEnv）子环境的包装器链，
    找到观测值归一化包装器（NormalizeObservation）并将其返回。"""
    env = envs.envs[env_num] #取出第 env_num 个子环境
    while env is not None:
        if isinstance(env, gym.wrappers.NormalizeObservation):
            return env
        env = getattr(env, "env", None)
    raise RuntimeError(
        f"NormalizeObservation wrapper not found in env {env_num}"
    )


def create_envs(env_id, num_envs, env_is_discrete, capture_video, run_name, gamma):#创建环境
    if env_is_discrete:
        envs = gym.vector.SyncVectorEnv(#同步向量化环境，允许同时运行多个环境实例
            [
                make_discrete_env(env_id, i, capture_video, run_name)
                for i in range(num_envs)
            ],
        )
        assert isinstance(
            envs.single_action_space, gym.spaces.Discrete#环境单动作空间，对于离散的就是discrete，连续的就是box
        ), "only discrete action space is supported"
    else:
        envs = gym.vector.SyncVectorEnv(
            [
                make_continuous_env(env_id, i, capture_video, run_name, gamma)
                for i in range(num_envs)
            ]
        )
        assert isinstance(
            envs.single_action_space, gym.spaces.Box
        ), "only continuous action space is supported"

    return envs


def load_and_evaluate_model(
    run_name,
    env_id,
    env_is_discrete,
    envs,
    num_envs,
    agent_class,
    device,
    model_path,
    gamma,
    capture_video,
):
    """加载一个已经训练好的模型（通常是你之前训练存盘的 .pt 权重），创建一个全新的独立环境，让模型在里面跑 10 局，并打印出每一局的得分，以此来验证这个模型到底学得怎么样"""
    # Run simple evaluation to demonstrate how to load and use a trained model 运行简单评估，演示如何加载并使用训练好的模型
    eval_episodes = 10
    eval_envs = create_envs(
        env_id=env_id,
        num_envs=1,
        env_is_discrete=env_is_discrete,
        capture_video=capture_video,
        run_name=f"{run_name}-eval",
        gamma=gamma,
    )

    if not env_is_discrete:
        # Transfer normalization stats from training envs to eval env.
        # Average the running mean/var across all training envs.
        train_rms_objects = [
            _get_normalize_obs_wrapper(envs, i).obs_rms for i in range(num_envs)
        ]
        eval_obs_wrapper = _get_normalize_obs_wrapper(eval_envs, 0)
        eval_obs_wrapper.obs_rms.mean = np.mean(
            [rms.mean for rms in train_rms_objects], axis=0
        )
        eval_obs_wrapper.obs_rms.var = np.mean(
            [rms.var for rms in train_rms_objects], axis=0
        )
        eval_obs_wrapper.obs_rms.count = sum(
            rms.count for rms in train_rms_objects
        )

    eval_agent = agent_class(eval_envs).to(device)
    eval_agent.load_state_dict(torch.load(model_path, map_location=device))
    eval_agent.eval()

    obs, _ = eval_envs.reset()
    episodic_returns = []
    while len(episodic_returns) < eval_episodes:
        actions, _ = eval_agent.sample_action_and_compute_log_prob(
            torch.Tensor(obs).to(device)
        )
        obs, _, _, _, infos = eval_envs.step(actions.cpu().numpy())

        if "final_info" in infos:
            for info in infos["final_info"]:
                if info and "episode" in info:
                    print(
                        f"Eval episode {len(episodic_returns)}, episodic return: {info['episode']['r']}"
                    )
                    episodic_returns.append(info["episode"]["r"])

    eval_envs.close()


@script
def run_ppo(
    env_id: str = "CartPole-v1",
    env_is_discrete: bool = True,
    num_envs: int = 4,
    total_timesteps: int = 500000,
    num_rollout_steps: int = 128,
    update_epochs: int = 4,
    num_minibatches: int = 4,
    learning_rate: float = 2.5e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    surrogate_clip_threshold: float = 0.2,
    entropy_loss_coefficient: float = 0.01,
    value_function_loss_coefficient: float = 0.5,
    normalize_advantages: bool = True,
    clip_value_function_loss: bool = True,
    max_grad_norm: float = 0.5,
    target_kl: float = None,
    anneal_lr: bool = True,
    rpo_alpha: float = None,
    seed: int = 1,
    torch_deterministic: bool = True,
    capture_video: bool = False,
    use_tensorboard: bool = False,
    save_model: bool = False,
):
    """
    Main function to run the PPO (Proximal Policy Optimization) algorithm.

    This function sets up the environment, creates the PPO agent, and runs the training process.
    It handles both discrete and continuous action spaces, and includes options for
    various PPO algorithm parameters and training configurations.
    运行PPO（近端策略优化）算法的主函数。
    
    该函数用于初始化环境、创建PPO智能体并启动训练流程。支持离散与连续动作空间，同时提供各类PPO算法参数以及训练配置项。
    Args:
        # Environment parameters
        env_id (str): Identifier for the Gymnasium environment to use.
        要使用的Gymnasium环境标识符。Gymnasium:强化学习领域的一个环境接口标准，也是 OpenAI Gym 的官方继任者。它本身不是一个算法库，而是定义了智能体与环境交互的“规矩”，让不同的算法（如 PPO、SAC）能通用地跑在各种环境上。
        
        env_is_discrete (bool): Whether the environment has a discrete action space.
        环境是否具备离散动作空间。
        num_envs (int): Number of parallel environments to run.
        num_envs (int)：要运行的并行环境数量。
        
        # Core training parameters
        total_timesteps (int): Total number of timesteps to run the training for. This is the number of interactions with the environment
        训练运行的总时间步长。即与环境交互的总次数
        num_rollout_steps (int): Number of steps to run in each environment per rollout.
        环境每次采样运行的步数。（ 在一次"采样—更新"循环里，每个并行环境各跑多少步，然后停下来做一次 PPO 更新。）
        update_epochs (int): Number of epochs to update the policy for each rollout.
        用于更新策略的迭代轮数。
        num_minibatches (int): Number of minibatches for each update.
        每次更新所用的小批量数量。
        total_timesteps                          ← 最外层：整个训练的总采样预算
│
├─ 外层循环：iteration（每次做一轮 rollout + update）
│   │   每轮采样量 = num_envs × num_rollout_steps
│   │
│   ├─ Rollout 阶段：跑 num_rollout_steps 步（每个环境）
│   │   收集 num_envs × num_rollout_steps 条数据 → buffer
│   │
│   └─ Update 阶段：
│       └─ 中层循环：epoch ∈ [1, update_epochs]      ← 同一批数据复用几轮
│           └─ 内层循环：minibatch ∈ [1, num_minibatches]  ← 每轮切成几批
│               └─ 一次 loss.backward() + optimizer.step()
│
└─ 循环直到累计采样步数 ≥ total_timesteps

        # Core PPO algorithm parameters
        learning_rate (float): Learning rate for the optimizer.
        gamma (float): Discount factor for future rewards.
        未来奖励的折扣系数。
        gae_lambda (float): Lambda parameter for Generalized Advantage Estimation.
        广义优势估计的λ参数。
        surrogate_clip_threshold (float): Clipping parameter for the surrogate objective.
        替代目标的裁剪参数。

        # Loss function coefficients
        entropy_loss_coefficient (float): Coefficient for the entropy term in the loss.
        损失函数中熵项的系数。
        value_function_loss_coefficient (float): Coefficient for the value function loss.
        价值函数损失系数

        # Advanced PPO parameters
        normalize_advantages (bool): Whether to normalize advantages.
        是否归一化优势
        clip_value_function_loss (bool): Whether to clip the value function loss.
        是否裁剪价值函数损失
        max_grad_norm (float): Maximum norm for gradient clipping.
        最大梯度范数
        target_kl (float): Target KL divergence for early stopping, if not None.
        目标 KL 散度，用于提前停止。是衡量新策略和旧策略长得有多像的一个数学指标。

        # Learning rate schedule
        anneal_lr (bool): Whether to use learning rate annealing.
        是否开启学习率衰减

        # Continuous action space specific
        rpo_alpha (float): Alpha parameter for Regularized Policy Optimization (continuous action spaces only).
        正则化策略优化的Alpha参数（仅适用于连续动作空间）

        # Reproducibility and logging
        seed (int): Random seed for reproducibility.
        torch_deterministic (bool): Whether to use deterministic algorithms in PyTorch.
        是否使用确定性算法
        capture_video (bool): Whether to capture and save videos of the agent's performance.
        是否捕获并保存智能体性能的视频
        use_tensorboard (bool): Whether to use TensorBoard for logging.
        是否使用 TensorBoard 进行日志记录
        save_model (bool): Whether to save the trained model to disk and validate this by running a simple evaluation.
        是否将训练好的模型保存到磁盘，并通过运行简单评估来验证这一点。
    """

    if env_is_discrete and rpo_alpha is not None:
        print(
            f"rpo_alpha is not used in discrete environments. Ignoring rpo_alpha={rpo_alpha}"
        )

    # Set up run name and logging
    # 设置运行名称与日志记录
    exp_name: str = os.path.basename(__file__)[: -len(".py")]#提取路径最底层的名字，然后进行字符串切片（从头开始截取，一直截取到倒数第 4 个字符之前。）
    run_name = f"{env_id}__{exp_name}__{seed}__{int(time.time())}"#拼接字符串，制作实验标签

    set_seed(seed, torch_deterministic)

    # Set up device
    # 设备设置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create environments
    # 创建环境
    envs = create_envs(
        env_id, num_envs, env_is_discrete, capture_video, run_name, gamma
    )

    # Set up agent
    #初始化智能体
    agent_class = (
        DiscreteAgent
        if env_is_discrete
        else partial(ContinuousAgent, rpo_alpha=rpo_alpha)
    )
    agent = agent_class(envs).to(device)

    optimizer = optim.Adam(agent.parameters(), lr=learning_rate, eps=1e-5)

    ppo = PPO(
        agent=agent,
        optimizer=optimizer,
        envs=envs,
        num_rollout_steps=num_rollout_steps,
        gamma=gamma,
        gae_lambda=gae_lambda,
        surrogate_clip_threshold=surrogate_clip_threshold,
        entropy_loss_coefficient=entropy_loss_coefficient,
        value_function_loss_coefficient=value_function_loss_coefficient,
        max_grad_norm=max_grad_norm,
        update_epochs=update_epochs,
        num_minibatches=num_minibatches,
        normalize_advantages=normalize_advantages,
        clip_value_function_loss=clip_value_function_loss,
        target_kl=target_kl,
        anneal_lr=anneal_lr,
        seed=seed,
        logger=PPOLogger(run_name, use_tensorboard),
    )

    # Train the agent
    trained_agent = ppo.learn(total_timesteps)

    if save_model:
        model_path = f"runs/{run_name}/{exp_name}.rl_model"
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        torch.save(trained_agent.state_dict(), model_path)
        print(f"Model saved to {model_path}")

        load_and_evaluate_model(
            run_name,
            env_id,
            env_is_discrete,
            envs,
            num_envs,
            agent_class,
            device,
            model_path,
            gamma,
            capture_video,
        )

    # Close environments
    envs.close()


if __name__ == "__main__":
    run_ppo()
