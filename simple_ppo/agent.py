from abc import ABC, abstractmethod
#abc是Abstract Base Class的缩写，表示抽象基类。它提供了一种机制来定义接口，
# 并且不能被实例化。通过继承ABC类并使用@abstractmethod装饰器，可以创建抽象方法，这些方法必须在子类中实现。（ABC 和 @abstractmethod 就当老板，给下属定规矩。）
# abc 就是 Python 自带的“定规矩”工具，强制子类必须实现某些方法，防止忘写
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical #离散分类分布
from torch.distributions.normal import Normal #PyTorch 概率分布库里的正态（高斯）分布类（用于连续分布）


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std) #正交初始化权重，std是标准差
    #把 layer.weight（形状 (out_features, in_features)）填成一个（半）正交矩阵，再乘以增益 std
    torch.nn.init.constant_(layer.bias, bias_const) #把偏置全部填成同一个常数，默认 0.0
    return layer


class BaseAgent(nn.Module, ABC):
    @abstractmethod
    def estimate_value_from_observation(self, observation):
        """
        Estimate the value of an observation using the critic network.
        利用评价网络估算观测值。

        Args:
            observation: The observation to estimate.
        待估算的观测值
        
        Returns:
            The estimated value of the observation.
            观测值的估算结果
        """
        pass

    @abstractmethod
    def get_action_distribution(self, observation):
        """
        Get the action distribution for a given observation.
        获取给定观测值对应的动作分布。
        
        Args:
            observation: The observation to base the action distribution on.
            作为动作分布依据的观测值
        
        Returns:
            A probability distribution over possible actions.
            对所有可选动作的概率分布。
        """
        pass

    @abstractmethod
    def sample_action_and_compute_log_prob(self, observations):
        """
        Sample an action from the action distribution and compute its log probability.
        从动作分布中采样一个动作，并计算其对数概率
        
        Args:
            observations: The observations to base the actions on.
            作为行动依据的观察结果
        
        Returns:
            A tuple containing:
            - The sampled action(s)
            - The log probability of the sampled action(s)
        """
        pass

    @abstractmethod
    def compute_action_log_probabilities_and_entropy(self, observations, actions):
        """
        Compute the log probabilities and entropy of given actions for given observations.
        计算给定观测下各个指定动作的对数概率与熵值
        
        Args:
            observations: The observations corresponding to the actions.
            与动作对应的观测结果
            actions: The actions to compute probabilities and entropy for.
            用于计算概率与熵的操作
            
        Returns:
            A tuple containing:
            - The log probabilities of the actions
            - The entropy of the action distribution
        """
        pass


class DiscreteAgent(BaseAgent):#critic网络和actor网络都是多层感知机（MLP），输入是观测值，输出分别是状态值和动作的概率分布
    def __init__(self, envs):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(
                nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)#初始化第一层线性层，输入维度是观测空间的形状乘积，输出维度是 64
            ),
            nn.Tanh(),#双曲正切激活函数
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(
                nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)
            ),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, envs.single_action_space.n), std=0.01),
        )

    def estimate_value_from_observation(self, observation):
        return self.critic(observation)

    def get_action_distribution(self, observation):#获取给定观测值对应的动作分布
        logits = self.actor(observation)
        return Categorical(logits=logits)
    #用 actor 输出的分数构造一个"批量离散概率分布"对象并返回它。
    # 它不采样、不计算，只是把 logits 变成"可采样的分布"
    # 返回一个 torch.distributions.Categorical 实例（分布对象，不是张量、不是动作）。

    def sample_action_and_compute_log_prob(self, observations):#从动作分布中采样一个动作，并计算其对数概率
        action_dist = self.get_action_distribution(observations)
        action = action_dist.sample()
        log_prob = action_dist.log_prob(action)
        return action, log_prob

    def compute_action_log_probabilities_and_entropy(self, observations, actions):
        action_dist = self.get_action_distribution(observations)
        log_prob = action_dist.log_prob(actions)
        entropy = action_dist.entropy()
        return log_prob, entropy


class ContinuousAgent(BaseAgent):
    def __init__(self, envs, rpo_alpha=None):
        super().__init__()
        self.rpo_alpha = rpo_alpha
        self.critic = nn.Sequential(
            layer_init(
                nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)
            ),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(
                nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)
            ),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(
                nn.Linear(64, np.prod(envs.single_action_space.shape)), std=0.01
            ),
        )
        self.actor_logstd = nn.Parameter(
            torch.zeros(1, np.prod(envs.single_action_space.shape))
        )

    def estimate_value_from_observation(self, observation):#估计观测值的价值
        return self.critic(observation)

    def get_action_distribution(self, observation):
        action_mean = self.actor_mean(observation)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        action_dist = Normal(action_mean, action_std)

        return action_dist

    def sample_action_and_compute_log_prob(self, observations):
        action_dist = self.get_action_distribution(observations)
        action = action_dist.sample()
        log_prob = action_dist.log_prob(action).sum(1)
        return action, log_prob

    def compute_action_log_probabilities_and_entropy(self, observations, actions):
        action_dist = self.get_action_distribution(observations)

        if self.rpo_alpha is not None:
            # sample again to add stochasticity to the policy
            action_mean = action_dist.mean
            z = torch.zeros_like(action_mean).uniform_(
                -self.rpo_alpha, self.rpo_alpha
            )
            action_mean = action_mean + z
            action_dist = Normal(action_mean, action_dist.stddev)

        log_prob = action_dist.log_prob(actions).sum(1)
        entropy = action_dist.entropy().sum(1)
        return log_prob, entropy
