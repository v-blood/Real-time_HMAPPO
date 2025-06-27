# src/agents/base_agent.py

import torch
import torch.nn as nn
from torch.distributions import Categorical
import numpy as np
import torch.utils.data as data_utils


class Actor(nn.Module):
    """
    策略网络 (Policy Network)。
    严格按照论文描述的结构实现。
    """

    def __init__(self, state_dim, action_dim, hidden_layers=5, hidden_dim=200):
        super(Actor, self).__init__()

        layers = [nn.Linear(state_dim, hidden_dim), nn.ReLU()]
        for _ in range(hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
        layers.append(nn.Linear(hidden_dim, action_dim))
        layers.append(nn.Softmax(dim=-1))

        self.actor = nn.Sequential(*layers)

    def forward(self, state):
        return self.actor(state)


class Critic(nn.Module):
    """
    价值网络 (Value Network)。
    严格按照论文描述的结构实现。
    """

    def __init__(self, state_dim, hidden_layers=3, hidden_dim=200):
        super(Critic, self).__init__()

        layers = [nn.Linear(state_dim, hidden_dim), nn.ReLU()]
        for _ in range(hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.ReLU()])
        layers.append(nn.Linear(hidden_dim, 1))

        self.critic = nn.Sequential(*layers)

    def forward(self, state):
        return self.critic(state)


class BasePPOAgent:
    """
    一个通用的 PPO 智能体基类。
    """
    def __init__(self, state_dim, action_dim, actor_lr, critic_lr, gamma, K_epochs, eps_clip, device,
                 minibatch_size, actor_layers=5, critic_layers=3):
        self.device = device
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.minibatch_size = minibatch_size  # 梯度更新的时候采样的样本个数

        # 分别创建 Actor 和 Critic 网络
        self.actor = Actor(state_dim, action_dim, hidden_layers=actor_layers).to(self.device)
        self.critic = Critic(state_dim, hidden_layers=critic_layers).to(self.device)

        # 为 Actor 和 Critic 创建独立的优化器
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

        # 创建旧策略网络 (只需要 Actor)
        self.actor_old = Actor(state_dim, action_dim, hidden_layers=actor_layers).to(self.device)
        self.actor_old.load_state_dict(self.actor.state_dict())

        self.MseLoss = nn.MSELoss()

    def select_action(self, state):
        """从策略中选择一个动作"""
        # 1. 将传入的 numpy.ndarray 转换为 PyTorch 张量
        state_tensor = torch.from_numpy(state).float()
        # 2. 将张量移动到正确的设备 (CPU 或 GPU)
        state_tensor = state_tensor.to(self.device)
        # 3. 将转换后的张量送入网络
        action_probs = self.actor_old(state_tensor)
        dist = Categorical(action_probs)
        action = dist.sample()
        action_logprob = dist.log_prob(action)
        return action.item(), action_logprob.item()

    def update(self, memory):
        """使用收集到的经验来更新网络"""
        # Monte Carlo estimate of returns
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        # 标准化奖励
        rewards = torch.tensor(rewards, dtype=torch.float32)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)
        # 将数据移动到设备用于计算
        rewards = rewards.to(self.device)

        # 转换旧数据为张量
        old_states = torch.squeeze(torch.tensor(np.array(memory.states), dtype=torch.float32))
        old_actions = torch.squeeze(torch.tensor(np.array(memory.actions), dtype=torch.float32))
        old_logprobs = torch.squeeze(torch.tensor(memory.logprobs, dtype=torch.float32))

        # 将数据移动到 self.device 上
        old_states = old_states.to(self.device)
        old_actions = old_actions.to(self.device)
        old_logprobs = old_logprobs.to(self.device)

        # 计算优势函数 A(s,a) ---
        # 优势函数是在整个批次上计算的，而不是在minibatch上
        with torch.no_grad():
            old_state_values = self.critic(old_states)
        advantages = rewards - old_state_values.squeeze()
        # 标准化优势，这是一个常见的技巧，可以稳定训练
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 创建 DataLoader 用于 Minibatch 训练 ---
        dataset = data_utils.TensorDataset(old_states, old_actions, old_logprobs, advantages, rewards)
        # num_workers=0 强制在主进程中加载数据
        dataloader = data_utils.DataLoader(dataset, batch_size=self.minibatch_size, shuffle=True, num_workers=0)

        # 用于记录损失的列表
        all_actor_losses = []
        all_critic_losses = []
        # k 次网络更新 / 每次更新
        for _ in range(self.K_epochs):
            for b_old_states, b_old_actions, b_old_logprobs, b_advantages, b_rewards in dataloader:
                # --- 更新 Actor ---
                logprobs, dist_entropy = self.cal_actor_action_logprobs(b_old_states, b_old_actions)
                ratios = torch.exp(logprobs - b_old_logprobs)
                surr1 = ratios * b_advantages
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * b_advantages
                actor_loss = -torch.min(surr1, surr2) - 0.01 * dist_entropy

                self.actor_optimizer.zero_grad()
                actor_loss.mean().backward()
                self.actor_optimizer.step()

                # Critic 预测当前minibatch的状态价值
                state_values = self.critic(b_old_states)
                # Critic 的目标是拟合真实的回报 R_t
                critic_loss = self.MseLoss(state_values, b_rewards.unsqueeze(1))

                self.critic_optimizer.zero_grad()
                critic_loss.backward()  # critic_loss 是个均方差, 是个标量
                self.critic_optimizer.step()

            # 将新权重复制到旧策略网络
        self.actor_old.load_state_dict(self.actor.state_dict())

        all_actor_losses.append(actor_loss.mean().item())
        all_critic_losses.append(critic_loss.item())

        # 清空经验缓冲区
        memory.clear()
        return np.mean(all_actor_losses), np.mean(all_critic_losses)

    def cal_actor_action_logprobs(self, states, actions):
        """
        一个辅助函数，只用于评估 Actor 网络。
        返回 actor 网络的对数概率值, 用于计算 ratio
        """
        action_probs = self.actor(states)
        dist = Categorical(action_probs)
        action_logprobs = dist.log_prob(actions)
        dist_entropy = dist.entropy()
        return action_logprobs, dist_entropy


# 我们还需要一个简单的 Memory 类来存储经验
class Memory:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []

    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]