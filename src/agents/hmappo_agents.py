# src/agents/hmappo_agents.py

from .base_agent import BasePPOAgent


# ==========================================================
# 1. 目标智能体 (Objective Agent) - 高层战略家
# ==========================================================

class ObjectiveAgent(BasePPOAgent):
    """
    目标智能体，负责在高层选择临时优化目标。
    """

    def __init__(self, config, device):
        """
        初始化目标智能体。

        参数:
        config (Config): 包含所有参数的配置对象。
        """
        # 从配置中获取该智能体特定的参数
        model_params = config.model_params
        training_params = config.training_params

        super(ObjectiveAgent, self).__init__(
            state_dim=model_params['state_space_dim'],
            action_dim=model_params['objective_action_dim'],
            actor_lr=training_params['learning_rate'],
            critic_lr=training_params['learning_rate'],
            gamma=training_params['gamma'],
            K_epochs=training_params['policy_updates_per_iter'],
            eps_clip=training_params['clip_epsilon'],
            minibatch_size=training_params['minibatch_size'],
            device=device,
            actor_layers=5,  # 目标智能体的策略网络是5层
            critic_layers=3  # 目标智能体的价值网络是3层
        )


# ==========================================================
# 2. 工件智能体 (Job Agent) - 低层执行者
# ==========================================================

class JobAgent(BasePPOAgent):
    """
    工件智能体，负责在低层选择工件调度规则。
    """

    def __init__(self, config, device):
        """
        初始化工件智能体。

        参数:
        config (Config): 包含所有参数的配置对象。
        """
        model_params = config.model_params
        training_params = config.training_params

        # 调用父类的构造函数，并传入该智能体特定的网络结构参数
        super(JobAgent, self).__init__(
            state_dim=model_params['state_space_dim'] + 1,  # 状态维度是 20 (环境) + 1 (目标)
            action_dim=model_params['job_action_dim'],
            actor_lr=training_params['learning_rate'],
            critic_lr=training_params['learning_rate'],
            gamma=training_params['gamma'],
            K_epochs=training_params['policy_updates_per_iter'],
            eps_clip=training_params['clip_epsilon'],
            minibatch_size=training_params['minibatch_size'],
            device=device,
            actor_layers=5,  # 策略网络是5层
            critic_layers=3  # 价值网络是3层
        )


# ==========================================================
# 3. 机器智能体 (Machine Agent) - 低层执行者
# ==========================================================

class MachineAgent(BasePPOAgent):
    """
    机器智能体，负责在低层选择机器分配规则。
    """

    def __init__(self, config, device):
        """
        初始化机器智能体。

        参数:
        config (Config): 包含所有参数的配置对象。
        """
        model_params = config.model_params
        training_params = config.training_params

        # 调用父类的构造函数，并传入该智能体特定的网络结构参数
        super(MachineAgent, self).__init__(
            state_dim=model_params['state_space_dim'] + 1,  # 状态维度是 20 (环境) + 1 (目标)
            action_dim=model_params['machine_action_dim'],
            actor_lr=training_params['learning_rate'],
            critic_lr=training_params['learning_rate'],
            gamma=training_params['gamma'],
            K_epochs=training_params['policy_updates_per_iter'],
            eps_clip=training_params['clip_epsilon'],
            minibatch_size=training_params['minibatch_size'],
            device=device,
            actor_layers=5,  # 策略网络是5层
            critic_layers=3  # 价值网络是3层
        )