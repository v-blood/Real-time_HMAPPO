class Config:
    """
    一个集中管理所有项目参数的配置类。

    这个类包含了实例生成、仿真动态以及DRL模型训练所需的所有超参数。
    通过实例化这个类，可以为一次完整的实验提供所有配置。
    """

    def __init__(self):
        # ----------------------------------------------------------------------
        # 1. 实例生成参数 (对应论文 Table I 的大部分内容)
        # ----------------------------------------------------------------------
        self.generation_params = {
            # 机器和工件结构
            'm': (10, 30),  # 机器总数范围 randi[10, 30]
            'initial_jobs': (1, 20),  # 初始工件数范围 randi[1, 20]
            'new_jobs': (100, 150),  # 后续新到达的工件数范围 randi[100, 150]
            'ops_per_job': (1, 40),  # 每个工件的工序数范围 randi[1, 40]

            # 工序细节
            'avail_machines_per_op': (1, 5),  # 每个工序的可选机器数范围 randi[1, m] (上限会被动态修正)
            'processing_time': (1, 50),  # 加工时间范围 randi[1, 50]

            # 无等待约束相关
            'homo_no_wait_len': (2, 5),  # 同构无等待链的长度范围 (原论文为 randi[1,5], 但链长至少为2)
            'no_wait_percentage': (0.0, 0.3),  # 工序中受无等待约束的比例 (δ) randf[0, 0.3]

            # 动态和优先级属性
            'priority': (1, 5),  # 工件优先级范围 (Pri) randi[1, 5]
            'mean_interarrival_time': (25, 100),  # 新工件平均到达间隔 (λ_new) randi[25, 100]
            'due_date_tightness': (0.5, 1.5),  # 交付日期紧张系数 (DDT) randf[0.5, 1.5]
        }

        # ----------------------------------------------------------------------
        # 2. 仿真动态参数 (对应论文 Table I 的动态部分)
        # ----------------------------------------------------------------------
        # 注意：论文中的MTBF/MTTR在我们的仿真环境中尚未实现，但在此处预留位置 todo
        self.simulation_params = {
            'mean_time_between_failure': 475,  # (λ_MTBF)
            'mean_time_to_repair': 25,  # (λ_MTTR)
        }

        # ----------------------------------------------------------------------
        # 3. 模型维度 (对应论文 Table I 的动态部分)
        # ----------------------------------------------------------------------
        self.model_params = {
            'state_space_dim': 20,  # 基础环境状态特征的数量

            # 动作空间的维度
            'objective_action_dim': 3,  # 3个优化目标
            'job_action_dim': 5,  # 5个工件选择规则
            'machine_action_dim': 6,  # 6个机器分配规则
        }

        # ----------------------------------------------------------------------
        # 4. DRL 训练参数 (对应论文 Table II)
        # ----------------------------------------------------------------------
        self.training_params = {
            # 训练流程控制
            'epochs': 1000,  # 训练的总轮次 (L)
            'agent_update_freq': 32,  # Job/Machine Agent 的更新频率 (M in paper)
            'objective_update_freq': 10,  # Objective Agent 的更新频率 (C in paper)
            'minibatch_size': 16,  # 梯度更新的时候采样的样本个数

            # 优化器和网络更新
            'optimizer': 'Adam',
            'learning_rate': 3e-4,  # 一个常用的学习率
            'policy_updates_per_iter': 10,  # 每次更新时，策略网络的梯度下降次数 (Np)
            'value_updates_per_iter': 10,  # 每次更新时，价值网络的梯度下降次数 (Nu)

            # PPO 算法特定参数
            'gamma': 0.9,  # 折扣因子 (γ)
            'clip_epsilon': 0.2,  # PPO 裁剪参数 (ε)

        }

    def __repr__(self):
        """提供一个可读的配置摘要。"""
        return (
            f"Config Instance:\n"
            f"  - Generation: {len(self.generation_params)} params (e.g., m: {self.generation_params['m']})\n"
            f"  - Simulation: {len(self.simulation_params)} params (e.g., MTBF: {self.simulation_params['mean_time_between_failure']})\n"
            f"  - Training:   {len(self.training_params)} params (e.g., epochs: {self.training_params['epochs']})\n"
        )

