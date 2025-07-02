"""
调度环境, 与智能体进行交互
"""

# src/envs/scheduling_env.py

# 导入我们项目中的其他模块
from .fjsp import Fjsp
from .instance_generator import load_instance_from_csv
from .features import FeatureExtractor
from .rules import select_job, assign_machine
from .defs import SchedulingUnit


class SchedulingEnv:
    """
    一个符合标准RL接口的柔性作业车间调度环境封装层。
    这是智能体直接交互的对象。
    """

    def __init__(self, num_machines, initial_jobs, config):
        """
        初始化环境。

        参数:
        instance_path (str): 要加载的实例文件所在的目录路径。
        config (Config): 包含所有参数的配置对象。
        """

        self.initial_num_machines = num_machines
        self.initial_jobs = initial_jobs  # 直接存储传入的工件列表

        self.config = config

        # 初始化内部组件
        self.simulation = None
        self.feature_extractor = FeatureExtractor()

        # 定义动作空间和状态空间的大小
        self.action_space_dims = (5, 6)  # 5个工件规则, 6个机器规则
        self.state_space_dim = 20

    def reset(self):
        """
        重置环境到初始状态，并返回第一个观察值。
        """
        # 1. 加载实例数据并初始化物理模拟器
        num_machines, jobs = self.initial_num_machines, self.initial_jobs
        self.simulation = Fjsp(num_machines, jobs)

        # 2. 重置特征提取器的内部状态
        self.feature_extractor.reset()

        # 3. 驱动仿真到第一个决策点
        self._run_to_next_decision_point()

        # 4. 获取并返回初始状态
        initial_state = self.feature_extractor.get_state(self.simulation)
        return initial_state

    def step(self, action, temp_objective):
        """
        执行一步操作，这是Agent与环境交互的核心。

        参数:
        action (tuple): 一个包含 (job_rule_idx, machine_rule_idx) 的元组。
        temp_objective (int): 当前的临时目标 (1 for TWT, 2 for U_ave, 3 for W_std)。
        """
        # 0. 获取执行动作前的状态，用于计算奖励
        old_state_features = self.feature_extractor.previous_V_t

        # 1. 解析Agent的动作并执行
        job_rule_idx, machine_rule_idx = action
        selected_job = select_job(self.simulation, job_rule_idx)

        action_executed = False
        if selected_job:
            unit = self._create_scheduling_unit(selected_job)
            # assign_machine 现在需要返回一个状态，告诉我们它是否成功执行了动作
            action_executed = assign_machine(self.simulation, unit, machine_rule_idx)

        # 2. 如果无法执行任何动作，则快进时间
        # --------------------------------------------------
        if not action_executed:
            # 这就是死锁状态：有待处理的工件，但没有可用的空闲机器。
            # 我们必须推进时间，直到下一个事件发生（很可能是一个机器完工事件）。
            self.simulation.step()

        # 4. 驱动物理模拟器运行到下一个决策点
        self._run_to_next_decision_point()

        # 5. 获取新状态
        new_state = self.feature_extractor.get_state(self.simulation)
        new_state_features = self.feature_extractor.previous_V_t

        # 6. 计算奖励 (实现 Algorithm 1)
        reward = self._calculate_reward(old_state_features, new_state_features, temp_objective)

        # 7. 检查是否结束
        done = self.is_done()

        return new_state, reward, done, {}

    def is_done(self):
        """检查仿真是否已结束。"""
        return not self.simulation.uncompleted_jobs and not self.simulation.event_queue

    def _create_scheduling_unit(self, job):
        """根据工件的下一个工序，创建调度单元。"""
        next_op = job.get_next_operation()

        if next_op.no_wait_type == 'homogeneous':
            num_ops = 1 + next_op.no_wait_successors
            ops_to_schedule = job.operations[next_op.op_id: next_op.op_id + num_ops]
            return SchedulingUnit(job.id, ops_to_schedule, 'homogeneous')

        elif next_op.no_wait_type == 'heterogeneous':
            op2 = job.operations[next_op.op_id + 1]
            return SchedulingUnit(job.id, [next_op, op2], 'heterogeneous')

        else:
            return SchedulingUnit(job.id, [next_op], 'normal')

    def _run_to_next_decision_point(self):
        """一个辅助函数，驱动仿真直到需要agent做出新决策或仿真结束。"""
        while self.simulation.event_queue:
            # 如果当前就需要决策，则停止循环
            if self.simulation.is_decision_needed():
                break
            self.simulation.step()

    def _calculate_reward(self, old_V, new_V, temp_objective):
        """
        根据状态的变化计算奖励，实现论文中的 Algorithm 1。
        """
        # V_t 向量的索引:
        # 2: U_ave, 8: W_std (注意索引从0开始)
        # TWT 需要额外计算

        if temp_objective == 1:  # 目标: TWT
            # TWT的奖励比较复杂，因为它不是直接的状态特征
            # 我们可以用一个代理指标，比如预估拖期率的变化
            # old_tard_e = old_V[8], new_tard_e = new_V[8]
            # if new_tard_e < old_tard_e: return 1
            # ...
            # 简化版：暂时返回0
            return 0

        elif temp_objective == 2:  # 目标: U_ave
            old_u_ave = old_V[1]
            new_u_ave = new_V[1]
            if new_u_ave > old_u_ave:
                return 1
            elif new_u_ave > old_u_ave * 0.97:  # 论文中的松弛条件
                return 0
            else:
                return -1

        elif temp_objective == 3:  # 目标: W_std
            old_w_std = old_V[7]
            new_w_std = new_V[7]
            if new_w_std < old_w_std * 0.9:  # 论文中的收紧条件
                return 1
            elif new_w_std <= old_w_std:
                return 0
            else:
                return -1

        return 0