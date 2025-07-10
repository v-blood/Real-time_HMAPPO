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

        # 被选中的机器 id 和要加工的单元, debug 用于 log 记录
        self.machine_ids = []
        self.unit = None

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

        # 工件到达事件被添加到 event_queue
        self.simulation = Fjsp(num_machines, jobs)

        # 2. 重置特征提取器的内部状态
        self.feature_extractor.reset()

        # 用于 0 时刻把所有 arrival_time = 0 的工件同时加入 uncompleted_job 中
        while self.simulation.event_queue:
            # “窥视”下一个事件的时间戳，但不弹出它
            next_event_time = self.simulation.event_queue[0][0]

            if next_event_time == 0:
                # 如果是 t=0 的事件，就处理它
                self.simulation.step()
            else:
                # 如果下一个事件是未来的事件，就停止处理
                break

        # 3. 获取并返回初始状态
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
            self.unit = unit
            # assign_machine 现在需要返回一个状态，告诉我们它是否成功执行了动作
            self.machine_ids = assign_machine(self.simulation, unit, machine_rule_idx)

        # 5. 获取新状态
        new_state = self.feature_extractor.get_state(self.simulation)
        new_state_features = self.feature_extractor.previous_V_t

        # 6. 计算奖励 (实现 Algorithm 1)
        reward = self._calculate_reward(old_state_features, new_state_features, temp_objective)

        # 7. 检查是否结束
        done = self.is_done()

        return new_state, reward, done, {}

    def get_possible_actions(self):
        """
        检查当前是否存在任何一个真正可行的调度动作。

        一个动作是可行的，当且仅当：
        1. 存在一个未完成的工件。
        2. 存在一个空闲的机器。
        3. 这个工件的下一个工序，其可选机器列表与空闲机器列表有交集。

        返回:
        bool: 如果存在至少一个可行调度动作，则返回 True，否则返回 False。
        """
        uncompleted_jobs = [j for j in self.simulation.uncompleted_jobs.values() if not j.is_completed()]
        idle_machine_ids = {m.id for m in self.simulation.machines if m.status == 'idle'}

        # 如果没有工件或没有空闲机器，则肯定没有可行解
        if not uncompleted_jobs or not idle_machine_ids:
            return False

        # 遍历所有待处理的工件
        for job in uncompleted_jobs:
            next_op = job.get_next_operation()
            if not next_op:
                continue

            # 检查这个工序的可选机器与当前空闲机器是否有交集
            # set.isdisjoint(other_set) 检查两个集合是否没有共同元素
            # not set.isdisjoint() 就意味着有共同元素
            if not idle_machine_ids.isdisjoint(next_op.available_machines):
                # 只要找到一个工件，它至少有一台可选的空闲机器，
                # 就说明当前是一个有效的决策点。
                return True

        # 如果遍历完所有工件，都没有找到任何一个可以被调度的，
        # 说明这是一个“假决策点”（决策死锁）。
        return False

    def advance_time(self):
        """
        一个独立的、用于在非决策点推进时间的方法。
        它只处理一个事件。
        """
        if self.simulation.event_queue:
            self.simulation.step()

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

    # def _run_to_next_decision_point(self):
    #     """一个辅助函数，驱动仿真直到需要 agent 做出新决策或仿真结束。"""
    #     while self.simulation.event_queue:
    #         # 如果当前就需要决策，则停止循环
    #         if self.simulation.is_decision_needed():
    #             break
    #         self.simulation.step()

    def _advance_until_decision_or_done(self):
        """
        (这是唯一的、正确的实现)
        一个私有辅助函数，持续推进仿真时间，直到出现以下两种情况之一：
        1. 需要智能体做出新的决策 (有可行的动作)
        2. 仿真完全结束
        """
        while True:
            if self.is_done() or self.get_possible_actions():
                break

            if not self.simulation.event_queue:
                # 事件队列空但还没结束，这是无法恢复的死锁，必须退出
                break

            self.simulation.step()

    def _calculate_reward(self, old_V, new_V, temp_objective):
        """
        根据状态的变化计算奖励，实现论文中的 Algorithm 1。
        """
        # V_t 向量的索引:
        # 2: U_ave, 8: W_std (注意索引从0开始)
        # todo TWT 需要额外计算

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