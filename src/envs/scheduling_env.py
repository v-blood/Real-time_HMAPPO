"""
调度环境, 与智能体进行交互
"""

# src/envs/scheduling_env.py

# 导入我们项目中的其他模块
from .fjsp import Fjsp
from .instance_generator import load_instance_from_csv
from .features import FeatureExtractor
from .rules import select_job, assign_machine
from .structures import SchedulingUnit
import numpy as np


class SchedulingEnv:
    """
    一个符合标准RL接口的柔性作业车间调度环境封装层。
    这是智能体直接交互的对象。
    """

    def __init__(self, num_machines, initial_jobs, initial_breakdowns, config):
        """
        初始化环境。

        参数:
        instance_path (str): 要加载的实例文件所在的目录路径。
        config (Config): 包含所有参数的配置对象。
        """

        self.initial_num_machines = num_machines
        self.initial_jobs = initial_jobs  # 直接存储传入的工件列表
        self.initial_breakdowns = initial_breakdowns # <--- 修改点 2: 保存 breakdowns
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
        num_machines = self.initial_num_machines
        jobs = self.initial_jobs
        breakdowns = self.initial_breakdowns  # <--- 修改点 3: 获取 breakdowns

        # 工件到达事件被添加到 event_queue
        self.simulation = Fjsp(num_machines, jobs, breakdowns, self.config.generation_params)

        # 2. 重置特征提取器的内部状态
        self.feature_extractor.reset()

        # 3. 获取并返回初始状态
        initial_state = self.feature_extractor.get_state(self.simulation)
        return initial_state

    def step(self, action, temp_objective):
        """
        接收一个动作，执行它，然后推进仿真直到下一个重调度点。
        """
        # 默认清空日志变量
        self.unit = None
        self.machine_ids = []

        # --- 核心修改点 (1/3): 在执行动作前，计算旧的性能指标 ---
        old_metrics = self._get_current_metrics()
        # 1. 执行上一个决策点传来的动作
        #    (只有在需要重调度时，action才会有意义)
        if action is not None:
            selected_job = select_job(self.simulation, action[0])
            if selected_job:
                unit = self._create_scheduling_unit(selected_job)
                if unit:
                    best_choice = assign_machine(self.simulation, unit, action[1])

                # todo: log 日志使用
                self.unit = unit
                if(self.unit.constraint_type == "heterogeneous"):
                    m1, s1, f1, m2, s2, f2 = best_choice
                    self.machine_ids = [m1.id, m2.id]
                else:
                    m1, s1, f1 = best_choice
                    self.machine_ids = [m1.id]

        # --- 核心修改点 (2/3): 获取新状态，并计算新的性能指标 ---
        new_state = self.feature_extractor.get_state(self.simulation)
        new_metrics = self._get_current_metrics()

        # --- 核心修改点 (3/3): 根据新旧指标计算奖励 ---
        reward = self._calculate_reward(old_metrics, new_metrics, temp_objective)
        done = self.is_done()

        return new_state, reward, done, {}

    def is_done(self):
        # todo: 完成调度决策后是不是就可以 done 了, 没必要判断 self.sim.uncompleted_jobs 了
        """检查仿真是否已结束。"""
        # return not self.simulation.uncompleted_jobs and not self.simulation.event_queue

        # 检查是否还有可调度的工序, 如果没有则仿真结束
        jobs_to_schedule = [j for j in self.simulation.uncompleted_jobs.values() if not j.is_fully_scheduled()]
        if not jobs_to_schedule:
            return True

    def _create_scheduling_unit(self, job):
        """根据工件的下一个工序，创建调度单元。"""
        next_op = job.get_next_operation_to_schedule()

        # 如果已完全调度，返回None
        if not next_op:
            return None

        if next_op.no_wait_type == 'homogeneous':
            num_ops = 1 + next_op.no_wait_successors
            ops_to_schedule = job.operations[next_op.op_id: next_op.op_id + num_ops]
            return SchedulingUnit(job.id, ops_to_schedule, 'homogeneous')

        elif next_op.no_wait_type == 'heterogeneous':
            op2 = job.operations[next_op.op_id + 1]
            return SchedulingUnit(job.id, [next_op, op2], 'heterogeneous')

        else:
            return SchedulingUnit(job.id, [next_op], 'normal')

    def _get_current_metrics(self):
        """辅助函数：获取当前状态下的三个性能指标。"""
        # 指标1: ETWT
        etwt = self._calculate_etwt()

        # 指标2: U_ave (来自 feature extractor 的 V_t 向量)
        u_ave = self.feature_extractor.previous_V_t[1]

        # 指标3: W_std (来自 feature extractor 的 V_t 向量)
        w_std = self.feature_extractor.previous_V_t[7]

        return {"etwt": etwt, "u_ave": u_ave, "w_std": w_std}

    def _calculate_etwt(self):
        """
        根据论文 V-D 节的描述，计算预估总加权拖期 (ETWT)。
        ETWT(t) = sum_{i in UC_job(t)} max(0, max(T_cur, C_{i,OP_i(t)}) + sum(t_bar) - D_i) * Pr_i
        """
        total_etwt = 0
        uncompleted_jobs = [j for j in self.simulation.uncompleted_jobs.values() if not j.is_fully_scheduled()]

        if not self.simulation.machines or not uncompleted_jobs:
            return 0.0

        T_cur = np.mean([m.get_earliest_available_time() for m in self.simulation.machines if not m.is_broken])

        for job in uncompleted_jobs:
            # C_{i,OP_i(t)} 是最后一个已调度工序的完成时间
            C_last_op = job.last_scheduled_op_finish_time

            # 预估的下一个工序的开始时间
            estimated_start_time = max(T_cur, C_last_op)

            # 剩余工序的平均总加工时间
            remaining_ops = job.operations[job.scheduled_op_idx:]
            avg_remaining_time = 0
            for op in remaining_ops:
                if op.processing_times:
                    avg_remaining_time += np.mean(list(op.processing_times.values()))

            estimated_finish_time = estimated_start_time + avg_remaining_time
            tardiness = max(0, estimated_finish_time - job.due_date)
            total_etwt += tardiness * job.priority

        return total_etwt

    def _calculate_reward(self, old_metrics, new_metrics, temp_objective):
        """
        根据新旧性能指标的变化，精确实现论文中的 Algorithm 1 来计算奖励。
        """
        if temp_objective == 1:  # 目标: TWT
            old_etwt = old_metrics["etwt"]
            new_etwt = new_metrics["etwt"]
            if new_etwt < old_etwt:
                return 1
            elif new_etwt == old_etwt:
                return 0
            else:
                return -1

        elif temp_objective == 2:  # 目标: U_ave
            old_u_ave = old_metrics["u_ave"]
            new_u_ave = new_metrics["u_ave"]
            if new_u_ave > old_u_ave:
                return 1
            # 论文中的松弛条件: U_ave(t+1) >= U_ave(t) * 0.97
            elif new_u_ave >= old_u_ave * 0.97:
                return 0
            else:
                return -1

        elif temp_objective == 3:  # 目标: W_std
            old_w_std = old_metrics["w_std"]
            new_w_std = new_metrics["w_std"]
            # 论文中的收紧条件: W_std(t+1) < W_std(t) * 0.9
            if new_w_std < old_w_std * 0.9:
                return 1
            elif new_w_std <= old_w_std:
                return 0
            else:
                return -1

        return 0  # 默认情况