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

        # # 用于 0 时刻把所有 arrival_time = 0 的工件同时加入 uncompleted_job 中
        # while self.simulation.event_queue:
        #     # “窥视”下一个事件的时间戳，但不弹出它
        #     next_event_time = self.simulation.event_queue[0][0]
        #
        #     if next_event_time == 0:
        #         # 如果是 t=0 的事件，就处理它，这会调用 _handle_job_arrival
        #         self.simulation.step()
        #     else:
        #         # 如果下一个事件是未来的事件，就停止处理
        #         break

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

        # 0. 获取执行动作前的状态，用于计算奖励
        old_state = self.feature_extractor.previous_V_t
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

        # 获取新状态并计算奖励
        # 奖励现在应该基于两次重调度点之间的性能变化
        new_state = self.feature_extractor.get_state(self.simulation)
        reward = self._calculate_reward(old_state, new_state, temp_objective)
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