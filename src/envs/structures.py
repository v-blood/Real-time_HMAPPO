# src/envs/structures.py Definition
"""
一个工具类
将一个 operation 包装成一个调度单元 scheduling_unit
"""

from dataclasses import dataclass
from typing import List


class Operation:
    """
    代表一个工件中的单个工序 (O_ij)。
    这个类是一个数据容器，主要用于存储与单个工序相关的静态信息。
    """
    def __init__(self, job_id, op_id, available_machines, processing_times, no_wait_type=None, no_wait_successors=0):
        """
        初始化一个工序对象。
        属性 (Attributes):
        ----------
        job_id : int
            该工序所属的工件ID。
        op_id : int
           该工序在所属工件中的索引（或ID），例如 0, 1, 2...
        available_machines : list[int]
           一个整数列表，包含了可以处理此工序的机器ID。
           对应论文中的 M_i,j。
        processing_times : dict[int, float]
           一个字典，键是机器ID，值是在该机器上处理此工序所需的时间。
           对应论文中的 t_i,j,k。
           示例: {0: 10.5, 1: 12.0}
        no_wait_type : str or None, optional
           定义此工序与其直接后继工序之间的无等待约束类型。
           - 'homogeneous': 同构无等待。此工序及其后继工序必须在同一台机器上连续处理。
           - 'heterogeneous': 异构无等待。此工序的完成时间必须严格等于其后继工序的开始时间，但可以在不同机器上。
           - None: 无无等待约束 (默认)。
           对应论文中的 NS_i (同构) 和 ND_i (异构)。
        no_wait_successors : int, optional
           当 no_wait_type 为 'homogeneous' 时，此属性指定后面有多少个连续的工序也属于这个无等待链。
           例如，如果 op_j 的此值为 1，则 (op_j, op_j+1) 构成一个无等待链。
           对应论文中的 n_si,j。
        """
        self.job_id = job_id
        self.op_id = op_id
        self.available_machines = available_machines
        self.processing_times = processing_times
        self.no_wait_type = no_wait_type
        self.no_wait_successors = no_wait_successors

    def __repr__(self):
        return (f"Op(J{self.job_id}, O{self.op_id}, "
                f"no_wait='{self.no_wait_type}', "
                f"succ={self.no_wait_successors})")


class Job:
    """
    代表一个完整的工件 (J_i)。
    它包含一个工件的所有静态信息（如工序、到达时间）以及动态变化的状态（如当前进度）。
    """
    def __init__(self, id, operations, arrival_time, due_date, priority):
        """
        初始化一个工件对象。

        属性 (Attributes):
        ----------
        id : int
            工件的唯一标识符。
        operations : list[Operation]
            一个按顺序排列的 `Operation` 对象列表，代表了该工件的加工流程。
        arrival_time : float
            工件到达生产系统的时间点。对应论文中的 A_i。
        due_date : float
            工件的期望交付日期。对应论文中的 D_i。
        priority : int or float
            工件的优先级，用于计算加权延迟时间。对应论文中的 Pr_i。

        # 内部状态属性
        current_op_index : int
            一个指针，指向当前待调度的工序在 `operations` 列表中的索引。
        status : str
            工件的当前状态，可以是：
            - 'pending': 尚未到达系统。
            - 'waiting': 已到达系统，等待被调度。
            - 'completed': 所有工序都已完成。
        completion_time : float or None
            工件最后一个工序的实际完成时间。
        """
        self.id = id
        self.operations = operations
        self.arrival_time = arrival_time
        self.due_date = due_date
        self.priority = priority

        # --- 时间属性 --
        self.last_scheduled_op_finish_time = 0.0   # 追踪该工件最后一个已调度工序的完工时间
        self.last_completed_op_finish_time = 0.0  # 真实的、基于物理事件的完成时间

        # --- 进度指针 ---
        self.scheduled_op_idx = 0  # 跟踪调度进度。指向下一个“待调度”的工序索引
        self.completed_op_idx = 0  # 跟踪物理完成进度。指向下一个“待完成”的工序索引

        # --- 状态属性 ---
        self.status = 'pending'  # pending, waiting, scheduled, completed
        self.completion_time = None

    def get_next_operation_to_schedule(self):
        """
        获取当前待调度的工序。

        返回 (Returns):
        -------
        Operation or None
           返回下一个需要被调度的 `Operation` 对象。如果所有工序都已完成，则返回 None。
        """
        if self.is_fully_scheduled():
            return None
        return self.operations[self.scheduled_op_idx]

    def advance_schedule_pointer(self, steps=1):
        """
        推进调度指针
        ----------
        steps : int, optional
           向前移动的工序数量 (默认为 1)。
        """
        self.scheduled_op_idx += steps

    def advance_completion_pointer(self, steps=1):
        """推进“物理完成”指针。"""
        self.completed_op_idx += steps

    def is_fully_scheduled(self):
        """
        检查工件是否已完成所有工序的调度。

        返回 (Returns):
        -------
        bool
           如果 `current_op_index` 已经超出了工序列表的范围，则返回 True，否则返回 False。
        """
        return self.scheduled_op_idx >= len(self.operations)

    def is_fully_completed(self):
        """检查此工件是否所有工序都已物理完成。"""
        return self.completed_op_idx >= len(self.operations)


class Machine:
    """
    代表车间里的一台物理机器 (M_k)，并维护其未来的任务日程表和实时状态。
    """

    def __init__(self, id):
        self.id = id

        # --- 实时状态属性 (保留！) ---
        self.status = 'idle'  # 'idle' 或 'busy'
        self.current_job_id = None
        self.current_op_id = None

        # --- 累计与历史属性 (保留！) ---
        self.total_workload = 0.0

        # --- 未来日程表属性 (核心) ---
        # schedule 是一个按“开始时间”排序的列表，存储元组:
        # (start_time, finish_time, job_id, op_id)
        self.schedule = []
        # 新增属性，用于追踪故障状态
        self.is_broken = False

    def get_earliest_available_time(self):
        """返回这台机器最后一个已安排任务的完成时间。"""
        if self.is_broken:
            return float('inf')  # 如果机器故障，则认为是无限晚
        if not self.schedule:
            return 0.0
        # return self.schedule[-1][1]
        # 安全地获取最后一个任务的完成时间
        return max(task[1] for task in self.schedule) if self.schedule else 0.0

    def add_to_schedule(self, unit, start_time, finish_time):
        """将一个已决策的调度单元添加到机器的日程表中。"""
        if self.is_broken:
            # 增加一个安全检查，理论上不应该发生
            print(f"警告: 尝试向故障中的机器 {self.id} 添加任务。")
            return

        op = unit.operations[0]
        new_task = (start_time, finish_time, op.job_id, op.op_id)
        self.schedule.append(new_task)
        self.schedule.sort(key=lambda x: x[0])

        processing_time = finish_time - start_time
        self.total_workload += processing_time

    def update_state(self, current_time):
        """
        【核心改变】根据当前时间和日程表，更新机器的实时状态。
        这个方法应该在每次 Fjsp.step() 处理完一个事件后被调用。
        """
        # 如果机器是故障状态，则直接返回，其状态由修复事件改变
        if self.is_broken:
            self.status = 'broken'
            self.current_job_id = None
            self.current_op_id = None
            return

        # 清理已经完成的旧任务
        self.schedule = [task for task in self.schedule if task[1] > current_time]

        # 检查当前是否有任务正在进行
        task_in_progress = None
        for task in self.schedule:
            start, finish, job_id, op_id = task
            if start <= current_time < finish:
                task_in_progress = task
                break

        if task_in_progress:
            self.status = 'busy'
            self.current_job_id = task_in_progress[2]
            self.current_op_id = task_in_progress[3]
        else:
            self.status = 'idle'
            self.current_job_id = None
            self.current_op_id = None

    def __repr__(self):
        available_at = self.get_earliest_available_time()
        return (f"Machine(id={self.id}, status='{self.status}', "
                f"available_at={available_at:.2f}, "
                f"queued={len(self.schedule)})")


@dataclass
class MachineBreakdown:
    """
    一个数据类，用于存储一次机器故障事件的信息。
    """
    machine_id: int
    start_time: float
    repair_time: float  # 修复时长，而不是修复完成的绝对时间


@dataclass
class SchedulingUnit:
    """
    一个数据类，代表一个不可分割的调度单元。

    它被用作 scheduling_env, rules, 和 fjsp 模块之间信息传递的容器。
    """
    job_id: int
    operations: List[Operation]  # 要被一起调度的工序列表
    # 'normal', 'homogeneous', 或 'heterogeneous' { heterogeneous_part1 heterogeneous_part2 }
    constraint_type: str

    def __repr__(self):
        op_ids = [op.op_id for op in self.operations]
        return (f"Unit(J{self.job_id}, Ops{op_ids}, "
                f"type='{self.constraint_type}')")