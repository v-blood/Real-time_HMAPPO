"""
柔性调度车间基本类
-Operation
-Job
-Machine
"""
import heapq
import itertools
import logging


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
        self.last_op_completion_time = 0.0  # 追踪该工件最后一个已调度工序的完工时间

        self.current_op_index = 0
        self.status = 'pending'
        self.completion_time = None

    def get_next_operation(self):
        """
        获取当前待调度的工序。

        返回 (Returns):
        -------
        Operation or None
           返回下一个需要被调度的 `Operation` 对象。如果所有工序都已完成，则返回 None。
        """
        if self.is_completed():
            return None
        return self.operations[self.current_op_index]

    def advance_to_next_op(self, steps=1):
        """
        将工件的进度指针向前移动指定的步数。

        通常在调度一个或多个（如无等待链）工序后调用。

        参数 (Parameters):
        ----------
        steps : int, optional
           向前移动的工序数量 (默认为 1)。
        """
        self.current_op_index += steps

    def is_completed(self):
        """
        检查工件是否已完成所有工序。

        返回 (Returns):
        -------
        bool
           如果 `current_op_index` 已经超出了工序列表的范围，则返回 True，否则返回 False。
        """
        return self.current_op_index >= len(self.operations)


class Machine:
    """
    代表车间里的一台物理机器 (M_k)。

    它维护了机器的动态状态，如是否空闲、何时可用，以及当前正在处理的任务信息。
    """
    def __init__(self, id):
        """
        初始化一个机器对象。

        属性 (Attributes):
        ----------
        id : int
           机器的唯一标识符。
        status : str
           机器的当前状态，可以是：
           - 'idle': 空闲，可以接受新任务。
           - 'busy': 正在处理任务。
           - 'down': 发生故障，不可用（可作为未来扩展）。
        available_time : float
           机器下次变为'idle'状态的时间点。这是决策时的关键信息。
           在仿真开始时为 0。对应论文中的 CT_k(t)。
        current_job_id : int or None
           如果机器状态为'busy'，则记录当前正在处理的工件ID。
        current_op_id : int or None
           如果机器状态为'busy'，则记录当前正在处理的工序ID。
        """
        self.id = id
        self.status = 'idle'
        self.available_time = 0.0
        self.current_job_id = None
        self.current_op_id = None
        self.total_workload = 0.0  # 追踪这台机器上已分配工序的总加工时间
        self.last_op_completion_time = 0.0  # 记录最后一个任务的完成时间，方便计算U_k

    def schedule_job(self, job_id, op_id, start_time, completion_time, processing_time):
        """
        将一个任务调度到这台机器上，并更新其状态。

        这个方法由仿真环境调用，用于执行一个调度决策。

        参数 (Parameters):
        ----------
        job_id : int
            被调度工件的ID。
        op_id : int
            被调度工序的ID。
        start_time : float
            任务在这台机器上开始执行的时间。
        completion_time : float
            任务在这台机器上完成的时间。
        """
        self.status = 'busy'
        self.current_job_id = job_id
        self.current_op_id = op_id
        self.available_time = completion_time
        self.last_op_completion_time = completion_time
        self.total_workload += processing_time

    def release(self):
        """
        当一个任务完成后，释放机器，使其变为空闲状态。
        """
        self.status = 'idle'
        self.current_job_id = None
        self.current_op_id = None

    def __repr__(self):
        return (f"Machine(id={self.id}, status='{self.status}', "
                f"available_at={self.available_time:.2f}, "
                f"workload={self.total_workload:.2f})")


class Fjsp:
    """
    一个事件驱动的柔性作业车间物理模拟器。

    这个类是整个仿真的核心引擎，负责管理时间、事件、
    以及执行由上层(scheduling_env.py)传来的调度决策。
    """

    def __init__(self, num_machines, initial_jobs):
        """
        初始化物理模拟器。

        参数:
        num_machines (int): 机器总数。
        initial_jobs (list[Job]): 初始的工件列表。
        """
        self.machines = [Machine(i) for i in range(num_machines)]

        self.current_time = 0.0
        # 事件队列: (event_time, event_type, event_data)
        self.event_queue = []

        self.uncompleted_jobs = {}
        self.completed_jobs = []

        # 创建一个唯一的、无限的计数器
        self.unique_counter = itertools.count()

        # 初始化事件队列，首先是所有工件的到达事件
        for job in initial_jobs:
            unique_id = next(self.unique_counter)
            heapq.heappush(self.event_queue, (job.arrival_time, unique_id, 'JOB_ARRIVAL', job))

    def step(self):
        """
        向前走一步，处理下一个事件。
        如果事件队列为空，则返回 False，表示仿真结束。

        取出事件，并且处理事件
        """
        if not self.event_queue:
            return False

        # 从事件队列中取出时间最早的事件
        event_time, _, event_type, event_data = heapq.heappop(self.event_queue)

        # 将仿真时间直接“跳跃”到这个事件的发生时间
        self.current_time = event_time

        # 根据事件类型调用不同的处理函数
        if event_type == 'JOB_ARRIVAL':
            self._handle_job_arrival(event_data)
        elif event_type == 'OPERATION_COMPLETION':
            self._handle_operation_completion(event_data)

        return True

    def _handle_job_arrival(self, job):
        """处理工件到达事件。"""
        job.status = 'waiting'
        self.uncompleted_jobs[job.id] = job

    def _handle_operation_completion(self, completion_data):
        """
        处理工序完成事件。
        参数:
        completion_data (dict): 一个包含 {job_id, op_id, machine_id} 的字典。
        """

        job_id = completion_data['job_id']
        op_id = completion_data['op_id']
        machine_id = completion_data['machine_id']

        machine = self.machines[machine_id]
        # 释放机器
        machine.release()

        # 检查工件是否因此次完成而全部完成
        job = self.uncompleted_jobs.get(job_id)
        if job and job.is_completed():
            job.status = 'completed'
            job.completion_time = self.current_time
            self.completed_jobs.append(self.uncompleted_jobs.pop(job_id))

    def _handle_machine_breakdown(self, machine_id):
        ...  # todo

    def apply_action(self, unit, machine_ids):
        # logger = logging.getLogger("debug_logger")
        # logger.info(f"processing unit: {repr(unit)}")
        # logger.info(f"selected machines: {machine_ids}")
        """
        todo 这部分逻辑我后边回头再看看
        执行一个调度决策 (完整版)。

        参数:
        unit (SchedulingUnit): 要被调度的单元 (包含工序和约束类型)。
        machine_ids (list[int]): 为该单元选择的机器ID列表。
                                 对于普通和同构，列表长度为1。
                                 对于异构，列表长度为2。
        """
        job = self.uncompleted_jobs[unit.job_id]

        # ======================================================
        # 分支 1: 普通工序
        # ======================================================
        if unit.constraint_type == 'normal':
            operation = unit.operations[0]
            machine = self.machines[machine_ids[0]]

            start_time = max(self.current_time, machine.available_time, job.last_op_completion_time)
            processing_time = operation.processing_times[machine.id]
            completion_time = start_time + processing_time

            machine.schedule_job(job.id, operation.op_id, start_time, completion_time, processing_time)
            job.advance_to_next_op()
            job.last_op_completion_time = completion_time

            # 创建包含完整信息的事件数据
            event_data = {'job_id': job.id, 'op_id': operation.op_id, 'machine_id': machine.id}

            unique_id = next(self.unique_counter)
            heapq.heappush(self.event_queue, (completion_time, unique_id, 'OPERATION_COMPLETION', event_data))

        # ======================================================
        # 分支 2: 同构无等待链
        # ======================================================
        elif unit.constraint_type == 'homogeneous':
            machine = self.machines[machine_ids[0]]

            start_time = max(self.current_time, machine.available_time, job.last_op_completion_time)

            total_processing_time = 0
            current_op_start_time = start_time

            for op in unit.operations:
                p_time = op.processing_times[machine.id]
                # 在日志中可以打印每个子工序的时间，但事件只添加一个
                current_op_start_time += p_time
                total_processing_time += p_time

            final_completion_time = start_time + total_processing_time

            # 机器被整个链条锁定
            machine.schedule_job(job.id, unit.operations[-1].op_id, start_time, final_completion_time,
                                 total_processing_time)
            job.advance_to_next_op(steps=len(unit.operations))
            job.last_op_completion_time = final_completion_time

            # 创建包含完整信息的事件数据 (注意，我们只关心链的结束)
            event_data = {'job_id': job.id, 'op_id': unit.operations[-1].op_id, 'machine_id': machine.id}

            unique_id = next(self.unique_counter)
            heapq.heappush(self.event_queue, (final_completion_time, unique_id, 'OPERATION_COMPLETION', event_data))

        # ======================================================
        # 分支 3: 异构无等待对
        # ======================================================
        elif unit.constraint_type == 'heterogeneous':
            op1, op2 = unit.operations[0], unit.operations[1]
            m1, m2 = self.machines[machine_ids[0]], self.machines[machine_ids[1]]

            p_time1 = op1.processing_times[m1.id]
            p_time2 = op2.processing_times[m2.id]

            # 实现论文中精确的时间对齐逻辑
            # Op1 的“自然”开始时间
            natural_start_time1 = max(self.current_time, m1.available_time, job.last_op_completion_time)
            # Op1 的“自然”完成时间
            natural_finish_time1 = natural_start_time1 + p_time1

            # 检查是否需要为了对齐而延迟 Op1
            if m2.available_time > natural_finish_time1:
                # Op2 必须等到 m2 空闲才能开始，所以 Op1 的完成时间也必须是 m2.available_time
                # 因此，Op1 的开始时间被强制延迟
                final_start_time1 = m2.available_time - p_time1
            else:
                # 不需要延迟，Op1 可以按其自然时间开始
                final_start_time1 = natural_start_time1

            # 计算最终的时间点
            final_finish_time1 = final_start_time1 + p_time1
            final_start_time2 = final_finish_time1  # 确保无缝衔接
            final_finish_time2 = final_start_time2 + p_time2

            # 分别调度两个工序
            m1.schedule_job(job.id, op1.op_id, final_start_time1, final_finish_time1, p_time1)
            m2.schedule_job(job.id, op2.op_id, final_start_time2, final_finish_time2, p_time2)

            job.advance_to_next_op(steps=2)
            job.last_op_completion_time = final_finish_time2  # 更新为链的最终完成时间

            # 为两个工序分别创建包含完整信息的事件
            event_data1 = {'job_id': job.id, 'op_id': op1.op_id, 'machine_id': m1.id}
            event_data2 = {'job_id': job.id, 'op_id': op2.op_id, 'machine_id': m2.id}

            unique_id = next(self.unique_counter)
            # 为两个工序分别添加完成事件
            heapq.heappush(self.event_queue, (final_finish_time1, unique_id, 'OPERATION_COMPLETION', event_data1))
            heapq.heappush(self.event_queue, (final_finish_time2, unique_id, 'OPERATION_COMPLETION', event_data2))

    def is_decision_needed(self):
        """
        一个辅助方法，判断当前是否需要上层做出决策。
        """
        idle_machines = any(m.status == 'idle' for m in self.machines)
        pending_jobs = any(not j.is_completed() for j in self.uncompleted_jobs.values())
        # 机器故障 todo
        return idle_machines and pending_jobs


# --- 您已有的 if __name__ == '__main__' 部分 ---
if __name__ == '__main__':
    # ... 您的测试代码 ...
    op = Operation(1, 2, [3], {3: 10})  # 修正了参数使其合法
    print(op)
    job = Job(1, [op], 0, 50, 1)
    print(job)
    machine = Machine(3)
    print(machine)

    # 可以添加对 Fjsp 类的简单测试
    print("\n--- 测试 Fjsp 模拟器 ---")
    sim = Fjsp(num_machines=1, initial_jobs=[job])
    print("初始事件队列:", sim.event_queue)
    sim.step()  # 处理工件到达事件
    print(f"时间: {sim.current_time}, 未完成工件: {sim.uncompleted_jobs}")

    if sim.is_decision_needed():
        print("需要决策！")
        sim.apply_action(job_id=1, op_index=0, machine_id=0)  # 假设M0可以处理

    print("决策后事件队列:", sim.event_queue)
    sim.step()  # 处理工序完成事件
    print(f"时间: {sim.current_time}, 已完成工件: {sim.completed_jobs}")