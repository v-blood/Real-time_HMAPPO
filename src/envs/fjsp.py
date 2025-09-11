"""
柔性调度车间基本类
-Operation
-Job
-Machine
"""
import heapq
import itertools
import logging


from src.envs.structures import SchedulingUnit, Machine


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

        # 未完工工件
        self.uncompleted_jobs = {}
        # 已完工工件
        self.completed_jobs = []

        # 创建一个唯一的、无限的计数器
        self.unique_counter = itertools.count()

        # 标记是否是重调度点, {new job arrive, machine breakdown, machine is free}
        self.reschedule_request = False

        """
        用于判断 rescheduling request 的类别
        {
            job_arrival: 0, job.id
            machine_free: -1, machine.id
            machine_breakdown: ...
        }
        """
        self.signal = None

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

        import logging
        logger = logging.getLogger('debug_logger')  # 获取你的调试logger

        # 为了避免日志过长，只打印前5个事件
        queue_snapshot = [f"({evt[0]:.2f}, {evt[2]})" for evt in sorted(self.event_queue)[:5]]
        logger.debug(f"[QUEUE PEEK] at t={self.current_time:.2f}, queue_top_5: {queue_snapshot}")

        if not self.event_queue:
            return False

        # 从事件队列中取出时间最早的事件
        event_time, _, event_type, event_data = heapq.heappop(self.event_queue)

        # 将仿真时间直接“跳跃”到这个事件的发生时间
        self.current_time = event_time

        # 根据事件类型调用不同的处理函数
        if event_type == 'JOB_ARRIVAL':
            self.signal = self._handle_job_arrival(event_data)
        elif event_type == 'OPERATION_COMPLETION':
            self.signal = self._handle_operation_completion(event_data)

        # todo: 有必要吗，在处理事件的时候不就已经更新了机器的状态？
        # 每次事件处理后，都更新所有机器的实时状态
        for machine in self.machines:
            machine.update_state(self.current_time)

        return True

    def _handle_job_arrival(self, job):
        """处理工件到达事件。"""
        job.status = 'waiting'
        self.uncompleted_jobs[job.id] = job
        self.reschedule_request = True  # <<<< 新工件到达，请求重调度

        # todo: 返回值用作 log 日志
        return 0, job.id


    def _handle_operation_completion(self, event_data):
        """
        处理工序完成事件
        """
        machine_id, completed_unit = event_data
        job_id = completed_unit.job_id
        job = self.uncompleted_jobs.get(job_id)

        # 更新工件进度
        if not job:
            return  # 工件可能已经完成了

        job.last_completed_op_finish_time = self.current_time
        job.advance_completion_pointer(steps=len(completed_unit.operations))

        # 3. 检查工件是否真正“物理完成”
        if job.is_fully_completed():
            job.status = 'completed'
            job.completion_time = self.current_time
            # 只有在物理完成后，才从 uncompleted_jobs 移除
            self.completed_jobs.append(self.uncompleted_jobs.pop(job_id))

        # 更新机器状态和日程表
        self.machines[machine_id].update_state(self.current_time)

        # 检查机器是否被释放
        if self.machines[machine_id].status == 'idle':
            self.reschedule_request = True  # <<<< 机器被释放，请求重调度

            # todo 返回值用作 log 日志
            return -1, machine_id


    def _handle_machine_breakdown(self, machine_id):
        ...  # todo

    def apply_action(self, unit, machine_id, start_time, finish_time):
        """
        注册一个普通的或同构的调度决策。
        """
        machine = self.machines[machine_id]
        job = self.uncompleted_jobs[unit.job_id]
        if not job: return  # 安全检查

        # 1. 将这个任务添加到机器的日程表中
        machine.add_to_schedule(unit, start_time, finish_time)

        # 2. 更新工件的“最后一个已调度工序的完成时间”
        #    对于同构链，这个 f1 就是整个链的最终完成时间
        job.last_scheduled_op_finish_time = finish_time

        # 推进工件的调度指针
        job.advance_schedule_pointer(steps=len(unit.operations))

        # 检查工件是否全部完成,
        # 当一个工件被完全调度后，可以更新其状态，但不要从 uncompleted_jobs 移除
        if job.is_fully_scheduled():
            job.status = 'scheduled'

        # 更新机器的状态,
        machine.update_state(self.current_time)

        # 3. 将这个任务的“完成事件”添加到全局事件队列
        unique_id = next(self.unique_counter)

        # 事件的数据现在是 (machine_id, unit)，方便处理时知道是哪个单元完成了
        heapq.heappush(self.event_queue, (finish_time, unique_id, 'OPERATION_COMPLETION', (machine.id, unit)))

    def apply_action_heterogeneous(self, unit, m1_id, s1, f1, m2_id, s2, f2):
        """
        注册一个复杂的异构对调度决策。
        """
        m1 = self.machines[m1_id]
        m2 = self.machines[m2_id]
        job = self.uncompleted_jobs[unit.job_id]
        op1, op2 = unit.operations[0], unit.operations[1]

        # 1. 分别创建两个独立的调度单元，用于记录
        unit1 = SchedulingUnit(job.id, [op1], 'heterogeneous_part1')
        unit2 = SchedulingUnit(job.id, [op2], 'heterogeneous_part2')

        # 2. 将两个任务分别添加到对应机器的日程表中
        m1.add_to_schedule(unit1, s1, f1)
        m2.add_to_schedule(unit2, s2, f2)

        # 3. 更新工件的“最后一个已调度工序的完成时间”为第二个工序的完成时间
        job.last_scheduled_op_finish_time = f2

        # 更新工件和机器的状态
        job.advance_schedule_pointer(steps=2)

        # 检查工件是否全部完成
        if job.is_fully_scheduled():
            job.status = 'completed'

        m1.update_state(self.current_time)
        m2.update_state(self.current_time)

        # 4. 为两个任务分别创建“完成事件”并添加到全局事件队列
        uid1 = next(self.unique_counter)
        heapq.heappush(self.event_queue, (f1, uid1, 'OPERATION_COMPLETION', (m1.id, unit1)))

        uid2 = next(self.unique_counter)
        heapq.heappush(self.event_queue, (f2, uid2, 'OPERATION_COMPLETION', (m2.id, unit2)))

