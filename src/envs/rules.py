"""
工序和机器选择规则
"""

# src/envs/rules.py

import random
import numpy as np

from src.envs.defs import SchedulingUnit

"""
这个模块实现了论文中定义的所有调度规则。
这些规则是智能体可以采取的“原子动作”。
"""


# ==========================================================
# Section 1: 辅助函数 (直接定义在rules.py内部)
# ==========================================================

def _get_avg_proc_time(operation):
    """计算一个工序的平均加工时间 t_bar_{i,j}"""
    if not operation.processing_times:
        return 0.0
    return np.mean(list(operation.processing_times.values()))


def _get_tardy_jobs_set(sim, jobs):
    """
    计算并返回用于调度规则的 ETJ(t) 集合。
    此实现严格遵循论文 V-B 节的简单定义。
    ETJ(t) = {i | OP_i(t) < n_i && D_i < max(T_cur, C_{i,OP_i(t)})}
    """
    if not sim.machines:
        return set()

    T_cur = np.mean([m.available_time for m in sim.machines])
    tardy_jobs_set = set()

    for job in jobs:
        # 条件1: OP_i(t) < n_i (工件未完成) - 这个条件在调用时已经满足

        # 条件2: D_i < max(T_cur, C_{i,OP_i(t)})
        est_start_time = max(T_cur, job.last_op_completion_time)
        if job.due_date < est_start_time:
            tardy_jobs_set.add(job)

    return tardy_jobs_set


# ==========================================================
# Section 1: 工件选择规则 (Job Selection Rules)
# ==========================================================


def select_job(sim, rule_index):
    """
    根据给定的规则索引，从待处理的工件中选择一个。

    参数:
    sim (Fjsp): 物理模拟器实例。
    rule_index (int): 规则的索引 (0-4, 对应论文的规则1-5)。

    返回:
    Job or None: 被选中的工件对象，如果没有可选工件则返回None。
    """
    uncompleted_jobs = [j for j in sim.uncompleted_jobs.values() if not j.is_completed()]
    if not uncompleted_jobs:
        return None

    # 调用对应的规则函数
    if rule_index == 0:
        return _job_rule_1(sim, uncompleted_jobs)
    elif rule_index == 1:
        return _job_rule_2(sim, uncompleted_jobs)
    elif rule_index == 2:
        return _job_rule_3(sim, uncompleted_jobs)
    elif rule_index == 3:
        return _job_rule_4(sim, uncompleted_jobs)
    elif rule_index == 4:
        return _job_rule_5(sim, uncompleted_jobs)
    else:
        raise ValueError(f"未知的工件选择规则索引: {rule_index}")


def _job_rule_1(sim, jobs):
    """
    规则1: 论文中的 Job Selection Rule 1 - 精确实现
    目标是最小化因迟到带来的总体损失，而不是简单地减少总迟到时间
    """
    tardy_jobs = list(_get_tardy_jobs_set(sim, jobs))
    T_cur = np.mean([m.available_time for m in sim.machines]) if sim.machines else 0

    if not tardy_jobs:
        def score(job):
            est_start = max(T_cur, job.last_op_completion_time)  # Estimated Start Time
            rem_ops_count = len(job.operations) - job.current_op_index
            # 预估剩余缓冲时间(这个值越小，工件就越紧急) / 剩余待完成工序数
            return (job.due_date - est_start) / (rem_ops_count + 1e-6) * (1 / job.priority)
        return min(jobs, key=score)
    else:
        def score(job):
            est_start = max(T_cur, job.last_op_completion_time)
            rem_ops_list = job.operations[job.current_op_index:]
            total_avg_rem_time = sum(_get_avg_proc_time(op) for op in rem_ops_list)
            est_finish = est_start + total_avg_rem_time  # 预估最终完成时间
            return (est_finish - job.due_date) * job.priority
        return max(tardy_jobs, key=score)


def _job_rule_2(sim, jobs):
    """规则2: 论文中的 Job Selection Rule 2 - 精确实现"""
    tardy_jobs = list(_get_tardy_jobs_set(sim, jobs))
    T_cur = np.mean([m.available_time for m in sim.machines]) if sim.machines else 0

    if not tardy_jobs:
        def score(job):
            est_start = max(T_cur, job.last_op_completion_time)
            rem_ops_list = job.operations[job.current_op_index:]
            total_avg_rem_time = sum(_get_avg_proc_time(op) for op in rem_ops_list)
            return (job.due_date - est_start) / (total_avg_rem_time + 1e-6) * (1 / job.priority)
        return min(jobs, key=score)
    else:
        def score(job):
            est_start = max(T_cur, job.last_op_completion_time)
            rem_ops_list = job.operations[job.current_op_index:]
            total_avg_rem_time = sum(_get_avg_proc_time(op) for op in rem_ops_list)
            return (est_start + total_avg_rem_time - job.due_date) * job.priority
        return max(tardy_jobs, key=score)


def _job_rule_3(sim, jobs):
    """
    规则3: 论文中的 Job Selection Rule 3 - 最终精确实现。

    该规则采用统一的评分框架，为每个工件计算一个分数，然后选择分数最高的工件。
    计分方式根据工件是否预估会拖期而有所不同。
    """
    # 预计算 T_cur，因为它对所有工件都是共享的
    T_cur = np.mean([m.available_time for m in sim.machines]) if sim.machines else 0.0

    def score(job):
        """
        为单个工件计算其在规则3下的得分。
        """
        # 1. 预计算该工件的启发式值
        # 预估开始时间
        est_start = max(T_cur, job.last_op_completion_time)

        # 预估剩余加工时间
        remaining_ops_list = job.operations[job.current_op_index:]
        total_avg_rem_time = sum(_get_avg_proc_time(op) for op in remaining_ops_list)

        # 预估最终完成时间
        est_finish = est_start + total_avg_rem_time

        # 2. 计算核心指标：预估拖期量 (Tardiness)
        # 如果为负，则其绝对值代表缓冲时间 (Slack)
        tardiness = est_finish - job.due_date

        # 3. 根据论文公式，应用不同的加权策略
        if tardiness < 0:
            # 情况A: 预估不会拖期 (est_finish < D_i)
            # 得分就是负的缓冲时间，不使用优先级加权。
            # 一个更大的负数（缓冲更多）得分更低。
            return tardiness
        else:
            # 情况B: 预估会拖期或正好完成 (est_finish >= D_i)
            # 得分是拖期量乘以优先级，以放大其严重性。
            return tardiness * job.priority

    # 最终决策：从所有未完成的工件中，选择得分最高的那个。
    return max(jobs, key=score)


def _job_rule_4(sim, jobs):
    """规则4: 论文中的 Job Selection Rule 4 - 最终精确实现"""
    tardy_jobs = list(_get_tardy_jobs_set(sim, jobs))
    T_cur = np.mean([m.available_time for m in sim.machines]) if sim.machines else 0.0

    if not tardy_jobs:
        # "和平时期": 优先处理刚开始的工件
        def score(job):
            # 防止除以零
            if len(job.operations) == 0: return float('inf')

            completion_rate = job.current_op_index / len(job.operations)
            est_start = max(T_cur, job.last_op_completion_time)
            slack_time = job.due_date - est_start

            # 按照公式: (OP/n) * (D - est_start) * (1/Pr)
            return completion_rate * slack_time * (1 / job.priority)

        # 选择得分最低的
        return min(jobs, key=score)
    else:
        # "紧急状态": 优先抢救刚开始的拖期工件
        def score(job):
            # 防止除以零
            if job.current_op_index == 0:
                # 如果一个工件还没开始就要拖期，给它一个极大的分数优先处理
                return float('inf')

            # n / OP
            remaining_work_ratio_inv = len(job.operations) / job.current_op_index

            est_start = max(T_cur, job.last_op_completion_time)
            rem_ops_list = job.operations[job.current_op_index:]
            total_avg_rem_time = sum(_get_avg_proc_time(op) for op in rem_ops_list)
            est_finish = est_start + total_avg_rem_time

            # 加权预估拖期量
            weighted_tardiness = (est_finish - job.due_date) * job.priority

            # 按照公式: (n/OP) * (est_finish - D) * Pr
            return remaining_work_ratio_inv * weighted_tardiness

        # 选择得分最高的
        return max(tardy_jobs, key=score)


def _job_rule_5(sim, jobs):
    """规则5: 随机选择"""
    return random.choice(jobs)


# ==========================================================
# Section 2: 机器分配规则 (Machine Assignment Rules)
# ==========================================================

def assign_machine(sim, unit, rule_index):
    """
    根据给定的规则索引，为调度单元选择机器并执行调度。
    在 agent 与环境交互的时候，先选择 job, 判断该 job 的下一道工序类型：
        {
        normal, 以该工序为一个调度单元
        homogeneous, 以工序链组成一个调度单元
        heterogeneous, 以工序对组成一个调度单元
        }
    """
    # ----------------------------------------------------------
    # 1. 确定可选的空闲机器
    # ----------------------------------------------------------
    machine_ids = []

    first_op = unit.operations[0]

    if unit.constraint_type == 'homogeneous':
        # 对于同构链，需要找到所有工序的公共可用机器
        common_machines = set(first_op.available_machines)
        for op in unit.operations[1:]:
            common_machines.intersection_update(op.available_machines)
        candidate_machine_ids = list(common_machines)
    else:
        # 对于普通或异构工序，只考虑第一个工序的可选机器
        candidate_machine_ids = first_op.available_machines

    # 筛选出当前空闲的机器
    idle_candidate_machines = [m for m in sim.machines if m.id in candidate_machine_ids and m.status == 'idle']

    if not idle_candidate_machines:
        # 没有可用的机器，无法调度
        return False
    # ----------------------------------------------------------
    # 2. 执行调度
    # ----------------------------------------------------------
    # 对于异构情况，还需要为第二个工序选择机器
    if unit.constraint_type == 'heterogeneous':
        op1, op2 = unit.operations[0], unit.operations[1]
        # 1. 为 Op1 选择机器
        # 创建一个临时的、只包含Op1的unit，以便复用规则函数
        temp_unit_op1 = SchedulingUnit(unit.job_id, [op1], 'normal')
        m1 = _call_machine_rule(sim, temp_unit_op1, idle_candidate_machines, rule_index)

        if not m1:
            return  # 如果没选出第一台机器，则无法继续

        # 2. 为 Op2 选择机器
        # 候选机器是所有能处理Op2的空闲机器，且不能是m1
        idle_machines_for_op2 = [
            m for m in sim.machines
            if m.status == 'idle' and m.id in op2.available_machines and m.id != m1.id
        ]
        if not idle_machines_for_op2:
            return False # 没有可用的第二台机器

        # 再次调用同一个规则
        temp_unit_op2 = SchedulingUnit(unit.job_id, [op2], 'normal')
        m2 = _call_machine_rule(sim, temp_unit_op2, idle_machines_for_op2, rule_index)

        if not m2:
            return False  # 如果没选出第二台机器，则无法继续

        # 3. 组合决策并执行
        machine_ids = [m1.id, m2.id]
        sim.apply_action(unit, machine_ids)

    else:  # 普通或同构工序
        machine_to_assign = _call_machine_rule(sim, unit, idle_candidate_machines, rule_index)
        if machine_to_assign:
            machine_ids = [machine_to_assign.id]
            sim.apply_action(unit, machine_ids)
    return machine_ids


def _call_machine_rule(sim, unit, machines, rule_index):
    """一个辅助函数，用于调用具体的规则函数。"""
    if rule_index == 0:
        return _machine_rule_1_EAT(sim, unit, machines)
    elif rule_index == 1:
        return _machine_rule_2_LU(sim, unit, machines)
    elif rule_index == 2:
        return _machine_rule_3_LW(sim, unit, machines)
    elif rule_index == 3:
        return _machine_rule_4_SPT(sim, unit, machines)
    elif rule_index == 4:
        return _machine_rule_5_EFT(sim, unit, machines)
    elif rule_index == 5:
        return _machine_rule_6_Random(sim, unit, machines)
    else:
        raise ValueError(f"未知的机器分配规则索引: {rule_index}")

def _machine_rule_1_EAT(sim, unit, machines):
    """规则1: 最早可用时间 (Earliest Available Time, EAT)"""
    # C_{i,j-1} 是 job.last_op_completion_time
    job = sim.uncompleted_jobs[unit.job_id]
    # 机器的实际可用时间是 max(机器自身空闲时间, 工件前序工序完成时间)
    return min(machines, key=lambda m: max(m.available_time, job.last_op_completion_time))


def _machine_rule_2_LU(sim, unit, machines):
    """规则2: 最低利用率 (Lowest Utilization)"""

    def get_util(machine):
        return machine.total_workload / machine.available_time if machine.available_time > 0 else 0

    return min(machines, key=get_util)


def _machine_rule_3_LW(sim, unit, machines):
    """规则3: 最低负载 (Lowest Workload)"""
    return min(machines, key=lambda m: m.total_workload)


def _machine_rule_4_SPT(sim, unit, machines):
    """规则4: 最短处理时间 (Shortest Processing Time, SPT)"""

    # 对于链，应该考虑整个链的总加工时间
    def get_total_spt(machine):
        return sum(op.processing_times[machine.id] for op in unit.operations)

    return min(machines, key=get_total_spt)


def _machine_rule_5_EFT(sim, unit, machines):
    """规则5: 最早完成时间 (Earliest Finish Time, EFT)"""
    job = sim.uncompleted_jobs[unit.job_id]

    def get_eft(machine):
        start_time = max(machine.available_time, job.last_op_completion_time)
        total_processing_time = sum(op.processing_times[machine.id] for op in unit.operations)
        return start_time + total_processing_time

    return min(machines, key=get_eft)


def _machine_rule_6_Random(sim, unit, machines):
    """规则6: 随机选择"""
    return random.choice(machines)


# ==========================================================
# Section 3: 主程序入口 (用于测试)
# ==========================================================

if __name__ == '__main__':

    # 为了测试，需要一个模拟的Fjsp环境

    # 动态导入
    import sys, os

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    sys.path.insert(0, project_root)
    from src.envs.fjsp import Fjsp, Job, Operation, Machine

    # ================== 修正测试代码 ==================

    print("--- 测试工件选择规则 ---")

    # 为测试工件创建至少一个工序
    op1 = Operation(1, 0, [0], {0: 10})
    op2 = Operation(2, 0, [1], {1: 15})

    # 创建工件时传入非空的工序列表
    job1 = Job(1, [op1], 10, 100, 1)  # 到达早
    job2 = Job(2, [op2], 20, 90, 5)  # 截止日期早，优先级高

    mock_sim = Fjsp(num_machines=2, initial_jobs=[])
    mock_sim.uncompleted_jobs = {1: job1, 2: job2}

    # 现在 j.is_completed() 会返回 False, 测试可以正常进行

    # 测试规则
    selected = select_job(mock_sim, 0)  # 规则1: 最早到达
    print(f"规则1 (最早到达) 选择: Job {selected.id}")
    assert selected.id == 1

    selected = select_job(mock_sim, 1)  # 规则2: 最早截止
    print(f"规则2 (最早截止) 选择: Job {selected.id}")
    assert selected.id == 2

    selected = select_job(mock_sim, 2)  # 规则3: 最高优先级
    print(f"规则3 (最高优先级) 选择: Job {selected.id}")
    assert selected.id == 2

    selected = select_job(mock_sim, 4)  # 规则5: 随机
    print(f"规则5 (随机) 选择: Job {selected.id}")
    assert selected.id in [1, 2]
    print("工件选择规则测试通过!\n")

    print("--- 测试机器分配规则 ---")
    op_to_schedule = Operation(1, 0, [0, 1], {0: 10, 1: 20})
    # 我们只需要一个工件来测试机器分配
    job_for_machine_test = Job(1, [op_to_schedule], 0, 50, 1)

    # 创建一个新的、干净的模拟器
    sim_for_machine_test = Fjsp(num_machines=2, initial_jobs=[])
    sim_for_machine_test.uncompleted_jobs = {1: job_for_machine_test}

    sim_for_machine_test.machines[0].available_time = 15
    sim_for_machine_test.machines[1].available_time = 10  # M1 更早可用
    sim_for_machine_test.machines[0].total_workload = 100
    sim_for_machine_test.machines[1].total_workload = 120  # M0 负载更低
    sim_for_machine_test.current_time = 12

    # 测试规则1: EAT
    assign_machine(sim_for_machine_test, job_for_machine_test, 0)
    print(f"规则1 (EAT) 决策后，机器1的状态: {sim_for_machine_test.machines[1].status}")
    assert sim_for_machine_test.machines[1].status == 'busy'  # 应该选择M1

    # 重置状态以测试下一个规则
    sim_for_machine_test.machines[1].release()
    sim_for_machine_test.machines[1].total_workload -= op_to_schedule.processing_times[1]  # 回滚
    job_for_machine_test.current_op_index = 0  # 回滚工件进度

    # 测试规则4: SPT
    assign_machine(sim_for_machine_test, job_for_machine_test, 3)
    print(f"规则4 (SPT) 决策后，机器0的状态: {sim_for_machine_test.machines[0].status}")
    assert sim_for_machine_test.machines[0].status == 'busy'  # 应该选择M0，因为其加工时间更短
    print("机器分配规则测试通过!")