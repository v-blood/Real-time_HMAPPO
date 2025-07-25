"""
工序和机器选择规则
"""

# src/envs/rules.py

import random
import numpy as np

from src.envs.structures import SchedulingUnit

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

    T_cur = np.mean([m.get_earliest_available_time() for m in sim.machines])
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
    T_cur = np.mean([m.get_earliest_available_time() for m in sim.machines]) if sim.machines else 0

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
    T_cur = np.mean([m.get_earliest_available_time() for m in sim.machines]) if sim.machines else 0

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
    T_cur = np.mean([m.get_earliest_available_time() for m in sim.machines]) if sim.machines else 0.0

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
    T_cur = np.mean([m.get_earliest_available_time() for m in sim.machines]) if sim.machines else 0.0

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
    为调度单元选择最优的机器，并立即注册这个调度决策。
    """
    if unit.constraint_type == 'heterogeneous':
        best_choice = _call_heterogeneous_machine_rule(sim, unit, rule_index)
    else:
        # 同构工序或者普通工序
        # 确定 first_op 的候选机器, 同构链中工序的机器候选集相同
        first_op = unit.operations[0]
        candidate_machines = [sim.machines[m_id] for m_id in first_op.available_machines]
        # 调用规则函数，它返回一个包含(machine, start_time, finish_time)的元组
        best_choice = _call_machine_rule(sim, unit, candidate_machines, rule_index)

    # 2. 执行调度
    if best_choice:
        # 对于异构对，best_choice 应该包含两台机器和它们的时间
        if unit.constraint_type == 'heterogeneous':
            m1, s1, f1, m2, s2, f2 = best_choice
            sim.apply_action_heterogeneous(unit, m1.id, s1, f1, m2.id, s2, f2)
        else:
            machine, start_time, finish_time = best_choice
            sim.apply_action(unit, machine.id, start_time, finish_time)

        # todo:为了写入 log 日志便于 debug,暂时把 best_choice 返回来
        return best_choice

    # todo:为了写入 log 日志便于 debug,暂时把 best_choice 返回来
    return best_choice


def _call_machine_rule(sim, unit, machines, rule_index, last_op_completion_time=None):
    """为一个工序或者工序链选出一台机器。"""

    if rule_index == 0:
        return _get_best_choice_by_score(sim, unit, machines, lambda m, s, f, p: s, last_op_completion_time)
    elif rule_index == 1:
        score_func = lambda m, s, f, p: m.total_workload / (m.get_earliest_available_time() + 1e-6)
        return _get_best_choice_by_score(sim, unit, machines, score_func, last_op_completion_time)
    elif rule_index == 2:
        return _get_best_choice_by_score(sim, unit, machines, lambda m, s, f, p: m.total_workload, last_op_completion_time)
    elif rule_index == 3:
        return _get_best_choice_by_score(sim, unit, machines, lambda m, s, f, p: p, last_op_completion_time)
    elif rule_index == 4:
        return _get_best_choice_by_score(sim, unit, machines, lambda m, s, f, p: f, last_op_completion_time)
    elif rule_index == 5:
        return _machine_rule_6_Random(sim, unit, machines)
    else:
        raise ValueError(f"未知的机器分配规则索引: {rule_index}")


def _calculate_unit_proc_time(unit, machine):
    """计算一个调度单元在特定机器上的总加工时间。"""
    return sum(op.processing_times[machine.id] for op in unit.operations)


def _get_best_choice_by_score(sim, unit, machines, score_func, find_min=True, last_op_completion_time=None):
    """
    一个通用的辅助函数，用于为普通和同构单元寻找最优选择。
    """
    # 该工序的前序完成时间
    if last_op_completion_time is None:
        job = sim.uncompleted_jobs[unit.job_id]
        last_op_completion_time = job.last_op_completion_time

    best_choices = []  # 不再只存一个，而是存所有得分最优的选项
    best_score = float('inf') if find_min else float('-inf')

    for machine in machines:
        # 1. 计算开始和结束时间
        start_time = max(machine.get_earliest_available_time(), last_op_completion_time)
        proc_time = _calculate_unit_proc_time(unit, machine)
        finish_time = start_time + proc_time

        # 2. 计算得分
        current_score = score_func(machine, start_time, finish_time, proc_time)

        # 3. 更新最优选择
        if (find_min and current_score < best_score) or (not find_min and current_score > best_score):
            best_score = current_score
            best_choices = [(machine, start_time, finish_time)]
        elif current_score == best_score:
            # 发现了得分相同的选项，将其加入列表
            best_choices.append((machine, start_time, finish_time))

    # 如果找到了任何最优选择，就从列表中随机返回一个
    if best_choices:
        return random.choice(best_choices)

    # todo: 这里应该弹出报错，而不是返回 None, 肯定会选出一个机器的
    # 如果没有找到任何选择（例如，machines列表为空），返回None
    return None


def _call_heterogeneous_machine_rule(sim, unit, rule_index):
    """
    为异构对选择机器，严格遵循论文中描述的两步贪心法。
    """
    op1, op2 = unit.operations[0], unit.operations[1]
    job = sim.uncompleted_jobs[unit.job_id]

    # --- 第一步: 为 Op1 选择最优机器 M1 ---
    candidate_machines_m1 = [sim.machines[m_id] for m_id in op1.available_machines]

    # 调用规则函数，为Op1找到最优选择
    # 我们需要一个临时的、只包含Op1的unit
    temp_unit_op1 = SchedulingUnit(unit.job_id, [op1], 'normal')
    choice1 = _call_machine_rule(sim, temp_unit_op1, candidate_machines_m1, rule_index)
    m1, s1, f1 = choice1

    # --- 第二步: 基于第一步的结果，为 Op2 选择最优机器 M2 ---
    # T_earliest 就是 f1
    T_earliest = f1

    # op_2 的候选机器, instance_generator add_no_wait... 的时候, 检查并避免了“死胡同”情况
    candidate_machines_m2 = [sim.machines[m_id] for m_id in op2.available_machines if m_id != m1.id]

    if not candidate_machines_m2:
        print("="*10 + "异构工序机器选择错误" + "="*10)
        print(f"job_id = {job.id}, op_1: {op1.op_id}")

    # 工序 2 的 last_op_completion_time = T_earliest
    temp_unit_op2 = SchedulingUnit(unit.job_id, [op2], 'normal')
    choice2 = _call_machine_rule(sim, temp_unit_op2, candidate_machines_m2, rule_index,
                                        last_op_completion_time=T_earliest)
    if not choice2:
        raise ValueError("异构工序机器选择错误")

    m2, s2, f2 = choice2

    # 返回完整的、可能带有等待的调度方案
    return (m1, s1, f1, m2, s2, f2)


def _machine_rule_6_Random(sim, unit, machines):
    """规则6: 随机选择"""
    if not machines: return None

    job = sim.uncompleted_jobs[unit.job_id]
    random_machine = random.choice(machines)
    proc_time = _calculate_unit_proc_time(unit, random_machine)
    start_time = max(random_machine.get_earliest_available_time(), job.last_op_completion_time)
    finish_time = start_time + proc_time

    return random_machine, start_time, finish_time


