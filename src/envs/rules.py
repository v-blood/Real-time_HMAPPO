"""
工序和机器选择规则 (面向对象重构版)
"""
import random
import numpy as np
from src.envs.structures import SchedulingUnit


# ==========================================================
# 辅助函数 (保持在模块级别，供两个类共享)
# ==========================================================
def _get_avg_proc_time(operation):
    """计算一个工序的平均加工时间 t_bar_{i,j}"""
    if not operation.processing_times:
        return 0.0
    return np.mean(list(operation.processing_times.values()))


# ==========================================================
# Section 1: 工件选择规则类 (JobRules)
# ==========================================================

class JobRules:
    """封装所有与工件选择相关的规则。"""

    @staticmethod
    def _get_tardy_jobs_set(sim, jobs):
        """计算并返回用于调度规则的 ETJ(t) 集合。"""
        if not sim.machines:
            return set()

        T_cur = np.mean([m.get_earliest_available_time() for m in sim.machines])
        tardy_jobs_set = set()

        for job in jobs:
            # 论文 V-B 节: D_i < max(T_cur, C_{i,OP_i(t)})
            # 在双指针模型下，C_{i,OP_i(t)} 对应 last_completed_op_finish_time
            # 但工件规则是基于预测的，所以使用 last_scheduled_op_finish_time 更合理
            est_start_time = max(T_cur, job.last_scheduled_op_finish_time)
            if job.due_date < est_start_time:
                tardy_jobs_set.add(job)
        return tardy_jobs_set

    @staticmethod
    def rule_1(sim, jobs):
        """规则1: 论文中的 Job Selection Rule 1"""
        tardy_jobs = list(JobRules._get_tardy_jobs_set(sim, jobs))
        T_cur = np.mean([m.get_earliest_available_time() for m in sim.machines]) if sim.machines else 0

        if not tardy_jobs:
            def score(job):
                est_start = max(T_cur, job.last_scheduled_op_finish_time)
                rem_ops_count = len(job.operations) - job.scheduled_op_idx
                return (job.due_date - est_start) / (rem_ops_count + 1e-6) * (1 / job.priority)

            return min(jobs, key=score)
        else:
            def score(job):
                est_start = max(T_cur, job.last_scheduled_op_finish_time)
                rem_ops_list = job.operations[job.scheduled_op_idx:]
                total_avg_rem_time = sum(_get_avg_proc_time(op) for op in rem_ops_list)
                est_finish = est_start + total_avg_rem_time
                return (est_finish - job.due_date) * job.priority

            return max(tardy_jobs, key=score)

    @staticmethod
    def rule_2(sim, jobs):
        """规则2: 论文中的 Job Selection Rule 2"""
        tardy_jobs = list(JobRules._get_tardy_jobs_set(sim, jobs))
        T_cur = np.mean([m.get_earliest_available_time() for m in sim.machines]) if sim.machines else 0

        if not tardy_jobs:
            def score(job):
                est_start = max(T_cur, job.last_scheduled_op_finish_time)
                rem_ops_list = job.operations[job.scheduled_op_idx:]
                total_avg_rem_time = sum(_get_avg_proc_time(op) for op in rem_ops_list)
                return (job.due_date - est_start) / (total_avg_rem_time + 1e-6) * (1 / job.priority)

            return min(jobs, key=score)
        else:
            def score(job):
                est_start = max(T_cur, job.last_scheduled_op_finish_time)
                rem_ops_list = job.operations[job.scheduled_op_idx:]
                total_avg_rem_time = sum(_get_avg_proc_time(op) for op in rem_ops_list)
                return (est_start + total_avg_rem_time - job.due_date) * job.priority

            return max(tardy_jobs, key=score)

    @staticmethod
    def rule_3(sim, jobs):
        """规则3: 论文中的 Job Selection Rule 3"""
        T_cur = np.mean([m.get_earliest_available_time() for m in sim.machines]) if sim.machines else 0.0

        def score(job):
            est_start = max(T_cur, job.last_scheduled_op_finish_time)
            remaining_ops_list = job.operations[job.scheduled_op_idx:]
            total_avg_rem_time = sum(_get_avg_proc_time(op) for op in remaining_ops_list)
            est_finish = est_start + total_avg_rem_time
            tardiness = est_finish - job.due_date
            return tardiness if tardiness < 0 else tardiness * job.priority

        return max(jobs, key=score)

    @staticmethod
    def rule_4(sim, jobs):
        """规则4: 论文中的 Job Selection Rule 4"""
        tardy_jobs = list(JobRules._get_tardy_jobs_set(sim, jobs))
        T_cur = np.mean([m.get_earliest_available_time() for m in sim.machines]) if sim.machines else 0.0

        if not tardy_jobs:
            def score(job):
                if len(job.operations) == 0: return float('inf')
                completion_rate = job.scheduled_op_idx / len(job.operations)
                est_start = max(T_cur, job.last_scheduled_op_finish_time)
                slack_time = job.due_date - est_start
                return completion_rate * slack_time * (1 / job.priority)

            return min(jobs, key=score)
        else:
            def score(job):
                if job.scheduled_op_idx == 0: return float('inf')
                remaining_work_ratio_inv = len(job.operations) / job.scheduled_op_idx
                est_start = max(T_cur, job.last_scheduled_op_finish_time)
                rem_ops_list = job.operations[job.scheduled_op_idx:]
                total_avg_rem_time = sum(_get_avg_proc_time(op) for op in rem_ops_list)
                est_finish = est_start + total_avg_rem_time
                weighted_tardiness = (est_finish - job.due_date) * job.priority
                return remaining_work_ratio_inv * weighted_tardiness

            return max(tardy_jobs, key=score)

    @staticmethod
    def rule_5(sim, jobs):
        """规则5: 随机选择"""
        return random.choice(jobs)

    # 将所有规则方法放入一个列表中，方便按索引调用
    RULES_LIST = [rule_1, rule_2, rule_3, rule_4, rule_5]


# ==========================================================
# Section 2: 机器分配规则类 (MachineRules)
# ==========================================================

# ... (文件的第一部分，JobRules 类和相关函数保持不变) ...

# ==========================================================
# Section 2: 机器分配规则类 (MachineRules)
# ==========================================================

class MachineRules:
    """封装所有与机器分配相关的规则。"""

    def _calculate_unit_proc_time(self, unit, machine):
        """计算一个调度单元在特定机器上的总加工时间。"""
        return sum(op.processing_times[machine.id] for op in unit.operations)

    def _get_best_choice_by_score(self, sim, unit, machines, score_func, find_min=True, last_scheduled_op_finish_time=None):
        """
        通用的评分和选择函数。现在是一个实例方法。
        """
        if last_scheduled_op_finish_time is None:
            job = sim.uncompleted_jobs.get(unit.job_id)
            if not job: return None  # 如果工件已完成，则不处理
            last_scheduled_op_finish_time = job.last_scheduled_op_finish_time

        best_choices = []
        best_score = float('inf') if find_min else float('-inf')

        for machine in machines:
            start_time = max(machine.get_earliest_available_time(), last_scheduled_op_finish_time, sim.current_time)
            proc_time = self._calculate_unit_proc_time(unit, machine)
            finish_time = start_time + proc_time
            current_score = score_func(machine, start_time, finish_time, proc_time)

            if (find_min and current_score < best_score) or (not find_min and current_score > best_score):
                best_score = current_score
                best_choices = [(machine, start_time, finish_time)]
            elif current_score == best_score:
                best_choices.append((machine, start_time, finish_time))

        return random.choice(best_choices) if best_choices else None

    def rule_1_EAT(self, sim, unit, machines, last_scheduled_op_finish_time=None):
        """规则1: 最早可用时间 (Earliest Available Time) -> 实为最早开始时间"""
        return self._get_best_choice_by_score(sim, unit, machines, score_func=lambda m, s, f, p: s, find_min=True,
                                              last_scheduled_op_finish_time=last_scheduled_op_finish_time)

    def rule_2_LUR(self, sim, unit, machines, last_scheduled_op_finish_time=None):
        """规则2: 最低利用率 (Lowest Utilization Rate)"""
        score_func = lambda m, s, f, p: m.total_workload / (m.get_earliest_available_time() + 1e-6)
        return self._get_best_choice_by_score(sim, unit, machines, score_func, find_min=True,
                                              last_scheduled_op_finish_time=last_scheduled_op_finish_time)

    def rule_3_LWL(self, sim, unit, machines, last_scheduled_op_finish_time=None):
        """规则3: 最低负载 (Lowest Workload)"""
        return self._get_best_choice_by_score(sim, unit, machines, score_func=lambda m, s, f, p: m.total_workload,
                                              find_min=True, last_scheduled_op_finish_time=last_scheduled_op_finish_time)

    def rule_4_SPT(self, sim, unit, machines, last_scheduled_op_finish_time=None):
        """规则4: 最短加工时间 (Shortest Processing Time)"""
        return self._get_best_choice_by_score(sim, unit, machines, score_func=lambda m, s, f, p: p, find_min=True,
                                              last_scheduled_op_finish_time=last_scheduled_op_finish_time)

    def rule_5_EFT(self, sim, unit, machines, last_scheduled_op_finish_time=None):
        """规则5: 最早完成时间 (Earliest Finish Time)"""
        return self._get_best_choice_by_score(sim, unit, machines, score_func=lambda m, s, f, p: f, find_min=True,
                                              last_scheduled_op_finish_time=last_scheduled_op_finish_time)

    def rule_6_Random(self, sim, unit, machines, last_scheduled_op_finish_time=None):
        """规则6: 随机选择"""
        if not machines: return None
        if last_scheduled_op_finish_time is None:
            job = sim.uncompleted_jobs.get(unit.job_id)
            if not job: return None
            last_scheduled_op_finish_time = job.last_scheduled_op_finish_time

        random_machine = random.choice(machines)
        proc_time = self._calculate_unit_proc_time(unit, random_machine)
        start_time = max(random_machine.get_earliest_available_time(), last_scheduled_op_finish_time, sim.current_time)
        finish_time = start_time + proc_time
        return random_machine, start_time, finish_time


# ==========================================================
# Section 3: 调度器 (Dispatcher)
# ==========================================================

# 创建所有规则的单一实例
JOB_RULE_DISPATCHER = [
    JobRules.rule_1, JobRules.rule_2, JobRules.rule_3, JobRules.rule_4, JobRules.rule_5
]

MACHINE_RULE_DISPATCHER = MachineRules()  # 创建一个 MachineRules 的实例


def select_job(sim, rule_index):
    """根据索引，调用对应的工件选择规则, 根据对应的规则, 会选取相应的工件"""
    jobs_to_schedule = [j for j in sim.uncompleted_jobs.values() if not j.is_fully_scheduled()]
    if not jobs_to_schedule:
        return None

    rule_method = JOB_RULE_DISPATCHER[rule_index]
    return rule_method(sim, jobs_to_schedule)


def assign_machine(sim, unit, rule_index):
    """
    为调度单元选择最优的机器，并立即注册这个调度决策。
    """
    if unit is None:
        return None

    # 获取要调用的具体规则方法
    # getattr(object, name) 是一个很优雅的方式
    rule_method = getattr(MACHINE_RULE_DISPATCHER,
                          f"rule_{rule_index + 1}_{['EAT', 'LUR', 'LWL', 'SPT', 'EFT', 'Random'][rule_index]}")

    if unit.constraint_type == 'heterogeneous':
        best_choice = _call_heterogeneous_machine_rule(sim, unit, rule_method)
    else:
        first_op = unit.operations[0]
        candidate_machines = [sim.machines[m_id] for m_id in first_op.available_machines]
        best_choice = rule_method(sim, unit, candidate_machines)

    # 执行调度 (这部分逻辑保持不变)
    if best_choice:
        if unit.constraint_type == 'heterogeneous':
            m1, s1, f1, m2, s2, f2 = best_choice
            sim.apply_action_heterogeneous(unit, m1.id, s1, f1, m2.id, s2, f2)
        else:
            machine, start_time, finish_time = best_choice
            sim.apply_action(unit, machine.id, start_time, finish_time)

    return best_choice


def _call_heterogeneous_machine_rule(sim, unit, rule_method):
    """
    为异构对选择机器 (现在接收一个规则方法作为参数)。
    """
    op1, op2 = unit.operations[0], unit.operations[1]

    # --- 第一步: 为 Op1 选择 ---
    candidate_machines_m1 = [sim.machines[m_id] for m_id in op1.available_machines]
    temp_unit_op1 = SchedulingUnit(unit.job_id, [op1], 'normal')
    choice1 = rule_method(sim, temp_unit_op1, candidate_machines_m1)
    if not choice1: return None
    m1, s1, f1 = choice1

    # --- 第二步: 为 Op2 选择 ---
    T_earliest = f1
    candidate_machines_m2 = [sim.machines[m_id] for m_id in op2.available_machines if m_id != m1.id]
    if not candidate_machines_m2:
        print(f"ERROR: No valid machine for heterogeneous part 2. Job: {unit.job_id}, Op: {op2.op_id}")
        return None

    temp_unit_op2 = SchedulingUnit(unit.job_id, [op2], 'normal')

    # 关键：调用规则方法，并显式地传入 last_scheduled_op_finish_time 参数
    choice2 = rule_method(sim, temp_unit_op2, candidate_machines_m2, last_scheduled_op_finish_time=T_earliest)

    if not choice2: raise ValueError("异构工序机器选择错误")
    m2, s2, f2 = choice2

    return m1, s1, f1, m2, s2, f2