"""
环境特征提取, 20个
"""

import numpy as np
import sys
import os


class FeatureExtractor:
    """
    一个状态特征提取器。

    它负责从底层的物理模拟器(fjsp.py)中提取和计算
    论文V-A节中定义的20维状态向量。
    该类通过调用专门的辅助函数来计算不同类别的特征，以保持代码的清晰和可维护性。
    """

    def __init__(self, num_features=10):
        """
        初始化特征提取器。

        参数:
        num_features (int): 核心特征的数量，论文中为10。
        """
        self.num_core_features = num_features
        # 用于存储上一个时间步的核心特征向量 V_{t-1}
        self.previous_V_t = np.zeros(self.num_core_features, dtype=np.float32)

    def reset(self):
        """重置内部状态，在每个新的episode开始时调用。"""
        self.previous_V_t = np.zeros(self.num_core_features, dtype=np.float32)

    def get_state(self, sim):
        """
        获取当前时刻的完整状态向量。这是该类的主要接口。

        参数:
        sim (Fjsp): fjsp.py 中的物理模拟器对象。

        返回:
        np.ndarray: 一个20维的NumPy数组，代表当前状态 phi(s_t)。
        """
        # 1. 计算当前时刻的核心特征向量 V_t
        V_t = self._calculate_core_features(sim)

        # 2. 计算差分向量 D_t = V_t - V_{t-1}
        D_t = V_t - self.previous_V_t

        # 3. 更新 V_{t-1} 为当前的 V_t，为下一次计算做准备
        self.previous_V_t = V_t

        # 4. 拼接成最终的20维状态向量
        final_state = np.concatenate([V_t, D_t])

        return final_state

    def _calculate_core_features(self, sim):
        """
        协调员函数：调用其他辅助函数来计算所有核心特征。
        """
        # 如果环境未初始化或没有机器，返回零向量
        if not hasattr(sim, 'machines') or not sim.machines:
            return np.zeros(self.num_core_features, dtype=np.float32)

        # 1. 计算机器级特征
        f1, f2, f3, f7, f8 = self._calculate_machine_features(sim.machines)

        # 2. 计算工件级特征
        f4, f5, f6, f9, f10 = self._calculate_job_features(sim)

        # 3. 组合成最终向量
        V_t = np.array([
            f1, f2, f3, f4, f5, f6, f7, f8, f9, f10
        ], dtype=np.float32)

        return V_t

    def _calculate_machine_features(self, machines):
        """
        工作人员1：计算所有与机器相关的特征 (1, 2, 3, 7, 8)。
        """
        num_machines = len(machines)

        # 特征 1: 机器总数 (m)
        f1_m = float(num_machines)

        workloads = [m.total_workload for m in machines]
        available_times = [m.get_earliest_available_time() for m in machines]

        # 特征 2 & 3: 平均/标准差机器利用率 (U_ave, U_std)
        utilization_rates = [(w / t) if t > 0 else 0.0 for w, t in zip(workloads, available_times)]
        f2_U_ave = np.mean(utilization_rates)
        f3_U_std = np.std(utilization_rates)

        # 特征 7 & 8: 平均/标准差标准化机器负载 (W_ave, W_std)
        max_workload = max(workloads) if workloads else 0.0
        normalized_workloads = [(w / max_workload) if max_workload > 0 else 0.0 for w in workloads]
        f7_W_ave = np.mean(normalized_workloads)
        f8_W_std = np.std(normalized_workloads)

        return f1_m, f2_U_ave, f3_U_std, f7_W_ave, f8_W_std

    def _calculate_job_features(self, sim):
        """
        工作人员2：计算所有与工件相关的特征 (4, 5, 6, 9, 10)。
        """
        arrived_jobs = list(sim.uncompleted_jobs.values()) + sim.completed_jobs
        uncompleted_jobs = list(sim.uncompleted_jobs.values())

        if not arrived_jobs:
            return 0.0, 0.0, 0.0, 0.0, 0.0

        # 特征 4: 总工序完成率 (CRO)
        total_ops = sum(len(j.operations) for j in arrived_jobs)
        total_completed_ops = sum(j.scheduled_op_idx for j in arrived_jobs)
        f4_CRO = total_completed_ops / total_ops if total_ops > 0 else 0.0

        # 特征 5 & 6: 平均/标准差工件完成率 (CRJ_ave, CRJ_std)
        completion_rates = [j.scheduled_op_idx / len(j.operations) for j in arrived_jobs if len(j.operations) > 0]
        f5_CRJ_ave = np.mean(completion_rates) if completion_rates else 0.0
        f6_CRJ_std = np.std(completion_rates) if completion_rates else 0.0

        # 特征 9 & 10: 延迟率 (Tard_e, Tard_a)
        total_uncompleted_ops = sum(len(j.operations) - j.scheduled_op_idx for j in uncompleted_jobs)
        if not uncompleted_jobs or total_uncompleted_ops == 0:
            f9_Tard_e, f10_Tard_a = 0.0, 0.0
        else:
            T_cur = np.mean([m.get_earliest_available_time() for m in sim.machines])
            min_machine_available_time = min(m.get_earliest_available_time() for m in sim.machines)

            # 计算特征 9: 预估延迟率
            estimated_tardy_ops = 0
            for job in uncompleted_jobs:
                remaining_ops = job.operations[job.scheduled_op_idx:]
                if remaining_ops:
                    avg_remaining_time = sum(
                        np.mean(list(op.processing_times.values())) if op.processing_times else 0
                        for op in remaining_ops
                    )
                    estimated_finish_time = max(T_cur, job.last_scheduled_op_finish_time) + avg_remaining_time
                    if estimated_finish_time > job.due_date:
                        estimated_tardy_ops += len(remaining_ops)
            f9_Tard_e = estimated_tardy_ops / total_uncompleted_ops  # ETO 中工序的个数 / 总的未完工工序数

            # 计算特征 10: 实际延迟率
            actual_tardy_ops = 0
            for job in uncompleted_jobs:
                if job.due_date < max(job.last_scheduled_op_finish_time, min_machine_available_time):
                    actual_tardy_ops += len(job.operations) - job.scheduled_op_idx
            f10_Tard_a = actual_tardy_ops / total_uncompleted_ops

        return f4_CRO, f5_CRJ_ave, f6_CRJ_std, f9_Tard_e, f10_Tard_a


