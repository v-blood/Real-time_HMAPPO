import csv
import os
import random
import math

from src.envs.structures import Job, Operation, MachineBreakdown


def load_instance_from_csv(dir_path):
    """
    从CSV文件中加载一个调度实例。

    参数 (Parameters):
    ----------
    dir_path : str
        包含实例文件的目录路径。

    返回 (Returns):
    -------
    tuple[int, list[Job]]
        一个元组，包含机器总数和加载的工件对象列表。
    """
    # 1. 加载元数据
    with open(os.path.join(dir_path, 'instance_meta.txt'), 'r') as f:
        meta_data = dict(line.strip().split(',') for line in f)
        num_machines = int(meta_data['num_machines'])

    # 2. 加载所有工序，并按 job_id 分组
    operations_by_job = {}
    with open(os.path.join(dir_path, 'operations.csv'), 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            job_id = int(row['job_id'])
            if job_id not in operations_by_job:
                operations_by_job[job_id] = []

            # 从字符串恢复列表和字典
            machines_str = row['available_machines']
            avail_machines = list(map(int, machines_str.split(';'))) if machines_str else []

            times_str = row['processing_times']
            p_times = {int(p.split(':')[0]): float(p.split(':')[1]) for p in
                       times_str.split(';')} if times_str else {}

            op = Operation(
                job_id=job_id,
                op_id=int(row['op_id']),
                available_machines=avail_machines,
                processing_times=p_times,
                no_wait_type=row['no_wait_type'] or None,  # 空字符串转为None
                no_wait_successors=int(row['no_wait_successors'])
            )
            operations_by_job[job_id].append(op)

    # 按op_id排序确保顺序正确
    for ops in operations_by_job.values():
        ops.sort(key=lambda o: o.op_id)

    # 3. 加载工件信息并组合
    jobs = []
    with open(os.path.join(dir_path, 'jobs.csv'), 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            job_id = int(row['job_id'])
            job = Job(
                id=job_id,
                operations=operations_by_job.get(job_id, []),
                arrival_time=float(row['arrival_time']),
                due_date=float(row['due_date']),
                priority=int(row['priority'])
            )
            jobs.append(job)

    # --- 核心修改点: 加载机器故障数据 ---
    breakdowns = []
    breakdown_filepath = os.path.join(dir_path, 'breakdowns.csv')
    if os.path.exists(breakdown_filepath):
        with open(breakdown_filepath, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                breakdown = MachineBreakdown(
                    machine_id=int(row['machine_id']),
                    start_time=float(row['start_time']),
                    repair_time=float(row['repair_time'])
                )
                breakdowns.append(breakdown)

    # 返回所有加载的数据
    return num_machines, jobs, breakdowns


class InstanceGenerator:
    """
    一个面向对象的调度问题实例生成器。

    这个类将根据预定义的参数范围，随机生成一个完整的、包含动态事件的
    柔性作业车间调度问题实例。
    """

    def __init__(self, generation_params):
        """
        初始化实例生成器。

        参数 (Parameters):
        ----------
        params : dict
            一个包含所有生成参数范围的字典，这些参数将作为生成器的配置。
        """
        self.params = generation_params
        self.num_machines = 0
        self.jobs = []
        # 新增: 用于存储生成的故障
        self.breakdowns = []
        self.current_arrival_time = 0.0

    def save_to_csv(self, dir_path):
        """
        将当前生成的实例保存到指定的目录下的两个CSV文件中。

        - `dir_path/instance_meta.txt`: 存储元数据，如机器数量。
        - `dir_path/jobs.csv`: 存储工件信息。
        - `dir_path/operations.csv`: 存储所有工序的详细信息。
        - `dir_path/breakdowns.csv`: 存储机器故障事件

        参数 (Parameters):
        ----------
        dir_path : str
            保存文件的目录路径。如果目录不存在，会自动创建。
        """
        # tqdm.write(f"--- 正在将实例保存到 '{dir_path}'... ---")
        os.makedirs(dir_path, exist_ok=True)

        # 1. 保存元数据 (机器数量)
        with open(os.path.join(dir_path, 'instance_meta.txt'), 'w') as f:
            f.write(f"num_machines,{self.num_machines}\n")

        # 2. 保存 jobs.csv
        job_filepath = os.path.join(dir_path, 'jobs.csv')
        with open(job_filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            # 写入表头
            writer.writerow(['job_id', 'arrival_time', 'due_date', 'priority', 'num_operations'])
            # 写入数据
            for job in self.jobs:
                writer.writerow([
                    job.id,
                    job.arrival_time,
                    job.due_date,
                    job.priority,
                    len(job.operations)
                ])

        # 3. 保存 operations.csv
        op_filepath = os.path.join(dir_path, 'operations.csv')
        with open(op_filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            # 写入表头
            writer.writerow([
                'job_id', 'op_id', 'available_machines', 'processing_times',
                'no_wait_type', 'no_wait_successors'
            ])
            # 写入数据
            for job in self.jobs:
                for op in job.operations:
                    # 将列表和字典转换为字符串以便存储
                    machines_str = ';'.join(map(str, op.available_machines))
                    times_str = ';'.join([f"{k}:{v}" for k, v in op.processing_times.items()])

                    writer.writerow([
                        op.job_id,
                        op.op_id,
                        machines_str,
                        times_str,
                        op.no_wait_type if op.no_wait_type else '',  # 用空字符串代替None
                        op.no_wait_successors
                    ])
        # tqdm.write("--- 保存成功! ---")

        # --- 核心修改点: 保存机器故障数据 ---
        breakdown_filepath = os.path.join(dir_path, 'breakdowns.csv')
        with open(breakdown_filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['machine_id', 'start_time', 'repair_time'])
            for breakdown in self.breakdowns:
                writer.writerow([
                    breakdown.machine_id,
                    breakdown.start_time,
                    breakdown.repair_time
                ])

    def generate(self, save_path=None):
        """
        生成一个全新的随机实例。这是该类的主要公共接口。

        返回 (Returns):
        -------
        tuple[int, list[Job]]
            一个元组，包含生成的机器总数和工件对象列表。
        """
        self._reset()
        self._generate_machines()
        self._generate_jobs()
        self._generate_machine_breakdowns()  # 生成故障并存到 self.breakdowns


        if save_path:
            self.save_to_csv(save_path)

        return self.num_machines, self.jobs, self.breakdowns

    def _reset(self):
        """重置生成器的内部状态，以便生成一个全新的实例。"""
        self.num_machines = 0
        self.jobs = []
        self.breakdowns = []  # 重置故障列表
        self.current_arrival_time = 0.0

    def _generate_machine_breakdowns(self):
        """为每台机器生成一系列遵循泊松分布的故障事件。"""
        breakdowns = []
        mtbf = self.params.get('mean_time_between_failure', 475)
        mttr = self.params.get('mean_time_to_repair', 25)

        if mtbf <= 0:  # 如果 MTBF 无效，则不产生故障
            return breakdowns

        for machine_id in range(self.num_machines):
            # 初始故障时间
            current_time = random.expovariate(1.0 / mtbf)
            # 在一个典型的时间范围内（例如，总预期工作量的数倍）生成故障
            # 这里的 20000 是一个启发式的值，确保有足够的故障事件
            while current_time < 20000:
                repair_time = random.expovariate(1.0 / mttr)
                breakdowns.append(MachineBreakdown(machine_id, current_time, repair_time))
                # 计算下一次故障的时间
                next_interval = random.expovariate(1.0 / mtbf)
                current_time += repair_time + next_interval
        return breakdowns

    def _generate_machines(self):
        """根据参数范围，生成机器数量。"""
        self.num_machines = random.randint(*self.params['m'])
        # 动态修正可选机器数的上限，防止其超过总机器数
        self.params['avail_machines_per_op'] = (
            self.params['avail_machines_per_op'][0],
            min(self.params['avail_machines_per_op'][1], self.num_machines)
        )

    def _generate_jobs(self):
        """生成所有工件及其详细信息。"""
        num_initial_jobs = random.randint(*self.params['initial_jobs'])
        num_new_jobs = random.randint(*self.params['new_jobs'])
        total_jobs = num_initial_jobs + num_new_jobs

        for i in range(total_jobs):
            job_id = i
            num_operations = random.randint(*self.params['ops_per_job'])

            # 1. 生成工序
            operations = self._generate_operations_for_job(job_id, num_operations)

            # 2. 添加无等待约束
            self._add_no_wait_constraints(operations)

            # 3. 计算到达时间和交付日期
            is_initial = (i < num_initial_jobs)
            arrival_time = self._calculate_arrival_time(is_initial)

            # 计算总平均加工时间用于定due_date
            total_avg_processing_time = sum(
                sum(op.processing_times.values()) / len(op.processing_times)
                for op in operations if op.processing_times
            )
            due_date = self._calculate_due_date(arrival_time, total_avg_processing_time)

            # 4. 创建Job对象
            job_priority = random.randint(*self.params['priority'])
            self.jobs.append(Job(job_id, operations, arrival_time, due_date, job_priority))

    def _generate_operations_for_job(self, job_id, num_operations):
        """为单个工件生成其所有工序。"""
        operations = []
        for j in range(num_operations):
            op_id = j
            num_avail_machines = random.randint(*self.params['avail_machines_per_op'])
            available_machines = sorted(random.sample(range(self.num_machines), k=num_avail_machines))
            processing_times = {m_id: random.randint(*self.params['processing_time']) for m_id in available_machines}
            operations.append(Operation(job_id, op_id, available_machines, processing_times))
        return operations

    def _add_no_wait_constraints(self, operations):
        """
        在工序列表中精确地添加同构和异构无等待约束。
        此实现严格遵循论文中关于 δ 和约束类型分配的描述。
        """
        num_operations = len(operations)
        if num_operations < 2:  # 无法形成任何链
            return

        # 1. 计算总预算和分配
        no_wait_percentage = random.uniform(*self.params['no_wait_percentage'])
        total_constrained_ops = math.floor(num_operations * no_wait_percentage)

        homo_budget = total_constrained_ops // 2
        hetero_budget = total_constrained_ops - homo_budget

        # 跟踪哪些工序索引是可用的
        eligible_indices = list(range(num_operations))
        random.shuffle(eligible_indices)  # 随机化，避免总是从头开始找位置

        # 2. 优先放置更难满足的同构无等待链
        # 我们需要持续放置同构链，直到用完 homo_budget 或者找不到位置
        remaining_homo_budget = homo_budget
        while remaining_homo_budget >= 2:  # 至少需要2个工序才能形成链

            # 决定本次尝试放置的链长 L
            # L 不能超过剩余预算，也不能超过参数定义的最大长度
            max_len = min(self.params['homo_no_wait_len'][1], remaining_homo_budget)
            if max_len < 2:
                break  # 剩余预算不足以形成任何有意义的链了

            chain_len = random.randint(2, max_len)

            # 寻找一个长度为 chain_len 的空闲物理空间
            found_spot = -1
            for start_idx in eligible_indices:
                # 检查从 start_idx 开始的 chain_len 个位置是否都可用
                if all((start_idx + i) in eligible_indices for i in range(chain_len)):

                    # 检查这些工序是否有公共机器
                    ops_in_chain = operations[start_idx: start_idx + chain_len]
                    common_machines = set(ops_in_chain[0].available_machines)
                    for op in ops_in_chain[1:]:
                        common_machines.intersection_update(op.available_machines)

                    if common_machines:
                        found_spot = start_idx
                        break  # 找到了一个完美的位置

            if found_spot != -1:
                # 应用约束并更新状态
                self._apply_homogeneous_constraint(operations, found_spot, chain_len)
                remaining_homo_budget -= chain_len
                for i in range(chain_len):
                    eligible_indices.remove(found_spot + i)
            else:
                # 如果找不到任何长度的链可以放置了，就提前结束
                break

        # 3. 放置异构无等待链（固定长度为2）
        # 异构约束需要成对出现，所以预算也必须是偶数
        remaining_hetero_budget = hetero_budget if hetero_budget % 2 == 0 else hetero_budget - 1

        # 复制并随机打乱索引列表，以消除位置偏见
        shuffled_eligible_indices = eligible_indices[:]
        random.shuffle(shuffled_eligible_indices)

        indices_to_remove = []
        for start_idx in shuffled_eligible_indices:
            if remaining_hetero_budget < 2: break
            if start_idx not in eligible_indices: continue

            # 检查这个位置是否可以作为异构对的起点
            if (start_idx + 1) in eligible_indices:
                op1 = operations[start_idx]
                op2 = operations[start_idx + 1]

                # ======================================================
                # <<<< 核心逻辑: 验证并修复异构对的可解性 >>>>
                # ======================================================
                m_set1 = set(op1.available_machines)
                m_set2 = set(op2.available_machines)

                # 检查是否是“死胡同”情况
                if len(m_set2) == 1 and m_set2.issubset(m_set1):
                    # 是死胡同，需要修复！
                    # 方案：为 Op2 增加一个不在 m_set1 中的新可选机器
                    all_machines = set(range(self.num_machines))
                    possible_new_machines = list(all_machines - m_set1)

                    if possible_new_machines:
                        new_machine_id = random.choice(possible_new_machines)
                        op2.available_machines.append(new_machine_id)
                        op2.processing_times[new_machine_id] = random.randint(*self.params['processing_time'])
                    else:
                        # 这种情况极少发生（m_set1包含了所有机器），我们跳过这个位置
                        continue

                # 现在我们保证了这个异构对是可解的
                operations[start_idx].no_wait_type = 'heterogeneous'
                remaining_hetero_budget -= 2
                indices_to_remove.extend([start_idx, start_idx + 1])

        for idx in sorted(list(set(indices_to_remove)), reverse=True):
            if idx in eligible_indices:
                eligible_indices.remove(idx)

    def _apply_homogeneous_constraint(self, operations, start_idx, chain_len):
        """将同构约束应用于一系列工序。"""
        ops_in_chain = operations[start_idx: start_idx + chain_len]

        # 1. 为整个链条，只生成一次可选机器集和加工时间
        num_avail_machines = random.randint(*self.params['avail_machines_per_op'])
        common_available_machines = sorted(random.sample(range(self.num_machines), k=num_avail_machines))

        # 2. 将这个共享的机器集和对应的加工时间，强制赋给链上的每一个工序
        for op in ops_in_chain:
            op.available_machines = common_available_machines
            # 为每个工序在这些公共机器上生成独立的加工时间
            op.processing_times = {m_id: random.randint(*self.params['processing_time']) for m_id in
                                   common_available_machines}

        # 3. 标记起点
        operations[start_idx].no_wait_type = 'homogeneous'
        operations[start_idx].no_wait_successors = chain_len - 1

    def _calculate_arrival_time(self, is_initial):
        """计算工件的到达时间。"""
        if is_initial:
            return 0.0
        else:
            mean_arrival = random.uniform(*self.params['mean_interarrival_time'])
            interarrival_time = random.expovariate(1.0 / mean_arrival) if mean_arrival > 0 else 0
            self.current_arrival_time += interarrival_time
            return self.current_arrival_time

    def _calculate_due_date(self, arrival_time, total_avg_processing_time):
        """计算工件的交付日期。"""
        tightness = random.uniform(*self.params['due_date_tightness'])
        return arrival_time + total_avg_processing_time * tightness



