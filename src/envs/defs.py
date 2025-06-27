# src/envs/defs.py Definition
"""
一个工具类
将一个 operation 包装成一个调度单元 scheduling_unit
"""

from dataclasses import dataclass
from typing import List

# 从 fjsp 导入 Operation 类，因为我们需要它的类型提示
from .fjsp import Operation


@dataclass
class SchedulingUnit:
    """
    一个数据类，代表一个不可分割的调度单元。

    它被用作 scheduling_env, rules, 和 fjsp 模块之间信息传递的容器。
    """
    job_id: int
    operations: List[Operation]  # 要被一起调度的工序列表
    constraint_type: str  # 'normal', 'homogeneous', 或 'heterogeneous'

    def __repr__(self):
        op_ids = [op.op_id for op in self.operations]
        return (f"Unit(J{self.job_id}, Ops{op_ids}, "
                f"type='{self.constraint_type}')")