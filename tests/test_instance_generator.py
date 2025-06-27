# tests/test_instance_generator.py

import pytest
import os
from src.configs.params_config import Config
from src.envs.instance_generator import InstanceGenerator, load_instance_from_csv # , load_instance_from_csv
# from src.simulation_environment_v2 import Job  # 导入Job以进行类型检查


@pytest.fixture
def generator():
    """
    这是一个pytest的'fixture'，它为每个测试函数提供一个预先配置好的
    InstanceGenerator对象，避免重复代码。
    """
    config = Config()
    # 为了测试快速，我们可以覆盖一些参数
    config.generation_params['initial_jobs'] = (1, 2)
    config.generation_params['new_jobs'] = (3, 5)
    config.generation_params['ops_per_job'] = (2, 5)
    config.generation_params['m'] = (3, 5)

    return InstanceGenerator(config.generation_params)


def test_save_and_load_instance(generator, tmp_path):
    """
    测试保存和加载功能
    'tmp_path'是pytest提供的fixture，它会创建一个临时的目录，测试结束后自动删除。
    """
    # 1. 生成实例
    original_num_m, original_jobs = generator.generate()

    # # 2. 保存到临时目录
    # save_dir = tmp_path / "test_instance"
    # generator.save_to_csv(str(save_dir))
    #
    # # 3. 检查文件是否已创建
    # assert os.path.exists(save_dir / "instance_meta.txt")
    # assert os.path.exists(save_dir / "jobs.csv")
    # assert os.path.exists(save_dir / "operations.csv")

    # 保存在 data 文件夹下
    save_dir = "../data/"
    generator.save_to_csv(str(save_dir))

    # 4. 从文件加载
    loaded_num_m, loaded_jobs = load_instance_from_csv(str(save_dir))

    # 5. 验证加载的数据与原始数据是否一致
    assert loaded_num_m == original_num_m
    assert len(loaded_jobs) == len(original_jobs)

    # 抽样对比第一个工件的ID和优先级
    assert loaded_jobs[0].id == original_jobs[0].id
    assert loaded_jobs[0].priority == original_jobs[0].priority
    assert len(loaded_jobs[0].operations) == len(original_jobs[0].operations)


def test_print_info(generator):
    # 1. 创建生成器实例
    print("--- 正在使用生成器类生成一个随机实例... ---")
    # 2. 调用 generate 方法
    num_m, job_list = generator.generate()

    print(f"\n生成完毕！")
    print(f"机器总数: {num_m}")
    print(f"工件总数: {len(job_list)}")

    # 3. 抽样检查
    if job_list:
        print("\n--- 抽样检查第一个工件的细节 ---")
        first_job = job_list[0]
        print(first_job)
        for op in first_job.operations:
            print(f"  - {op}, 可选机器: {op.available_machines}")

    print("\n--- 检查一个有同构无等待约束的工件 ---")
    homo_job = next((j for j in job_list if any(op.no_wait_type == 'homogeneous' for op in j.operations)), None)
    if homo_job:
        print(f"找到工件 {homo_job.id} 含有同构无等待约束。")
        for op in homo_job.operations:
            if op.no_wait_type == 'homogeneous':
                print(f"  - {op} (起点，链长为 {op.no_wait_successors + 1})")
    else:
        print("本次生成未找到同构无等待约束的工件。")

    print("\n--- 检查一个有异构无等待约束的工件 ---")
    hetero_job = next((j for j in job_list if any(op.no_wait_type == 'heterogeneous' for op in j.operations)), None)
    if hetero_job:
        print(f"找到工件 {hetero_job.id} 含有异构无等待约束。")
        for op in hetero_job.operations:
            if op.no_wait_type == 'heterogeneous':
                print(f"  - {op} (起点)")
    else:
        print("本次生成未找到异构无等待约束的工件。")