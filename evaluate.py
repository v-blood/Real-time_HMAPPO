# evaluate.py

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import random

# 导入我们项目中的所有模块
from src.configs.params_config import Config
from src.envs.scheduling_env import SchedulingEnv
from src.agents.hmappo_agents import ObjectiveAgent, JobAgent, MachineAgent
from src.envs.instance_generator import load_instance_from_csv, InstanceGenerator
from src.envs.structures import Job, Operation, Machine, SchedulingUnit
from src.envs.rules import select_job, assign_machine

# ======================================================
# 1. 参数配置
# ======================================================
# --- 请在这里修改为您要评估的参数 ---

# 指定包含您训练好的模型的运行ID
RUN_ID = "2025-07-27_12-01-40"  # 这是一个示例，请替换为您自己的 run_id

# 指定要加载哪个epoch的模型权重
EPOCH_TO_LOAD = 100  # 例如，加载训练后期的模型

# 指定要测试的实例路径
# 如果设为 None，脚本会自动生成一个新的随机实例进行测试
# 否则，请指定一个存在的实例路径，例如 "data/YOUR_RUN_ID/epoch_600_instance"
INSTANCE_PATH = "data/2025-07-27_12-01-40/epoch_1_instance"

# 决策时是否使用确定性策略 (选择概率最高的动作) 贪婪策略
DETERMINISTIC = True


# ======================================================

def select_action_deterministic(agent, state):
    """一个辅助函数，用于进行确定性决策。"""
    with torch.no_grad():
        state_tensor = torch.from_numpy(state).float().to(agent.device)
        action_probs = agent.actor(state_tensor)
        # 选择概率最高的动作
        action = torch.argmax(action_probs).item()
    return action


def evaluate_and_plot():
    """
    加载训练好的模型，对一个实例进行调度，计算性能指标，并绘制甘特图。
    """
    print("=" * 80)
    print("开始评估和可视化...")

    # --- 1. 初始化和加载 ---
    config = Config()
    device = torch.device('cpu')  # 评估通常在CPU上进行

    model_dir = os.path.join("models", RUN_ID)
    print(f"正在从 '{model_dir}' 加载 Epoch {EPOCH_TO_LOAD} 的模型...")

    objective_agent = ObjectiveAgent(config, device)
    job_agent = JobAgent(config, device)
    machine_agent = MachineAgent(config, device)

    try:
        objective_agent.actor.load_state_dict(
            torch.load(os.path.join(model_dir, f'objective_agent_actor_{EPOCH_TO_LOAD}.pth'),
                       map_location=device, weights_only=True))
        job_agent.actor.load_state_dict(
            torch.load(os.path.join(model_dir, f'job_agent_actor_{EPOCH_TO_LOAD}.pth'),
                       map_location=device, weights_only=True))
        machine_agent.actor.load_state_dict(
            torch.load(os.path.join(model_dir, f'machine_agent_actor_{EPOCH_TO_LOAD}.pth'),
                       map_location=device, weights_only=True))
    except FileNotFoundError:
        print(f"错误: 找不到模型文件。请确保路径 '{model_dir}' 和 epoch '{EPOCH_TO_LOAD}' 正确。")
        return

    # objective_agent.actor.eval()
    # job_agent.actor.eval()
    # machine_agent.actor.eval()
    print("模型加载成功！")

    # --- 2. 准备环境 ---
    if INSTANCE_PATH is None:
        print("\n未指定实例路径，正在生成一个新的随机实例...")
        instance_generator = InstanceGenerator(config.generation_params)
        num_machines, jobs_list = instance_generator.generate()
        instance_path_name = "random_test_instance"
    else:
        print(f"\n正在从 '{INSTANCE_PATH}' 加载实例...")
        if not os.path.exists(INSTANCE_PATH):
            print(f"错误: 找不到实例文件 '{INSTANCE_PATH}'。")
            return
        num_machines, jobs_list = load_instance_from_csv(INSTANCE_PATH)
        instance_path_name = os.path.basename(INSTANCE_PATH)

    env = SchedulingEnv(num_machines, jobs_list, config)
    env.reset()

    # 为 fjsp 模拟器添加记录功能
    env.simulation.schedule_recorder = []
    original_apply_action = env.simulation.apply_action
    original_apply_action_hetero = env.simulation.apply_action_heterogeneous

    def record_and_apply(unit, machine_id, start_time, finish_time):
        env.simulation.schedule_recorder.append(
            {'job_id': unit.job_id, 'op_id': unit.operations[0].op_id, 'machine_id': machine_id,
             'start_time': start_time, 'finish_time': finish_time})
        original_apply_action(unit, machine_id, start_time, finish_time)

    def record_and_apply_hetero(unit, m1_id, s1, f1, m2_id, s2, f2):
        env.simulation.schedule_recorder.append(
            {'job_id': unit.job_id, 'op_id': unit.operations[0].op_id, 'machine_id': m1_id, 'start_time': s1,
             'finish_time': f1})
        env.simulation.schedule_recorder.append(
            {'job_id': unit.job_id, 'op_id': unit.operations[1].op_id, 'machine_id': m2_id, 'start_time': s2,
             'finish_time': f2})
        original_apply_action_hetero(unit, m1_id, s1, f1, m2_id, s2, f2)

    env.simulation.apply_action = record_and_apply
    env.simulation.apply_action_heterogeneous = record_and_apply_hetero

    # --- 3. 执行调度 ---
    print("正在进行调度...")
    state = env.reset()
    done = False
    temp_objective = 1  # 评估时可以固定一个目标，例如最小化TWT

    config = Config()
    obj_update_freq = config.training_params['objective_update_freq']  # C
    timestep_counter = 0  # 调度的次数(决策步)
    max_steps = 5000  # 调试时的步数上限

    while not done and timestep_counter < max_steps:

        if not done and env.simulation.event_queue:
            # 推进仿真时间
            env.simulation.step()
            state = env.feature_extractor.get_state(env.simulation)
            done = env.is_done()

        if env.simulation.reschedule_request:
            # a. 将重调度请求消耗掉
            env.simulation.reschedule_request = False
            timestep_counter += 1
            # 决策
            if timestep_counter % obj_update_freq == 0:
                if DETERMINISTIC:
                    obj_action = select_action_deterministic(objective_agent, state)
                else:
                    obj_action, _ = objective_agent.select_action(state)
                temp_objective = obj_action + 1

            low_level_state = np.concatenate([state, [temp_objective]])

            if DETERMINISTIC:
                job_action = select_action_deterministic(job_agent, low_level_state)
                machine_action = select_action_deterministic(machine_agent, low_level_state)
            else:
                job_action, _ = job_agent.select_action(low_level_state)
                machine_action, _ = machine_agent.select_action(low_level_state)

            action = (job_action, machine_action)

            state, _, done, _ = env.step(action, temp_objective)

        elif not env.simulation.event_queue:

            # 如果事件队列空了，但还没结束，说明所有任务都已调度，等待完成
            done = True

    if timestep_counter >= max_steps:
        print(f"--- Reached step limit of {max_steps} ---")
        return

    print("调度完成！")

    # --- 4. 计算性能指标 ---
    schedule_result = env.simulation.schedule_recorder
    makespan = env.simulation.current_time

    total_weighted_tardiness = 0
    for job in env.simulation.completed_jobs:
        tardiness = max(0, job.completion_time - job.due_date)
        total_weighted_tardiness += tardiness * job.priority

    print("\n--- 性能指标 ---")
    print(f"最终完工时间 (Makespan): {makespan:.2f}")
    print(f"总加权拖期 (TWT): {total_weighted_tardiness:.2f}")

    # --- 5. 绘制甘特图 ---
    print("\n正在绘制甘特图...")
    plot_gantt_chart(schedule_result, num_machines, instance_path_name)


def plot_gantt_chart(schedule, num_machines, instance_name):
    """根据调度结果绘制甘特图。"""
    if not schedule:
        print("没有调度结果可以绘制。")
        return

    fig, ax = plt.subplots(figsize=(20, 10))

    job_ids = sorted(list(set(item['job_id'] for item in schedule)))
    colors = plt.cm.get_cmap('tab20', len(job_ids))
    color_map = {job_id: colors(i) for i, job_id in enumerate(job_ids)}

    for item in schedule:
        duration = item['finish_time'] - item['start_time']
        ax.barh(y=item['machine_id'], width=duration, left=item['start_time'], height=0.8,
                color=color_map[item['job_id']], edgecolor='black', alpha=0.8)
        ax.text(x=item['start_time'] + duration / 2, y=item['machine_id'],
                s=f"J{item['job_id']}-O{item['op_id']}", ha='center', va='center',
                color='white', fontsize=8, fontweight='bold')

    ax.set_yticks(range(num_machines))
    ax.set_yticklabels([f'Machine {i}' for i in range(num_machines)])
    ax.set_xlabel('Time')
    ax.set_ylabel('Machine')
    ax.set_title(f'Schedule Gantt Chart for {instance_name}')
    ax.grid(True, axis='x', linestyle='--', alpha=0.6)

    # 创建图例
    patches = [plt.Rectangle((0, 0), 1, 1, color=color_map[jid]) for jid in job_ids]
    ax.legend(patches, [f'Job {jid}' for jid in job_ids], bbox_to_anchor=(1.02, 1), loc='upper left')

    plt.tight_layout(rect=[0, 0, 0.9, 1])

    # 保存图表
    save_dir = "results"
    os.makedirs(save_dir, exist_ok=True)
    gantt_path = os.path.join(save_dir, f"gantt_chart_{instance_name}.png")
    plt.savefig(gantt_path)
    print(f"甘特图已保存到: {gantt_path}")
    plt.show()


if __name__ == '__main__':
    evaluate_and_plot()