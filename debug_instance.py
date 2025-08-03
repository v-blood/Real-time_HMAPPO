# debug_instance.py

import os
import torch
import numpy as np
from src.configs.logging_config import setup_debugger_logger

# 导入所有需要的模块
from src.configs.params_config import Config
from src.envs.scheduling_env import SchedulingEnv
from src.agents.hmappo_agents import ObjectiveAgent, JobAgent, MachineAgent
from src.agents.base_agent import Memory
from src.envs.instance_generator import load_instance_from_csv


def debug_specific_instance(instance_path, device):
    """
    在一个指定的实例上运行一轮epoch，并打印详细的调试信息，
    同时精确模拟HMAPPO的分层决策和更新流程。
    """
    # --- 1. 初始化 ---
    config = Config()
    training_params = config.training_params

    # 注册一个 debug_logger
    log_filename = f"debug_log_{os.path.basename(instance_path)}.txt"
    log_filepath = os.path.join("logs", log_filename)
    logger = setup_debugger_logger(log_filepath)

    print("=" * 80)
    logger.info("=" * 80)
    print(f"--- [DEBUG MODE] 正在加载并调试实例: {instance_path} ---")
    logger.info(f"--- [DEBUG MODE] 正在加载并调试实例: {instance_path} ---")
    print(f"详细日志将被写入: {log_filepath}")

    objective_agent = ObjectiveAgent(config, device)
    job_agent = JobAgent(config, device)
    machine_agent = MachineAgent(config, device)
    obj_memory, job_memory, machine_memory = Memory(), Memory(), Memory()

    num_machines, jobs_list = load_instance_from_csv(instance_path)
    env = SchedulingEnv(num_machines, jobs_list, config)

    state = env.reset()
    done = False
    temp_objective = 1

    # 控制参数
    update_timestep = training_params['agent_update_freq']
    obj_update_freq = training_params['objective_update_freq']
    high_level_update_period = obj_update_freq * update_timestep

    timestep_counter = 0
    max_steps = 10000  # 调试时的步数上限

    sim = env.simulation
    logger.info(f"\n" + "-" * 20 + f" Timestep: {timestep_counter}, Sim Time: {sim.current_time:.2f} " + "-" * 20)
    logger.info(f"Uncompleted Jobs: {len(sim.uncompleted_jobs)} | Event Queue Size: {len(sim.event_queue)}")
    idle_machines = [m.id for m in sim.machines if m.status == 'idle']
    logger.info(f"Idle Machines: {idle_machines}")

    # 修正后的主循环部分
    while not done and timestep_counter < max_steps:

        # 如果不需要重调度，就推进时间直到下一个事件
        if not done and env.simulation.event_queue:
            # 推进仿真时间
            env.simulation.step()

            # 推进时间后，状态需要更新
            state = env.feature_extractor.get_state(env.simulation)
            done = env.is_done()

            # 打印事件处理后的状态
            sim = env.simulation
            # todo: 什么类型的 event 要不要加上，这样子 log 日志会更加清晰一些
            logger.info(f"\n" + "=" * 20 + f" Event Processed at Sim Time: {sim.current_time:.2f} " + "=" * 20)
            logger.info(f"Uncompleted Jobs: {len(sim.uncompleted_jobs)} | Event Queue Size: {len(sim.event_queue)}")

            # 检查是否产生了新的重调度请求
            if sim.reschedule_request:
                signal, info_id = sim.signal
                if signal == 0:
                    logger.info(f"New rescheduling request detected: new job arrival(job_id={info_id})")
                elif signal == -1:
                    logger.info(f"New rescheduling request detected: machine is free(machine_id={info_id})")
                elif signal == -1:
                    # todo machine_breakdown
                    ...

        # 检查是否需要重调度
        if env.simulation.reschedule_request:
            # a. 将重调度请求消耗掉
            env.simulation.reschedule_request = False

            timestep_counter += 1

            # a. 高层决策
            if timestep_counter % obj_update_freq == 0:
                obj_action, obj_logprob = objective_agent.select_action(state)
                temp_objective = obj_action + 1
                logger.info(f"High-Level Decision: New Temp Objective = {temp_objective}")
                obj_memory.states.append(state)
                obj_memory.actions.append(obj_action)
                obj_memory.logprobs.append(obj_logprob)

            # b. 低层决策
            low_level_state = np.concatenate([state, [temp_objective]])
            job_action, job_logprob = job_agent.select_action(low_level_state)
            machine_action, machine_logprob = machine_agent.select_action(low_level_state)
            action = (job_action, machine_action)

            # c. 存储经验
            job_memory.states.append(low_level_state)
            job_memory.actions.append(job_action)
            job_memory.logprobs.append(job_logprob)
            machine_memory.states.append(low_level_state)
            machine_memory.actions.append(machine_action)
            machine_memory.logprobs.append(machine_logprob)

            # d. 与环境交互
            state, reward, done, _ = env.step(action, temp_objective)

            job_memory.rewards.append(reward)
            job_memory.is_terminals.append(done)
            machine_memory.rewards.append(reward)
            machine_memory.is_terminals.append(done)

            if timestep_counter % obj_update_freq == 0:
                accumulated_reward = sum(job_memory.rewards[-obj_update_freq:]) if job_memory.rewards else 0
                obj_memory.rewards.append(accumulated_reward)
                obj_memory.is_terminals.append(done)

            # e. 更新网络
            if timestep_counter % update_timestep == 0:
                if len(job_memory.rewards) > 0:
                    logger.info(f"--- Updating Low-Level Agents at T={timestep_counter} ---")
                    job_agent.update(job_memory)
                    machine_agent.update(machine_memory)
                    job_memory.clear()
                    machine_memory.clear()

            if timestep_counter % high_level_update_period == 0:
                if len(obj_memory.rewards) > 0:
                    logger.info(f"--- Updating High-Level Agent at T={timestep_counter} ---")
                    objective_agent.update(obj_memory)
                    obj_memory.clear()

            # 打印每一步决策后的详细状态
            sim = env.simulation
            logger.info(
                f"\n" + "-" * 20 + f" Timestep: {timestep_counter}, Sim Time: {sim.current_time:.2f} " + "-" * 20)
            logger.info(f"Uncompleted Jobs: {len(sim.uncompleted_jobs)} | Event Queue Size: {len(sim.event_queue)}")
            idle_machines = [m.id for m in sim.machines if m.status == 'idle']
            logger.info(f"Idle Machines: {idle_machines}")
            logger.info(f"Low-Level Decision: Job Rule {job_action}, Machine Rule {machine_action}")
            logger.info(f"Action Executed. Reward: {reward:.2f}, Done: {done}")
            logger.info(f"processing unit {repr(env.unit)}")
            logger.info(f"selected machine_ids {env.machine_ids}")

        elif not env.simulation.event_queue:
            # 如果事件队列空了，但还没结束，说明所有任务都已调度，等待完成
            if env.simulation.uncompleted_jobs:
                logger.info(f"!!! WARNING: Event queue is empty but still have uncompleted jobs !!!")
            done = True

    summary = ""
    if done:
        summary = f"--- [DEBUG] Episode finished successfully in {timestep_counter} steps! ---"
    elif timestep_counter >= max_steps:
        summary = f"--- [DEBUG] Reached step limit of {max_steps}. Halting. ---"
    else:
        summary = "--- [DEBUG] Loop exited for unknown reasons. ---"

    print("=" * 80);
    logger.info("=" * 80)
    print(summary);
    logger.info(summary)
    print(f"调试结束，请查看日志文件: {log_filepath}")


if __name__ == '__main__':
    device = torch.device('cpu')

    # 在这里指定你要调试的那个实例的路径
    problem_instance_to_debug = "data2/问题环境/epoch_12_instance"
    # problem_instance_to_debug = "data/2025-07-27_12-01-40/epoch_1_instance"

    if not os.path.exists(problem_instance_to_debug):
        print(f"错误: 调试实例路径不存在: '{problem_instance_to_debug}'")
    else:
        debug_specific_instance(problem_instance_to_debug, device)