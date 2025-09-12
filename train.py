import os
import torch
import numpy as np
import csv
from datetime import datetime
from tqdm import tqdm

from evaluate import evaluate_and_plot
# 导入我们项目中的所有模块
# 假设 train.py 位于项目根目录，与 src 平级
from src.configs.params_config import Config
from src.envs.scheduling_env import SchedulingEnv
from src.agents.hmappo_agents import ObjectiveAgent, JobAgent, MachineAgent
from src.agents.base_agent import Memory
from src.envs.instance_generator import InstanceGenerator, load_instance_from_csv


def train(save_to_csv=True):
    """
    主训练函数，实现论文中的 HMAPPO 分层训练算法 (Algorithm 2)，
    并包含模型保存和日志记录功能。
    """
    # ======================================================
    # 1. 初始化
    # ======================================================
    print("=" * 50)
    print("正在初始化 HMAPPO 训练环境...")

    # 加载配置
    config = Config()
    training_params = config.training_params

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"正在使用设备: {device}")

    # --- 设置保存路径 ---
    # 创建一个基于当前时间的唯一运行ID
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = os.path.join("logs", run_id)
    model_dir = os.path.join("models", run_id)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    log_filepath = os.path.join(log_dir, "training_log.csv")
    print(f"日志将保存在: {log_filepath}")
    print(f"模型将保存在: {model_dir}")

    # --- 创建智能体和经验缓冲区 ---
    objective_agent = ObjectiveAgent(config, device)
    job_agent = JobAgent(config, device)
    machine_agent = MachineAgent(config, device)

    obj_memory = Memory()
    job_memory = Memory()
    machine_memory = Memory()

    # --- 训练循环控制参数 ---
    max_epochs = training_params['epochs']
    update_timestep = training_params['agent_update_freq']  # M in paper
    obj_update_freq = training_params['objective_update_freq']  # C in paper
    high_level_update_period = obj_update_freq * update_timestep  # M * C in paper
    save_model_freq = 1  # 每100个epoch保存一次模型 如果 save_model = 1,表示验证训练性能

    # --- 新增: 定义验证参数 ---
    validation_instance_path = "data/validation_instance"
    validation_log_filepath = os.path.join(log_dir, "validation_log.csv")
    validation_freq = 10  # 每 10 个 epoch 验证一次

    # 用于记录每个epoch的统计数据
    epoch_rewards = []
    # 记录每个 epoch 智能体做了多少决策
    epoch_lengths = []

    print("初始化完成，开始训练！")
    print("=" * 50)

    # 初始化日志文件
    with open(log_filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', 'Total_Reward', 'Timestep_counter',
                         'Avg_Job_Actor_Loss', 'Avg_Job_Critic_Loss',
                         'Avg_Machine_Actor_Loss', 'Avg_Machine_Critic_Loss',
                         'Avg_Obj_Actor_Loss', 'Avg_Obj_Critic_Loss'])

    # --- 新增: 初始化验证日志文件 ---
    with open(validation_log_filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', 'TWT', 'U_ave', 'W_std'])

    # --- 创建实例生成器 ---
    instance_generator = InstanceGenerator(config.generation_params)

    # 使用 tqdm 包装 range(1, max_epochs + 1)
    # desc="Training Epochs" 设置了进度条的描述文字
    epoch_pbar = tqdm(range(1, max_epochs + 1), desc="Training Epochs")

    # ======================================================
    # 2. 训练主循环 (对应 Algorithm 2 的 for epoch)
    # ======================================================
    for epoch in epoch_pbar:
        # 用于 job 累加损失的变量
        epoch_job_actor_losses = []
        epoch_job_critic_losses = []

        # 用于 machine 累加损失的变量
        epoch_machine_actor_losses = []
        epoch_machine_critic_losses = []

        # 用于 obj 累加损失的变量
        epoch_obj_actor_losses = []
        epoch_obj_critic_losses = []

        # 每个 epoch 的决策步
        timestep_counter = 0

        # 1. 生成一个新的随机实例
        instance_path = None
        if save_to_csv:
            instance_path = os.path.join("data", f"{run_id}", f"epoch_{epoch}_instance")
        num_machines, num_jobs, breakdowns = instance_generator.generate(save_path=instance_path)

        # 2. 用这个新实例创建一个全新的环境
        env = SchedulingEnv(num_machines, num_jobs, breakdowns, config)

        # 3. 重置环境和相关状态, 加载新的环境，得到一个 observation
        state = env.reset()
        done = False
        temp_objective = 1
        current_epoch_reward = 0

        # 修正后的主循环部分
        while not done:

            # 如果不需要重调度，就推进时间直到下一个事件
            if not done and env.simulation.event_queue:
                # 推进仿真时间
                env.simulation.step()

            # 检查是否需要重调度
            if env.simulation.reschedule_request:
                # a. 将重调度请求消耗掉
                env.simulation.reschedule_request = False

                timestep_counter += 1

                # a. 高层决策
                if timestep_counter % obj_update_freq == 0:
                    obj_action, obj_logprob = objective_agent.select_action(state)
                    temp_objective = obj_action + 1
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

                current_epoch_reward += reward

                job_memory.rewards.append(reward)
                job_memory.is_terminals.append(done)
                machine_memory.rewards.append(reward)
                machine_memory.is_terminals.append(done)

                # 高层决策累计的奖励
                if timestep_counter % obj_update_freq == 0:
                    accumulated_reward = sum(job_memory.rewards[-obj_update_freq:]) if job_memory.rewards else 0
                    obj_memory.rewards.append(accumulated_reward)
                    obj_memory.is_terminals.append(done)

                # e. 更新网络
                if timestep_counter % update_timestep == 0:
                    if len(job_memory.rewards) > 0:
                        job_actor_loss, job_critic_loss = job_agent.update(job_memory)
                        machine_actor_loss, machine_critic_loss = machine_agent.update(machine_memory)

                        # 将网络更新的损失添加到列表
                        epoch_job_actor_losses.append(job_actor_loss)
                        epoch_job_critic_losses.append(job_critic_loss)
                        epoch_machine_actor_losses.append(machine_actor_loss)
                        epoch_machine_critic_losses.append(machine_critic_loss)

                        job_memory.clear()
                        machine_memory.clear()

                if timestep_counter % high_level_update_period == 0:
                    if len(obj_memory.rewards) > 0:
                        obj_actor_loss, obj_critic_loss = objective_agent.update(obj_memory)

                        # 将网络更新的损失添加到列表
                        epoch_obj_actor_losses.append(obj_actor_loss)
                        epoch_obj_critic_losses.append(obj_critic_loss)

                        obj_memory.clear()

        # --------------------------------------------------
        # e. Epoch 结束后的日志记录和模型保存
        # --------------------------------------------------
        epoch_rewards.append(current_epoch_reward)
        epoch_lengths.append(timestep_counter)
        avg_reward_last_10 = np.mean(epoch_rewards[-10:])

        # 使用 set_postfix 方法来动态更新进度条右侧的信息
        epoch_pbar.set_postfix({
            'Avg_Reward': f'{avg_reward_last_10:.2f}',
            'Timestep_counter': timestep_counter
        })

        avg_job_actor_loss = np.mean(epoch_job_actor_losses) if epoch_job_actor_losses else 0
        avg_job_critic_loss = np.mean(epoch_job_critic_losses) if epoch_job_critic_losses else 0

        avg_machine_actor_loss = np.mean(epoch_machine_actor_losses) if epoch_machine_actor_losses else 0
        avg_machine_critic_loss = np.mean(epoch_machine_critic_losses) if epoch_machine_critic_losses else 0

        avg_obj_actor_loss = np.mean(epoch_obj_actor_losses) if epoch_obj_actor_losses else 0
        avg_obj_critic_loss = np.mean(epoch_obj_critic_losses) if epoch_obj_critic_losses else 0

        with open(log_filepath, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, current_epoch_reward, timestep_counter,
                             avg_job_actor_loss, avg_job_critic_loss, avg_machine_actor_loss,
                             avg_machine_critic_loss, avg_obj_actor_loss, avg_obj_critic_loss])

        if epoch % save_model_freq == 0:
            # # 可以在这里保留一个简单的保存提示
            # tqdm.write(f"--- Epoch {epoch}: 正在保存模型 ---")

            # 保存 ObjectiveAgent 的 Actor 和 Critic 网络
            torch.save(objective_agent.actor.state_dict(),
                       os.path.join(model_dir, f'objective_agent_actor.pth'))
            torch.save(objective_agent.critic.state_dict(),
                       os.path.join(model_dir, f'objective_agent_critic.pth'))

            # 保存 JobAgent 的 Actor 和 Critic 网络
            torch.save(job_agent.actor.state_dict(), os.path.join(model_dir, f'job_agent_actor.pth'))
            torch.save(job_agent.critic.state_dict(), os.path.join(model_dir, f'job_agent_critic.pth'))

            # 保存 MachineAgent 的 Actor 和 Critic 网络
            torch.save(machine_agent.actor.state_dict(), os.path.join(model_dir, f'machine_agent_actor.pth'))
            torch.save(machine_agent.critic.state_dict(), os.path.join(model_dir, f'machine_agent_critic.pth'))

            # 2. 在验证实例上进行评估
            validation_results = evaluate_and_plot(
                model_path=model_dir,
                instance_path=validation_instance_path,
                show_gantt=False
            )

            # 3. 记录验证结果
            if validation_results:
                with open(validation_log_filepath, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        epoch,
                        validation_results['TWT'],
                        validation_results['U_ave'],
                        validation_results['W_std']
                    ])

            # tqdm.write("模型保存成功！")
            # tqdm.write("-" * 50)

    print("=" * 50)
    print("训练结束！")


if __name__ == '__main__':
    train(save_to_csv=True)
