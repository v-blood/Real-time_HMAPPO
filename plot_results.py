# plot_results.py

import pandas as pd
import matplotlib.pyplot as plt
import os


def plot_training_results(log_dir):
    """
    读取指定日志目录下的 training_log.csv 文件，并绘制训练曲线。
    """
    log_filepath = os.path.join(log_dir, "training_log.csv")

    if not os.path.exists(log_filepath):
        print(f"错误: 在 '{log_dir}' 中找不到 training_log.csv 文件。")
        return

    # 1. 使用 pandas 读取 CSV 文件
    df = pd.read_csv(log_filepath)

    # 创建一个包含多个子图的图表
    fig, axs = plt.subplots(3, 1, figsize=(12, 18), sharex=True)
    fig.suptitle(f'Training Curves for Run: {os.path.basename(log_dir)}', fontsize=16)

    # --------------------------------------------------
    # 子图 1: 奖励曲线 (Reward Curve)
    # --------------------------------------------------
    ax1 = axs[0]
    ax1.plot(df['Epoch'], df['Total_Reward'], label='Total Reward per Epoch', alpha=0.6)
    # 计算并绘制移动平均线，以观察长期趋势
    reward_moving_avg = df['Total_Reward'].rolling(window=50, min_periods=1).mean()
    ax1.plot(df['Epoch'], reward_moving_avg, label='Moving Average (50 epochs)', color='red', linewidth=2)
    ax1.set_ylabel('Total Reward')
    ax1.set_title('Reward over Epochs')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.6)

    # --------------------------------------------------
    # 子图 2: 损失曲线 (Loss Curves)
    # --------------------------------------------------
    ax2 = axs[1]
    # 只绘制 Critic Loss，因为它通常更能反映收敛情况
    ax2.plot(df['Epoch'], df['Avg_Job_Critic_Loss'], label='Job Critic Loss', alpha=0.7)
    ax2.plot(df['Epoch'], df['Avg_Machine_Critic_Loss'], label='Machine Critic Loss', alpha=0.7)
    ax2.plot(df['Epoch'], df['Avg_Obj_Critic_Loss'], label='Objective Critic Loss', alpha=0.7, linestyle='--')
    ax2.set_ylabel('Average Critic Loss')
    ax2.set_title('Critic Loss over Epochs')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.6)
    # 可以使用对数坐标轴来更好地观察数量级的变化
    # ax2.set_yscale('log')

    # --------------------------------------------------
    # 子图 3: Episode 长度曲线
    # --------------------------------------------------
    ax3 = axs[2]
    ax3.plot(df['Epoch'], df['Timestep_counter'], label='Episode Length', alpha=0.6, color='green')
    length_moving_avg = df['Timestep_counter'].rolling(window=50, min_periods=1).mean()
    ax3.plot(df['Epoch'], length_moving_avg, label='Moving Average (50 epochs)', color='purple', linewidth=2)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Number of Steps')
    ax3.set_title('Episode Length over Epochs')
    ax3.legend()
    ax3.grid(True, linestyle='--', alpha=0.6)

    # 保存图表
    save_path = os.path.join(log_dir, "training_curves.png")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path)
    print(f"训练曲线图已保存到: {save_path}")
    plt.show()


if __name__ == '__main__':
    # 使用方法：将这里的路径替换为您最新的日志目录路径
    # latest_log_dir = "logs/2023-10-28_15-30-00"  # 这是一个示例

    latest_log_dir = "logs"  # 这是一个示例

    # 自动寻找最新的日志目录
    log_root = "logs"
    if os.path.exists(log_root):
        all_runs = sorted(
            [os.path.join(log_root, d) for d in os.listdir(log_root) if os.path.isdir(os.path.join(log_root, d))])
        if all_runs:
            latest_log_dir = all_runs[-1]
            print(f"自动找到最新的日志目录: {latest_log_dir}")
            plot_training_results(latest_log_dir)
        else:
            print(f"在 '{log_root}' 目录下没有找到任何日志。")
    else:
        print(f"日志目录 '{log_root}' 不存在。")