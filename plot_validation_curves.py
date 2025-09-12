import pandas as pd
import matplotlib.pyplot as plt
import os


def plot_validation_results(log_dir):
    """
    读取指定日志目录下的 validation_log.csv 文件，并绘制与论文图4类似的曲线。
    """
    log_filepath = os.path.join(log_dir, "validation_log.csv")

    if not os.path.exists(log_filepath):
        print(f"错误: 在 '{log_dir}' 中找不到 validation_log.csv 文件。")
        return

    # 使用 pandas 读取 CSV 文件
    df = pd.read_csv(log_filepath)

    if df.empty:
        print(f"警告: '{log_filepath}' 文件为空，无法绘制图表。")
        return

    # 创建一个 1x3 的子图布局，与论文图4一致
    fig, axs = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(f'Validation Curves for Run: {os.path.basename(log_dir)}', fontsize=16)

    # (a) TWT 曲线
    axs[0].plot(df['Epoch'], df['TWT'], color='skyblue', alpha=0.8)
    axs[0].set_title('(a) TWT per Training Epoch')
    axs[0].set_xlabel('Number of Training Epochs')
    axs[0].set_ylabel('TWT')
    axs[0].grid(True, linestyle='--', alpha=0.6)

    # (b) U_ave 曲线
    axs[1].plot(df['Epoch'], df['U_ave'], color='skyblue', alpha=0.8)
    axs[1].set_title('(b) U_ave per Training Epoch')
    axs[1].set_xlabel('Number of Training Epochs')
    axs[1].set_ylabel('U_ave')
    axs[1].grid(True, linestyle='--', alpha=0.6)

    # (c) W_std 曲线
    axs[2].plot(df['Epoch'], df['W_std'], color='skyblue', alpha=0.8)
    axs[2].set_title('(c) W_std per Training Epoch')
    axs[2].set_xlabel('Number of Training Epochs')
    axs[2].set_ylabel('W_std')
    axs[2].grid(True, linestyle='--', alpha=0.6)

    # 调整布局，防止标题重叠
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # 保存图表
    save_path = os.path.join(log_dir, "validation_curves.png")
    plt.savefig(save_path)
    print(f"验证曲线图已保存到: {save_path}")
    plt.show()


if __name__ == '__main__':
    # 这个脚本会自动查找最新的日志目录并进行绘图
    log_root = "logs"
    if os.path.exists(log_root):
        all_runs = sorted([d for d in os.listdir(log_root) if os.path.isdir(os.path.join(log_root, d))])
        if all_runs:
            latest_run_dir = os.path.join(log_root, all_runs[-1])
            print(f"自动找到最新的日志目录: {latest_run_dir}")
            plot_validation_results(latest_run_dir)
        else:
            print(f"在 '{log_root}' 目录中找不到任何运行日志。")
    else:
        print(f"日志根目录 '{log_root}' 不存在。")