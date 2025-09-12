from src.configs.params_config import Config
from src.envs.instance_generator import InstanceGenerator


def create_instance():
    """
    生成一个用于验证的、固定的调度实例。
    """
    print("--- 正在创建固定的验证实例 ---")
    config = Config()

    # 根据论文图4的描述，修改生成参数
    # Use fixed values instead of ranges
    validation_params = config.generation_params
    validation_params['m'] = (20, 20)  # 固定机器数量为 20
    validation_params['mean_interarrival_time'] = (25, 25)  # 固定平均到达间隔为 25
    validation_params['no_wait_percentage'] = (0.2, 0.2)  # 固定 no-wait 比率为 0.2

    # 机器故障参数 (使用论文Table I中的固定值)
    validation_params['mean_time_between_failure'] = 475
    validation_params['mean_time_to_repair'] = 25

    # 我们可以适当减少工件数量，以便验证运行得更快
    validation_params['initial_jobs'] = (10, 10)
    validation_params['new_jobs'] = (50, 50)

    instance_generator = InstanceGenerator(validation_params)

    # 定义保存路径
    save_path = "data/validation_instance"

    # 生成并保存实例
    instance_generator.generate(save_path=save_path)

    print(f"--- 验证实例已成功创建并保存到: '{save_path}' ---")


if __name__ == '__main__':
    create_instance()