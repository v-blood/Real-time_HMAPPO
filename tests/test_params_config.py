# tests/test_params_config.py

import pytest
from src.configs.params_config import Config


def test_config_initialization():
    """测试Config类是否可以被成功实例化。"""
    try:
        config = Config()
    except Exception as e:
        pytest.fail(f"Config class failed to initialize: {e}")
    assert config is not None, "Config object should not be None"


def test_config_has_correct_attributes():
    """测试Config对象是否包含所有预期的参数字典。"""
    config = Config()
    assert hasattr(config, 'generation_params'), "Missing generation_params"
    assert hasattr(config, 'simulation_params'), "Missing simulation_params"
    assert hasattr(config, 'training_params'), "Missing training_params"
    assert isinstance(config.generation_params, dict)
    assert isinstance(config.training_params, dict)


def test_key_parameter_types():
    """测试几个关键参数的类型和结构是否符合预期。"""
    config = Config()

    # 检查生成参数
    gen_params = config.generation_params
    assert isinstance(gen_params['m'], tuple)
    assert isinstance(gen_params['new_jobs'], tuple)

    # 检查训练参数
    train_params = config.training_params
    assert isinstance(train_params['epochs'], int)
    assert isinstance(train_params['gamma'], float)
    assert isinstance(train_params['clip_epsilon'], float)


def test_print_info():
    # 1. 创建一个配置对象
    config = Config()

    # 2. 打印配置信息，检查是否正确加载
    print(config)

    # 3. 在其他模块中可以这样访问具体参数
    print("\n--- 访问示例 ---")
    print(f"机器数量范围: {config.generation_params['m']}")
    print(f"训练轮次: {config.training_params['epochs']}")
    print(f"PPO裁剪系数: {config.training_params['clip_epsilon']}")