import logging


def setup_debugger_logger(log_filepath):
    """配置一个专门用于调试的logger。"""
    logger = logging.getLogger('debug_logger')
    logger.setLevel(logging.DEBUG)
    if logger.hasHandlers():
        logger.handlers.clear()
    file_handler = logging.FileHandler(log_filepath, mode='w')
    formatter = logging.Formatter('%(message)s')  # 调试时，我们可能不需要时间戳
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger

