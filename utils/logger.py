import logging
import sys
from os.path import dirname
# sys.path.append("..")
import datetime

def get_local_time():
    cur = datetime.datetime.now()
    cur = cur.strftime('%b-%d-%Y %H-%M-%S')
    # cur = cur.strftime('%Y-%m-%d %H点%M分%S秒')  # 修改为纯数字的年月日时分秒

    return cur

# def obtain_logger(filename):
#     home = dirname(__file__)
#     logger = logging.getLogger()
#     logger.setLevel(logging.INFO)
#     # 创建一个handler，用于写入日志文件
#     fh = logging.FileHandler(filename)
#     fh.setLevel(logging.DEBUG)
#     # 再创建一个handler，用于输出到控制台
#     ch = logging.StreamHandler()
#     ch.setLevel(logging.DEBUG)
#     # 定义handler的输出格式
#     formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
#     fh.setFormatter(formatter)
#     ch.setFormatter(formatter)
#     # 给logger添加handler
#     logger.addHandler(fh)
#     logger.addHandler(ch)
#     return logger

import logging
import os

def obtain_logger(filename, log_to_file=True):
    logger = logging.getLogger(__name__)  # 只获取当前模块的 logger
    logger.setLevel(logging.INFO)

    # 避免重复添加 handler
    if not logger.hasHandlers():
        # 创建控制台 handler（始终启用）
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)  # 让控制台显示 INFO 及以上的日志
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        # 如果需要写入日志文件
        if log_to_file:
            os.makedirs(os.path.dirname(filename), exist_ok=True)  # 确保目录存在
            fh = logging.FileHandler(filename, mode="a", encoding="utf-8")
            fh.setLevel(logging.DEBUG)  # 让文件记录 DEBUG 及以上的日志
            fh.setFormatter(formatter)
            logger.addHandler(fh)

    return logger
