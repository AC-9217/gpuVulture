#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# 导入标准库
import argparse
from dataclasses import dataclass
from dataclasses import field


# 参数
#--------------------------------------------------------------------------------------------------------------------------#

# 监控参数配置
DEFAULT_CHECK_INTERVAL_SECONDS = 1  # 每隔多少秒检查一次 nvidia-smi
DEFAULT_MONITOR_LOG_INTERVAL_SECONDS = 60  # 脚本自身每隔多少秒输出一次状态日志，避免每秒刷屏
DEFAULT_FREE_MEMORY_THRESHOLD_MB = 50  # 判断 GPU 空闲的显存阈值，低于该值才认为可用，单位 MB
DEFAULT_NEED_GPU_COUNT = 2  # 本次训练需要同时找到的空闲 GPU 数量

# 运行文件参数配置
DEFAULT_OUTPUT_FOLDER_NAME = "gpu_vulture_runtime"  # 当前目录下用于保存锁文件和训练日志的文件夹名称
DEFAULT_LOCK_FILE_NAME = "script.lock"  # 脚本锁文件名，防止重复运行多个监控脚本
DEFAULT_TRAIN_LOG_FILE_NAME = "Trainlog.md"  # 训练日志输出文件名，stdout 和 stderr 都会追加写入这里
DEFAULT_WORK_DIR = "."  # 训练命令执行目录，默认就是当前目录

# 训练命令参数配置
# 如果不想通过命令行传入训练命令，可以复制下面任意一种样例替换 DEFAULT_TRAIN_COMMAND
#
# 单行字符串样例：
# DEFAULT_TRAIN_COMMAND = "python train.py --device 0"
#
# 多行字符串样例：
# DEFAULT_TRAIN_COMMAND = r"""
# python train.py\
# --device 0\
# --batch 3
# """
DEFAULT_TRAIN_COMMAND = ""  # 如果不想通过命令行传入训练命令，可以按上面的样例填写


# 程序参数
@dataclass
class ProgramParameters:
    """
    功能描述：
        封装程序运行参数。
        创建对象时会自动解析命令行参数，并检查参数合法性。
    """

    argv: object = None
    output_folder_name: str = field(init=False)
    lock_file_name: str = field(init=False)
    train_log_file_name: str = field(init=False)
    work_dir: str = field(init=False)
    check_interval_seconds: float = field(init=False)
    monitor_log_interval_seconds: float = field(init=False)
    free_memory_threshold_mb: int = field(init=False)
    need_gpu_count: int = field(init=False)
    raw_training_command: list = field(init=False)
    default_train_command: str = field(default=DEFAULT_TRAIN_COMMAND, init=False)

    # 初始化程序参数
    def __post_init__(self):
        """
        功能描述：
            初始化程序参数。
            该函数会解析命令行参数，把参数写入当前对象，并检查参数合法性。

        各参数：
            无。

        返回值：
            None。

        异常：
            ValueError：
                当参数值不符合要求时抛出。
            SystemExit：
                当参数格式不正确或用户请求 --help 时由 argparse 抛出。
        """
        args = self._parse_arguments()
        self._load_arguments(args)
        self._validate_arguments()

    # 解析命令行参数
    def _parse_arguments(self):
        """
        功能描述：
            解析脚本运行参数。
            训练命令建议写在 -- 后面，这样训练命令自己的参数不会和本脚本参数混淆。

        各参数：
            无。

        返回值：
            argparse.Namespace：
                命令行参数解析结果。

        异常：
            SystemExit：
                当参数格式不正确或用户请求 --help 时由 argparse 抛出。
        """
        parser = argparse.ArgumentParser(
            description="等待指定数量的空闲 GPU，然后在后台启动任意训练命令。"
        )
        parser.add_argument(
            "--output-folder-name",
            default=DEFAULT_OUTPUT_FOLDER_NAME,
            help="当前目录下用于保存脚本锁文件和训练日志的文件夹名称。",
        )
        parser.add_argument(
            "--lock-file-name",
            default=DEFAULT_LOCK_FILE_NAME,
            help="输出文件夹中的脚本锁文件名。",
        )
        parser.add_argument(
            "--train-log-file-name",
            default=DEFAULT_TRAIN_LOG_FILE_NAME,
            help="输出文件夹中的训练日志文件名。",
        )
        parser.add_argument(
            "--work-dir",
            default=DEFAULT_WORK_DIR,
            help="训练命令执行目录。",
        )
        parser.add_argument(
            "--check-interval-seconds",
            type=float,
            default=DEFAULT_CHECK_INTERVAL_SECONDS,
            help="每隔多少秒检查一次 nvidia-smi。",
        )
        parser.add_argument(
            "--monitor-log-interval-seconds",
            type=float,
            default=DEFAULT_MONITOR_LOG_INTERVAL_SECONDS,
            help="等待期间每隔多少秒在终端打印一次状态日志。",
        )
        parser.add_argument(
            "--free-memory-threshold-mb",
            type=int,
            default=DEFAULT_FREE_MEMORY_THRESHOLD_MB,
            help="GPU 已使用显存低于多少 MB 时认为空闲。",
        )
        parser.add_argument(
            "--need-gpu-count",
            type=int,
            default=DEFAULT_NEED_GPU_COUNT,
            help="本次训练需要同时找到的空闲 GPU 数量。",
        )
        parser.add_argument(
            "training_command",
            nargs=argparse.REMAINDER,
            help="要启动的训练命令，建议放在 -- 后面。",
        )

        return parser.parse_args(self.argv)

    # 写入命令行参数
    def _load_arguments(self, args):
        """
        功能描述：
            把 argparse 解析结果写入当前参数对象。

        各参数：
            args (argparse.Namespace)：
                _parse_arguments 函数返回的命令行参数解析结果。

        返回值：
            None。

        异常：
            无。
        """
        self.output_folder_name = args.output_folder_name
        self.lock_file_name = args.lock_file_name
        self.train_log_file_name = args.train_log_file_name
        self.work_dir = args.work_dir
        self.check_interval_seconds = args.check_interval_seconds
        self.monitor_log_interval_seconds = args.monitor_log_interval_seconds
        self.free_memory_threshold_mb = args.free_memory_threshold_mb
        self.need_gpu_count = args.need_gpu_count
        self.raw_training_command = args.training_command

    # 检查参数合法性
    def _validate_arguments(self):
        """
        功能描述：
            检查命令行参数是否合法。
            该函数只检查参数值本身，不负责检查文件系统状态。

        各参数：
            无。

        返回值：
            None。

        异常：
            ValueError：
                当参数值不符合要求时抛出。
        """
        if self.check_interval_seconds <= 0:
            raise ValueError("检查间隔必须大于 0。")
        if self.monitor_log_interval_seconds <= 0:
            raise ValueError("状态日志间隔必须大于 0。")
        if self.free_memory_threshold_mb < 0:
            raise ValueError("空闲显存阈值不能小于 0。")
        if self.need_gpu_count <= 0:
            raise ValueError("需要空闲卡数量必须大于 0。")
