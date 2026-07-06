#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# 导入标准库
from pathlib import Path
from datetime import datetime


# 运行文件与日志
#--------------------------------------------------------------------------------------------------------------------------#

# 运行文件管理器
class RuntimeFiles:
    """
    功能描述：
        管理脚本运行时会用到的目录、锁文件、训练日志文件和终端日志输出。
        本程序自身日志只输出到终端，不创建监控日志文件。
    """

    # 初始化运行文件管理器
    def __init__(self, output_folder_name, lock_file_name, train_log_file_name):
        """
        功能描述：
            创建当前目录下的运行文件目录，并组装锁文件和训练日志文件路径。

        各参数：
            output_folder_name (str)：
                当前目录下用于保存运行文件的文件夹名称。
            lock_file_name (str)：
                脚本锁文件名。
            train_log_file_name (str)：
                训练程序日志文件名。

        返回值：
            None。

        异常：
            ValueError：
                当文件夹名或文件名不符合要求时抛出。
            OSError：
                当运行文件目录无法创建时抛出。
        """
        self.runtime_dir, self.lock_path, self.train_log_path = self._prepare_runtime_paths(
            output_folder_name,
            lock_file_name,
            train_log_file_name,
        )

    # 校验name是否为单层名称
    @staticmethod
    def _validate_single_child_name(name, description):
        """
        功能描述：
            校验文件夹名或文件名是否是当前目录下的单层名称。
            该函数用于避免把锁文件和训练日志写到当前目录之外。

        各参数：
            name (str)：
                待校验的名称。
            description (str)：
                名称用途描述，用于报错信息。

        返回值：
            str：
                校验后的名称。

        异常：
            ValueError：
                当名称为空、是绝对路径、包含多级目录或包含上级目录引用时抛出。
        """
        path = Path(name)

        if not name or path.is_absolute() or len(path.parts) != 1 or name in (".", ".."):# 防止name为空，防止绝对路径，防止不是单个文件夹或文件名，不是.或者..
            raise ValueError(f"{description}必须是当前目录下的单层名称：{name}")

        return name

    # 创建运行文件目录
    def _prepare_runtime_paths(self, output_folder_name, lock_file_name, train_log_file_name):
        """
        功能描述：
            创建当前目录下的运行文件目录，并组装锁文件和训练日志文件路径。
            本脚本自身不再创建监控日志文件，只会在终端打印运行日志。

        各参数：
            output_folder_name (str)：
                当前目录下用于保存运行文件的文件夹名称。
            lock_file_name (str)：
                脚本锁文件名。
            train_log_file_name (str)：
                训练程序日志文件名。

        返回值：
            tuple[Path, Path, Path]：
                第 1 项 Path 表示运行文件目录。
                第 2 项 Path 表示脚本锁文件路径。
                第 3 项 Path 表示训练日志文件路径。

        异常：
            ValueError：
                当文件夹名或文件名不符合要求时抛出。
            OSError：
                当运行文件目录无法创建时抛出。
        """
        # 校验文件夹名、文件名是否符合要求
        output_folder_name = self._validate_single_child_name(output_folder_name, "输出文件夹名称")
        lock_file_name = self._validate_single_child_name(lock_file_name, "锁文件名称")
        train_log_file_name = self._validate_single_child_name(train_log_file_name, "训练日志文件名称")
        # 创建文件夹
        runtime_dir = Path(".") / output_folder_name
        runtime_dir.mkdir(parents=True, exist_ok=True)
        # 合成锁文件和训练日志文件的路径
        lock_path = runtime_dir / lock_file_name
        train_log_path = runtime_dir / train_log_file_name

        return runtime_dir, lock_path, train_log_path

    # 输出脚本自身的运行日志
    @staticmethod
    def write_monitor_log(message):
        """
        功能描述：
            打印蹲卡脚本自身的运行日志。
            本脚本自身的日志只输出到终端，不会创建监控日志文件。

        各参数：
            message (str)：
                要记录的日志正文，不需要手动附加时间戳。
                函数会自动在前面加上当前时间。

        返回值：
            None。

        异常处理：
            无。
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        full_message = f"[{timestamp}] {message}"

        print(full_message, flush=True)
