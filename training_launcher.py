#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# 导入标准库
import os
import shlex
import subprocess
from pathlib import Path
from datetime import datetime


# 目标任务
#--------------------------------------------------------------------------------------------------------------------------#

# 训练命令运行器
class TrainingCommandRunner:
    """
    功能描述：
        封装训练命令的解析和启动。
        初始化对象时会获取最终训练命令，调用 train 方法时开始后台训练。
    """

    # 初始化训练命令运行器
    def __init__(self, raw_training_command, default_train_command, work_dir, train_log_path):
        """
        功能描述：
            初始化训练命令运行器。
            该函数会解析训练命令字符串，并获取最终要执行的训练命令。

        各参数：
            raw_training_command (list[str])：
                argparse 捕获到的剩余命令行参数。
            default_train_command (str)：
                parameters.py 中配置的默认训练命令字符串。
            work_dir (str | Path)：
                训练命令执行目录。
            train_log_path (Path)：
                训练日志文件路径。

        返回值：
            None。

        异常：
            ValueError：
                当命令行和 default_train_command 都没有提供训练命令时抛出。
        """
        self.work_dir = Path(work_dir)
        self.train_log_path = train_log_path
        self.training_command = self._get_training_command(
            raw_training_command,
            default_train_command,
        )

    # 解析训练命令字符串
    def _parse_training_command_text(self, training_command_text):
        """
        功能描述：
            把默认训练命令字符串解析成命令列表。
            支持单行命令，也支持使用反斜杠换行的多行命令。

        各参数：
            training_command_text (str)：
                训练命令字符串。
                示例："python train.py --device 0"。

        返回值：
            list[str]：
                解析后的训练命令列表。
                示例：["python", "train.py", "--device", "0"]。

        异常：
            ValueError：
                当训练命令不是字符串或解析结果为空时抛出。
        """
        # 检查训练命令是否为字符串
        if not isinstance(training_command_text, str):
            raise ValueError("DEFAULT_TRAIN_COMMAND 必须是一个字符串。")
        # 清洗前后空白和\换行符
        command_text = training_command_text.strip()
        command_text = command_text.replace("\\\r\n", " ")# windows的回车默认生成\r和\n
        command_text = command_text.replace("\\\n", " ")# linux的回车默认生成\n
        # 防止空值
        if not command_text:
            raise ValueError("DEFAULT_TRAIN_COMMAND 不能为空字符串。")

        return shlex.split(command_text)# 切分

    # 获取训练命令
    def _get_training_command(self, raw_training_command, default_train_command):
        """
        功能描述：
            获取最终要执行的训练命令。
            优先使用命令行中写在 -- 后面的训练命令。
            如果命令行没有传入训练命令，则解析 default_train_command 字符串。

        各参数：
            raw_training_command (list[str])：
                argparse 捕获到的剩余命令行参数。
            default_train_command (str)：
                默认训练命令字符串。

        返回值：
            list[str]：
                最终要执行的训练命令列表。

        异常：
            ValueError：
                当命令行和 default_train_command 都没有提供训练命令时抛出。
        """
        training_command = list(raw_training_command)# 复制list

        if training_command and training_command[0] == "--":
            training_command = training_command[1:]

        if training_command:
            return training_command

        if default_train_command:
            return self._parse_training_command_text(default_train_command)

        raise ValueError(
            "未提供训练命令。请在脚本参数最后添加：-- python3 train.py，"
            "或在 DEFAULT_TRAIN_COMMAND 中填写默认训练命令字符串。"
        )

    # 后台启动训练命令
    def train(self, selected_gpus):
        """
        功能描述：
            在指定的 GPU 上后台启动训练命令。
            函数会设置 CUDA_VISIBLE_DEVICES，使训练进程只能看到被选中的 GPU。
            训练进程的 stdout 和 stderr 会统一追加写入 train_log_path。
            启动训练后，该函数只返回后台进程 PID，不等待训练结束。

        各参数：
            selected_gpus (list[int])：
                被选中的 GPU 编号列表。
                长度应等于 need_gpu_count。
                示例：[0, 3] 表示使用物理 GPU0 和 GPU3。

        返回值：
            int：
                后台训练进程的 PID。
                该 PID 可用于初步排查任务是否还在运行。

        异常：
            OSError：
                当工作目录不存在或日志文件无法创建时抛出。
        """
        # 检查工作目录是否存在
        if not self.work_dir.exists():
            raise OSError(f"工作目录不存在：{self.work_dir}")
        # 限制GPU
        env = os.environ.copy()# 复制当前环境变量（字典类型）
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in selected_gpus)  # 限制训练只看见这些物理 GPU

        with self.train_log_path.open("a", encoding="utf-8") as log_file:
            log_file.write("\n\n")
            log_file.write(f"## 自动启动训练：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            log_file.write(f"- 使用 GPU：{env['CUDA_VISIBLE_DEVICES']}\n")
            log_file.write(f"- 工作目录：{self.work_dir}\n")
            log_file.write(f"- 日志文件：{self.train_log_path}\n\n")
            log_file.write("```bash\n")
            log_file.write(" ".join(self.training_command) + "\n")
            log_file.write("```\n\n")
            log_file.flush()

            process = subprocess.Popen(
                self.training_command,
                cwd=str(self.work_dir),
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        return process.pid
