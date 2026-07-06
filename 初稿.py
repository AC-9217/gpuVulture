#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# 导入标准库
import argparse
import os
import sys
import time
import fcntl
import shlex
import subprocess
from pathlib import Path
from datetime import datetime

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


# 解析命令行参数
def parse_arguments():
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

    return parser.parse_args()

# 校验name是否为单层名称
def validate_single_child_name(name, description):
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

# 解析训练命令字符串
def parse_training_command_text(training_command_text):
    """
    功能描述：
        把 DEFAULT_TRAIN_COMMAND 中填写的训练命令字符串解析成命令列表。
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
def get_training_command(raw_training_command):
    """
    功能描述：
        获取最终要执行的训练命令。
        优先使用命令行中写在 -- 后面的训练命令。
        如果命令行没有传入训练命令，则解析 DEFAULT_TRAIN_COMMAND 字符串。

    各参数：
        raw_training_command (list[str])：
            argparse 捕获到的剩余命令行参数。

    返回值：
        list[str]：
            最终要执行的训练命令列表。

    异常：
        ValueError：
            当命令行和 DEFAULT_TRAIN_COMMAND 都没有提供训练命令时抛出。
    """
    training_command = list(raw_training_command)# 复制list

    if training_command:
        return training_command

    raise ValueError(
        "未提供训练命令。请在脚本参数最后添加：-- python3 train.py，"
        "或在 DEFAULT_TRAIN_COMMAND 中填写默认训练命令字符串。"
    )


# 显存分析
#--------------------------------------------------------------------------------------------------------------------------#

# 查询所有 GPU 的显存占用
def query_gpu_memory():
    """
    功能描述：
        调用 nvidia-smi 查询服务器上所有 GPU 的显存占用情况。
        查询结果只保留 GPU 编号和已使用显存，方便后续判断哪些卡空闲。

    各参数：
        无。

    返回值：
        list[tuple[int, int]]：
            GPU 显存占用列表。
            每个元素是一个二元组：
            第 1 项 int 表示 GPU 编号，例如 0、1、2。
            第 2 项 int 表示该 GPU 已使用显存，单位 MB。
            示例：
            [(0, 12), (1, 16120), (2, 34)]。

    异常：
        subprocess.CalledProcessError：
            当 nvidia-smi 执行失败时抛出。
    """
    # 获得显存占用信息
    """"
    返回值样例
    0, 15
    1, 13751
    2, 13755
    3, 1639
    4, 684
    5, 12040
    6, 3547
    7, 10425
    """"
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )

    # 封装成数组
    gpu_memory_list = []
    for line in result.stdout.strip().splitlines():
        gpu_index_text, memory_used_text = line.split(",")
        gpu_index = int(gpu_index_text.strip())
        memory_used_mb = int(memory_used_text.strip())
        gpu_memory_list.append((gpu_index, memory_used_mb))

    return gpu_memory_list


# 筛选空GPU
def get_free_gpu_indexes(gpu_memory_list, free_memory_threshold_mb):
    """
    功能描述：
        根据 free_memory_threshold_mb 阈值，找出当前所有空闲 GPU 的编号。
        该函数只负责统计所有满足条件的 GPU，不负责截取训练所需数量。

    各参数：
        gpu_memory_list (list[tuple[int, int]])：
            query_gpu_memory 函数返回的 GPU 显存占用列表。
            每个元素格式为 (GPU编号, 已使用显存MB)。
        free_memory_threshold_mb (int)：
            判断 GPU 空闲的显存阈值，单位 MB。

    返回值：
        list[int]：
            当前所有空闲 GPU 的编号列表。
            示例：[0, 2, 7]。
            如果没有空闲 GPU，则返回空列表 []。
    """
    return [
        gpu_index
        for gpu_index, memory_used_mb in gpu_memory_list
        if memory_used_mb < free_memory_threshold_mb
    ]


# 从空闲 GPU 中选出本次训练要用的卡
def find_free_gpus(gpu_memory_list, free_memory_threshold_mb, need_gpu_count):
    """
    功能描述：
        根据显存阈值筛选空闲 GPU。
        只要某张卡的已使用显存小于 free_memory_threshold_mb，就认为该卡当前可用于训练。
        当空闲卡数量达到 need_gpu_count 时，返回前 need_gpu_count 张卡。

    各参数：
        gpu_memory_list (list[tuple[int, int]])：
            query_gpu_memory 函数返回的 GPU 显存占用列表。
            每个元素格式为 (GPU编号, 已使用显存MB)。
        free_memory_threshold_mb (int)：
            判断 GPU 空闲的显存阈值，单位 MB。
        need_gpu_count (int)：
            本次训练需要同时找到的空闲 GPU 数量。

    返回值：
        list[int] | None：
            如果找到足够数量的空闲 GPU，返回 GPU 编号列表。
            示例：[2, 5]。
            如果空闲 GPU 数量不足，则返回 None。
    """
    free_gpus = get_free_gpu_indexes(gpu_memory_list, free_memory_threshold_mb)

    if len(free_gpus) >= need_gpu_count:
        return free_gpus[:need_gpu_count]

    return None



# 日志
#--------------------------------------------------------------------------------------------------------------------------#

# 创建运行文件目录
def prepare_runtime_paths(output_folder_name, lock_file_name, train_log_file_name):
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
    output_folder_name = validate_single_child_name(output_folder_name, "输出文件夹名称")
    lock_file_name = validate_single_child_name(lock_file_name, "锁文件名称")
    train_log_file_name = validate_single_child_name(train_log_file_name, "训练日志文件名称")
    # 创建文件夹
    runtime_dir = Path(".") / output_folder_name
    runtime_dir.mkdir(parents=True, exist_ok=True)
    # 合成锁文件和训练日志文件的路径
    lock_path = runtime_dir / lock_file_name
    train_log_path = runtime_dir / train_log_file_name

    return runtime_dir, lock_path, train_log_path

# 生成可读的 GPU 状态文本
def format_gpu_status(gpu_memory_list):
    """
    功能描述：
        把 GPU 显存占用列表转换成一行可读文本。
        该文本用于终端打印。

    各参数：
        gpu_memory_list (list[tuple[int, int]])：
            GPU 显存占用列表。
            每个元素格式为 (GPU编号, 已使用显存MB)。

    返回值：
        str：
            格式化后的 GPU 状态字符串。
            示例："GPU0:12MB, GPU1:16120MB, GPU2:34MB"。
    """
    return ", ".join(
        f"GPU{gpu_index}:{memory_used_mb}MB"
        for gpu_index, memory_used_mb in gpu_memory_list
    )

# 输出脚本自身的运行日志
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


# 目标任务
#--------------------------------------------------------------------------------------------------------------------------#

# 后台启动训练命令
def launch_training(selected_gpus, training_command, work_dir, train_log_path):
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
        training_command (list[str])：
            要执行的训练命令列表。
            示例：["python3", "train.py"]。
        work_dir (Path)：
            训练命令执行目录。
        train_log_path (Path)：
            训练日志文件路径。

    返回值：
        int：
            后台训练进程的 PID。
            该 PID 可用于初步排查任务是否还在运行。

    异常：
        OSError：
            当工作目录不存在或日志文件无法创建时抛出。
    """
    # 检查工作目录是否存在
    if not work_dir.exists():
        raise OSError(f"工作目录不存在：{work_dir}")
    # 限制GPU
    env = os.environ.copy()# 复制当前环境变量（字典类型）
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(gpu) for gpu in selected_gpus)  # 限制训练只看见这些物理 GPU

    with train_log_path.open("a", encoding="utf-8") as log_file:
        log_file.write("\n\n")
        log_file.write(f"## 自动启动训练：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        log_file.write(f"- 使用 GPU：{env['CUDA_VISIBLE_DEVICES']}\n")
        log_file.write(f"- 工作目录：{work_dir}\n")
        log_file.write(f"- 日志文件：{train_log_path}\n\n")
        log_file.write("```bash\n")
        log_file.write(" ".join(training_command) + "\n")
        log_file.write("```\n\n")
        log_file.flush()

        process = subprocess.Popen(
            training_command,
            cwd=str(work_dir),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    return process.pid


# 获取脚本运行锁
def acquire_script_lock(lock_file):
    """
    功能描述：
        获取一个非阻塞文件锁，防止同一个监控脚本被重复启动。
        如果另一个监控脚本已经在运行，本脚本会直接报错退出。

    各参数：
        lock_file (TextIO)：
            已打开的锁文件对象。
            文件路径由运行文件目录和锁文件名共同决定。

    返回值：
        None。

    异常：
        BlockingIOError：
            当锁已经被其他进程持有时抛出。
    """
    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)


# 主监控循环
def main():
    """
    功能描述：
        每隔 check_interval_seconds 秒执行一次 nvidia-smi。
        当同时发现 need_gpu_count 张 GPU 的显存占用低于 free_memory_threshold_mb 时，
        自动在 work_dir 路径中后台启动训练命令。
        启动训练进程后，本脚本会立即退出，避免重复启动训练任务。

    各参数：
        无。

    返回值：
        int：
            成功启动训练时返回训练进程 PID。
            1 表示脚本启动失败、锁被占用或运行时发生错误。
            注意：Linux 进程退出码只能表达 0 到 255 的小整数，所以脚本不会把 PID 当作退出码使用。
            PID 会打印在本脚本最后一条终端日志末尾，不会单独创建文件保存。
    """
    try:
        args = parse_arguments()
        training_command = get_training_command(args.training_command)
        # 获取日志路径
        runtime_dir, lock_path, train_log_path = prepare_runtime_paths(
            args.output_folder_name,
            args.lock_file_name,
            args.train_log_file_name,
        )
        work_dir = Path(args.work_dir)
        # 检查参数合法性
        if args.check_interval_seconds <= 0:
            raise ValueError("检查间隔必须大于 0。")
        if args.monitor_log_interval_seconds <= 0:
            raise ValueError("状态日志间隔必须大于 0。")
        if args.free_memory_threshold_mb < 0:
            raise ValueError("空闲显存阈值不能小于 0。")
        if args.need_gpu_count <= 0:
            raise ValueError("需要空闲卡数量必须大于 0。")

        with lock_path.open("w", encoding="utf-8") as lock_file:
            acquire_script_lock(lock_file)

            last_monitor_log_time = time.monotonic()  # 上一次输出脚本自身状态日志的时间，用于控制一分钟输出一次

            write_monitor_log(
                "开始监控 GPU 显存；"
                f"运行文件目录={runtime_dir}；"
                f"训练日志文件={train_log_path}；"
                f"检查间隔={args.check_interval_seconds}秒；"
                f"状态日志间隔={args.monitor_log_interval_seconds}秒；"
                f"空闲阈值=显存占用低于{args.free_memory_threshold_mb}MB；"
                f"需要空闲卡数量={args.need_gpu_count}张。"
            )

            while True:
                try:
                    # 查询GPU信息
                    gpu_memory_list = query_gpu_memory()
                    selected_gpus = find_free_gpus(# 从空闲 GPU 中选出本次训练要用的卡
                        gpu_memory_list,
                        args.free_memory_threshold_mb,
                        args.need_gpu_count,
                    )

                    free_gpus = get_free_gpu_indexes(
                        gpu_memory_list,
                        args.free_memory_threshold_mb,
                    )
                    now = time.monotonic()
                    # 如果找到了足够数量的空闲 GPU，就启动训练命令
                    if selected_gpus is not None:
                        pid = launch_training(
                            selected_gpus,
                            training_command,
                            work_dir,
                            train_log_path,
                        )
                        write_monitor_log(
                            f"成功蹲到空闲 GPU：{selected_gpus}；"
                            f"训练日志文件={train_log_path}；"
                            f"脚本即将退出；"
                            f"训练程序号={pid}"
                        )
                        return pid# 蹲到就退出
                    # 没有蹲到，继续等待
                    if now - last_monitor_log_time >= args.monitor_log_interval_seconds:
                        status_text = format_gpu_status(gpu_memory_list)# 生成可读的 GPU 状态文本
                        free_gpus = get_free_gpu_indexes(# 生成空闲 GPU 列表
                        gpu_memory_list,
                        args.free_memory_threshold_mb,
                    )
                        write_monitor_log(
                            f"继续等待；当前空闲 GPU 数量={len(free_gpus)}/{args.need_gpu_count}；"
                            f"空闲 GPU 列表={free_gpus}；"
                            f"显存状态：{status_text}"
                        )
                        last_monitor_log_time = now

                except subprocess.CalledProcessError as error:
                    now = time.monotonic()
                    if now - last_monitor_log_time >= args.monitor_log_interval_seconds:
                        write_monitor_log(f"nvidia-smi 执行失败：{error.stderr}")
                        last_monitor_log_time = now

                time.sleep(args.check_interval_seconds)

    except BlockingIOError:
        write_monitor_log("已有监控脚本正在运行，请检查输出文件夹中的锁文件。")
        return 1
    except Exception as error:
        write_monitor_log(f"脚本运行失败：{error}")
        return 1


# 程序入口
if __name__ == "__main__":
    result = main()
    if result > 1:
        sys.exit(0)  # 成功时 PID 已经打印在本脚本最后一条终端日志末尾，这里使用 0 作为正常退出码
    sys.exit(result)
