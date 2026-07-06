#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# 导入标准库
import sys
import time
import subprocess

# 导入本地模块
from gpu_memory import GpuMemoryQuery
from parameters import ProgramParameters
from runtime_files import RuntimeFiles
from script_lock import acquire_script_lock
from training_launcher import TrainingCommandRunner


# 主流程
#--------------------------------------------------------------------------------------------------------------------------#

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
        parameters = ProgramParameters()
        gpu_memory_query = GpuMemoryQuery()
        runtime_files = RuntimeFiles(
            parameters.output_folder_name,
            parameters.lock_file_name,
            parameters.train_log_file_name,
        )
        training_runner = TrainingCommandRunner(
            parameters.raw_training_command,
            parameters.default_train_command,
            parameters.work_dir,
            runtime_files.train_log_path,
        )

        with runtime_files.lock_path.open("w", encoding="utf-8") as lock_file:
            acquire_script_lock(lock_file)

            last_monitor_log_time = time.monotonic()  # 上一次输出脚本自身状态日志的时间，用于控制一分钟输出一次

            runtime_files.write_monitor_log(
                "开始监控 GPU 显存；"
                f"运行文件目录={runtime_files.runtime_dir}；"
                f"训练日志文件={runtime_files.train_log_path}；"
                f"检查间隔={parameters.check_interval_seconds}秒；"
                f"状态日志间隔={parameters.monitor_log_interval_seconds}秒；"
                f"空闲阈值=显存占用低于{parameters.free_memory_threshold_mb}MB；"
                f"需要空闲卡数量={parameters.need_gpu_count}张。"
            )

            while True:
                try:
                    # 查询GPU信息
                    gpu_memory_list = gpu_memory_query.query_gpu_memory()
                    selected_gpus = gpu_memory_query.find_free_gpus(# 从空闲 GPU 中选出本次训练要用的卡
                        gpu_memory_list,
                        parameters.free_memory_threshold_mb,
                        parameters.need_gpu_count,
                    )
                    free_gpus = gpu_memory_query.get_free_gpu_indexes(# 生成空闲 GPU 列表
                        gpu_memory_list,
                        parameters.free_memory_threshold_mb,
                    )
                    now = time.monotonic()
                    # 如果找到了足够数量的空闲 GPU，就启动训练命令
                    if selected_gpus is not None:
                        pid = training_runner.train(selected_gpus)
                        runtime_files.write_monitor_log(
                            f"成功蹲到空闲 GPU：{selected_gpus}；"
                            f"训练日志文件={runtime_files.train_log_path}；"
                            f"脚本即将退出；"
                            f"训练程序号={pid}"
                        )
                        return pid# 蹲到就退出
                    # 没有蹲到，继续等待
                    if now - last_monitor_log_time >= parameters.monitor_log_interval_seconds:
                        status_text = gpu_memory_query.format_gpu_status(gpu_memory_list)# 生成可读的 GPU 状态文本
                        runtime_files.write_monitor_log(
                            f"继续等待；当前空闲 GPU 数量={len(free_gpus)}/{parameters.need_gpu_count}；"
                            f"空闲 GPU 列表={free_gpus}；"
                            f"显存状态：{status_text}"
                        )
                        last_monitor_log_time = now

                except subprocess.CalledProcessError as error:
                    now = time.monotonic()
                    if now - last_monitor_log_time >= parameters.monitor_log_interval_seconds:
                        runtime_files.write_monitor_log(f"nvidia-smi 执行失败：{error.stderr}")
                        last_monitor_log_time = now

                time.sleep(parameters.check_interval_seconds)

    except BlockingIOError:
        RuntimeFiles.write_monitor_log("已有监控脚本正在运行，请检查输出文件夹中的锁文件。")
        return 1
    except Exception as error:
        RuntimeFiles.write_monitor_log(f"脚本运行失败：{error}")
        return 1


# 程序入口
if __name__ == "__main__":
    result = main()
    if result > 1:
        sys.exit(0)  # 成功时 PID 已经打印在本脚本最后一条终端日志末尾，这里使用 0 作为正常退出码
    sys.exit(result)
