#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# 导入标准库
import subprocess


# 显存查询
#--------------------------------------------------------------------------------------------------------------------------#

# GPU 显存查询器
class GpuMemoryQuery:
    """
    功能描述：
        封装所有 GPU 显存查询、筛选和格式化操作。
        后续如果要替换 nvidia-smi 或增加其他查询策略，只需要改这个类。
    """

    # 初始化 GPU 显存查询器
    def __init__(self, nvidia_smi_command="nvidia-smi"):
        """
        功能描述：
            初始化 GPU 显存查询器。

        各参数：
            nvidia_smi_command (str)：
                nvidia-smi 命令名称或路径。

        返回值：
            None。

        异常：
            无。
        """
        self.nvidia_smi_command = nvidia_smi_command

    # 查询所有 GPU 的显存占用
    def query_gpu_memory(self):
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
        # 返回值样例
        # 0, 15
        # 1, 13751
        # 2, 13755
        # 3, 1639
        # 4, 684
        # 5, 12040
        # 6, 3547
        # 7, 10425
        result = subprocess.run(
            [
                self.nvidia_smi_command,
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
    def get_free_gpu_indexes(self, gpu_memory_list, free_memory_threshold_mb):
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
    def find_free_gpus(self, gpu_memory_list, free_memory_threshold_mb, need_gpu_count):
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
        free_gpus = self.get_free_gpu_indexes(gpu_memory_list, free_memory_threshold_mb)

        if len(free_gpus) >= need_gpu_count:
            return free_gpus[:need_gpu_count]

        return None

    # 生成可读的 GPU 状态文本
    def format_gpu_status(self, gpu_memory_list):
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
