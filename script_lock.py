#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# 导入标准库
import fcntl


# 脚本锁
#--------------------------------------------------------------------------------------------------------------------------#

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
