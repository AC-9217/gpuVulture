# gpuVulture

## 功能介绍

gpuVulture 是一个GPU蹲卡启动脚本。

它会循环查询每张GPU的显存占用，当空闲GPU数量达到要求后，自动在后台启动你指定的训练命令。


## 所需环境

- Python 3.7+。
- NVIDIA GPU机器，系统可直接执行nvidia-smi。（如果使用非N卡，重构gpu_memory.py中的GpuMemoryQuery即可）
- 训练命令本身所需的环境需要自行准备，例如 conda 环境、Python 包、数据文件等。

本项目本身只使用 Python 标准库，不需要额外安装依赖。

## 使用方法

### 基本用法

在项目根目录运行(确保已填写默认训练命令)：
```bash
python run.py
```
后台运行：
```bash
nohup python run.py > ./log.md 2>&1 &
```


### 常用参数

```bash
python3 -B run.py \
  --output-folder-name gpu_vulture_runtime \
  --need-gpu-count 2 \
  --free-memory-threshold-mb 50 \
  --check-interval-seconds 1 \
  --monitor-log-interval-seconds 60 \
  -- python train.py --batch 3
```

参数说明：

- `--output-folder-name`：当前目录下保存锁文件和训练日志的文件夹名称，默认 `gpu_vulture_runtime`。
- `--lock-file-name`：脚本锁文件名，默认 `script.lock`。
- `--train-log-file-name`：训练日志文件名，默认 `Trainlog.md`。
- `--work-dir`：训练命令执行目录，默认当前目录 `.`。
- `--check-interval-seconds`：每隔多少秒检查一次 GPU，默认 `1`。
- `--monitor-log-interval-seconds`：等待期间每隔多少秒打印一次状态日志，默认 `60`。
- `--free-memory-threshold-mb`：GPU 已使用显存低于多少 MB 时认为空闲，默认 `50`。
- `--need-gpu-count`：需要同时蹲到多少张空闲 GPU，默认 `2`。

### 使用默认训练命令

如果不想每次都在命令行传入训练命令，可以修改 [parameters.py](parameters.py) 中的 `DEFAULT_TRAIN_COMMAND`。


### 输出文件

假设使用默认输出文件夹 `gpu_vulture_runtime`，程序会自动创建：

```text
gpu_vulture_runtime/
├── script.lock
└── Trainlog.md
```

其中：

- `script.lock`：脚本锁文件，用于防止重复运行。
- `Trainlog.md`：训练程序日志文件，训练命令的 stdout 和 stderr 都会写入这里。

本程序自身的运行日志只打印到终端。


## 项目结构

```text
.
├── run.py
├── parameters.py
├── gpu_memory.py
├── runtime_files.py
├── training_launcher.py
└── script_lock.py
```

文件说明：

- `run.py`：主入口。负责组织整体流程：读取参数、初始化模块、循环监控 GPU、蹲到空闲 GPU 后启动训练。
- `parameters.py`：参数模块。定义默认参数和 `ProgramParameters` 数据类；创建 `ProgramParameters` 时会自动解析命令行参数并检查合法性。
- `gpu_memory.py`：GPU 显存查询模块。定义 `GpuMemoryQuery` 类，封装 `nvidia-smi` 查询、空闲 GPU 筛选、GPU 状态格式化。
- `runtime_files.py`：运行文件和日志模块。定义 `RuntimeFiles` 类，负责创建运行文件目录、生成锁文件路径、生成训练日志路径，以及打印本程序自身终端日志。
- `training_launcher.py`：训练命令运行模块。定义 `TrainingCommandRunner` 类，初始化时解析最终训练命令，调用 `train(selected_gpus)` 后在后台启动训练任务。
- `script_lock.py`：脚本锁模块。封装 `fcntl.flock`，用于防止同一个监控脚本重复运行。
