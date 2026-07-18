# 服务器使用指南

面向深度学习研究新手的 Linux 服务器操作手册，基于实际训练流程整理。涵盖 conda 环境管理、GPU 监控、tmux 会话、训练启停与恢复、日志查看等高频操作。

> 本指南命令以 SGA-Net 项目为例，路径 `/mnt/sdc/wzj/SGA-Net`、环境名 `sganet` 请按你的实际情况替换。

## 目录

- [1. 连接与环境准备](#1-连接与环境准备)
- [2. GPU 状态监控](#2-gpu-状态监控)
- [3. tmux 会话管理](#3-tmux-会话管理)
- [4. 训练任务启动](#4-训练任务启动)
- [5. 训练恢复](#5-训练恢复)
- [6. 训练停止](#6-训练停止)
- [7. 日志查看](#7-日志查看)
- [8. 常见问题 FAQ](#8-常见问题-faq)
- [附录：常用命令速查表](#附录常用命令速查表)

---

## 1. 连接与环境准备

### 1.1 SSH 连接服务器

Windows 用户推荐使用 **MobaXterm**（自带 X11 转发、SFTP 文件浏览器、多标签终端）。

打开 MobaXterm → Session → SSH：

- Remote host：服务器 IP
- Specify username：你的用户名
- Port：22（默认）

连接成功后，左侧会出现 SFTP 文件浏览器，可直接拖拽上传下载文件。

### 1.2 激活 conda 环境

每次登录后，需要先激活 conda 再激活项目环境：

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /mnt/sdc/wzj/envs/sganet
cd /mnt/sdc/wzj/SGA-Net
```

说明：
- `source` 会把 `conda` 命令加载到当前 shell，否则直接执行 `conda activate` 会报 `conda: command not found`。
- 这里用的是环境的绝对路径，等价于先 `conda env list` 找到名字再 `conda activate sganet`。
- `cd` 进入项目根目录，后续所有相对路径（如 `scripts/`、`manifests/`）都以此为基准。

### 1.3 验证环境是否就绪

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

应输出 PyTorch 版本和 `True`。如果为 `False`，检查驱动与 CUDA 版本是否匹配。

---

## 2. GPU 状态监控

训练前必须确认目标 GPU 空闲，避免抢卡导致 OOM。

### 2.1 快速查看所有 GPU 状态

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu,temperature.gpu \
  --format=csv,noheader
```

输出示例：

```
0, NVIDIA GeForce RTX 4090, 1024 MiB, 22976 MiB, 0 %, 35 C
1, NVIDIA GeForce RTX 4090, 512 MiB, 23488 MiB, 0 %, 33 C
```

关注两列：
- `memory.free`：可用显存，至少要大于模型 + batch 所需。
- `utilization.gpu`：当前利用率，0% 表示空闲。

### 2.2 查看当前 GPU 占用进程

```bash
nvidia-smi
```

完整输出会列出每个 GPU 上运行的进程 PID。如果某张卡被别人的进程占用，换一张。

### 2.3 实时监控特定 GPU

训练启动后用 `watch` 持续观察物理卡的占用：

```bash
watch -n 2 "nvidia-smi -i 5,6"
```

- `-n 2`：每 2 秒刷新一次。
- `-i 5,6`：只看物理 GPU 5、6。
- `Ctrl+C` 退出监控。

注意：`nvidia-smi -i` 里的编号是**物理 GPU 编号**，与程序内部 `cuda:0`、`cuda:1` 不同（见 [8.1 节](#81-cuda_visible_devices-重映射)）。

---

## 3. tmux 会话管理

### 3.1 为什么需要 tmux

直接在 SSH 终端里跑训练，一旦 MobaXterm 窗口关闭或网络断开，训练进程会被杀掉。**tmux** 是一个终端复用器，它把训练进程挂在后台会话里，断开连接后训练继续运行。

### 3.2 创建新会话

```bash
tmux new -s sganet-formal
```

- `-s sganet-formal`：会话名，自定义。
- 进入后屏幕底部出现**绿色状态栏**，表示已在 tmux 内。
- 进入 tmux 后需要**重新激活环境**（见 1.2 节），因为 tmux 是一个新的 shell。

### 3.3 分离会话（detach，让训练在后台继续）

在 tmux 内按顺序操作：

1. 按 `Ctrl+B`，松开
2. 按 `D`

此时回到普通 SSH 终端，训练仍在后台运行。可以安全关闭 MobaXterm。

### 3.4 重新连接会话（attach）

下次登录后：

```bash
tmux attach -t sganet-formal
```

如果只有一个会话，可省略名字：

```bash
tmux attach
```

### 3.5 查看所有会话

```bash
tmux ls
```

### 3.6 删除会话

先确认会话内没有训练在跑（见 [6. 训练停止](#6-训练停止)），再删除：

```bash
tmux kill-session -t sganet-formal
```

删除后重新创建干净会话：

```bash
tmux new-session -s sganet-formal
```

> **注意**：`tmux kill-session` 会终止该会话内所有仍在运行的进程。若 `pgrep` 仍有训练进程，先停止训练再删除会话。

---

## 4. 训练任务启动

### 4.1 配置环境变量

在 tmux 内（或当前 shell）依次执行：

```bash
# GPU 选择（物理 GPU 编号）
export CUDA_VISIBLE_DEVICES=5,6

# CLIP 模型缓存目录，避免每次下载
export CLIP_CACHE_DIR=/mnt/sdc/wzj/.cache/clip

# CUDA 确定性计算所需
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# 数据集根目录
export CAUSAL_SPLIT_ROOT=/mnt/sdc/wzj/datasets_causal_splits

# DataLoader 工作进程数
export TRAIN_NUM_WORKERS=8
export EVAL_NUM_WORKERS=8

# 防止之前会话残留的环境变量干扰
unset PYTORCH_CUDA_ALLOC_CONF
unset START_INDEX SAVE_DIR LOG_DIR STATUS_FILE RUN_ROOT
```

说明：
- `CUDA_VISIBLE_DEVICES=5,6` 只把物理 5、6 号卡暴露给程序，程序内部会重新编号为 `cuda:0`、`cuda:1`（见 [8.1 节](#81-cuda_visible_devices-重映射)）。
- `unset` 用于清掉上次会话可能残留的变量，避免启动脚本读到旧的 `RUN_ROOT` 等。
- 如果只用单卡，写 `export CUDA_VISIBLE_DEVICES=1`。

### 4.2 启动前自检

**① 确认可见 GPU 数量与编号：**

```bash
python - <<'PY'
import os, torch
print("CUDA_VISIBLE_DEVICES:", os.environ["CUDA_VISIBLE_DEVICES"])
print("Visible GPUs:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
assert torch.cuda.device_count() == 2
print("GPU check: PASS")
PY
```

设置 `CUDA_VISIBLE_DEVICES=5,6` 时，期望输出：

```
CUDA_VISIBLE_DEVICES: 5,6
Visible GPUs: 2
0 NVIDIA GeForce RTX 4090
1 NVIDIA GeForce RTX 4090
GPU check: PASS
```

**② 确认 baseline checkpoint 存在（若训练依赖 warmup）：**

```bash
test -f output/checkpoints/baseline/399.tar && echo "baseline checkpoint: PASS"
```

**③ 确认启动器配置：**

```bash
grep -n "WARMUP_NAME\|require_warmup" scripts/run_text_guidance_causal_suite.sh
```

应包含：

```
WARMUP_NAME="${WARMUP_NAME:-baseline}"
--require_warmup 1
```

### 4.3 启动训练

```bash
bash scripts/run_text_guidance_causal_suite.sh manifests/pilot_seed0.tsv
```

启动后日志应出现：

```
Run root: /mnt/sdc/wzj/SGA-Net/runs/2026-07-18
Visible GPUs: 2
world_size=2
warmup_resume_file: .../baseline/399.tar
```

确认无误后即可 detach（见 [3.3 节](#33-分离会话detach让训练在后台继续)）。

---

## 5. 训练恢复

训练中断后，脚本会自动检测最近保存的 checkpoint 并续训。

### 5.1 检查已有 checkpoint

```bash
ls -lh /mnt/sdc/wzj/SGA-Net/runs/2026-07-18/experiments/checkpoints/*/
```

找到最新的 `last_epoch.tar`。

### 5.2 恢复训练

重新执行启动命令即可，脚本会自动添加 `--resume_from`：

```bash
bash scripts/run_text_guidance_causal_suite.sh manifests/pilot_seed0.tsv
```

日志应出现：

```
resume from checkpoint: .../last_epoch.tar
```

如果某组实验已完整完成并存在 `result_summary.json`，脚本会**自动跳过**该组，从下一组开始。

---

## 6. 训练停止

### 6.1 在训练终端停止

在运行训练的 tmux 会话内按：

```
Ctrl+C
```

等待回到命令提示符。

### 6.2 确认进程已结束

```bash
pgrep -u "$USER" -af 'torchrun|metatrain_StyleAdv_RN.py'
```

- **没有输出**：进程已结束，可以安全关闭会话或重启训练。
- **仍有输出**：进程还在，等待几秒或再次 `Ctrl+C`，必要时 `kill <PID>`。

> 强制杀进程会丢失未保存的 checkpoint，优先用 `Ctrl+C` 优雅退出。

---

## 7. 日志查看

### 7.1 查看训练状态汇总

```bash
cat /mnt/sdc/wzj/SGA-Net/runs/2026-07-18/run_status.csv
```

列出每组实验的状态、指标等。

### 7.2 实时跟踪日志

```bash
tail -f /mnt/sdc/wzj/SGA-Net/runs/2026-07-18/logs/1_*.combined.log
```

或者用一条命令自动选最新的日志文件：

```bash
tail -f "$(ls -t /mnt/sdc/wzj/SGA-Net/runs/2026-07-18/logs/*.combined.log | head -1)"
```

`Ctrl+C` 退出跟踪。

### 7.3 查看当天所有生成文件

```bash
find /mnt/sdc/wzj/SGA-Net/runs/2026-07-18 -maxdepth 3 -type f | sort
```

### 7.4 查看所有错误日志

```bash
find /mnt/sdc/wzj/SGA-Net/runs/2026-07-18/logs \
  -name "*.stderr.txt" -type f -exec sh -c '
    echo "===== $1 ====="
    cat "$1"
  ' _ {} \;
```

---

## 8. 常见问题 FAQ

### 8.1 CUDA_VISIBLE_DEVICES 重映射

**现象**：设置了 `export CUDA_VISIBLE_DEVICES=5,6`，但程序内 `torch.cuda` 显示的编号是 `0`、`1`，而不是 `5`、`6`。

**这是正常的**。`CUDA_VISIBLE_DEVICES` 只把指定的物理卡暴露给程序，程序内部会从 0 开始连续重新编号：

| 物理 GPU | 程序内部编号 | 训练日志中的 rank |
| -------- | ------------ | ----------------- |
| GPU 5    | `cuda:0`     | rank 0            |
| GPU 6    | `cuda:1`     | rank 1            |

因此：

- 程序内 `torch.cuda.device_count() == 2`、设备名为 `0` 和 `1` 是正确的。
- 想看真实物理卡的占用，用 `nvidia-smi -i 5,6`，而不是看程序输出。

### 8.2 如何确认实际在用哪张物理 GPU

训练日志里的 `world_size` 与 `CUDA_VISIBLE_DEVICES` 中逗号分隔的卡数一致即可：

```
Visible GPUs: 2
world_size=2
```

再用 `watch -n 2 "nvidia-smi -i 5,6"` 看物理卡的显存和利用率是否在变化。

### 8.3 tmux 会话被占用或残留

无法 `tmux attach`，提示 `no sessions` 或会话名冲突时：

```bash
# 查看所有会话
tmux ls

# 确认没有训练在跑
pgrep -u "$USER" -af 'torchrun|metatrain_StyleAdv_RN.py'

# 没有进程输出后再删除
tmux kill-session -t sganet-formal

# 重新创建
tmux new-session -s sganet-formal
```

### 8.4 detach 后忘了训练在哪个会话

```bash
tmux ls
```

输出形如 `sganet-formal: 1 windows (created Wed Jul 17 10:23:11 2026) (attached)`，直接 `tmux attach -t sganet-formal` 即可。

### 8.5 OOM（显存不足）怎么办

- 用 `nvidia-smi` 换一张空闲的物理卡。
- 减小 batch size 或降低 `TRAIN_NUM_WORKERS`。
- 确认没有别的进程在用同一张卡：`nvidia-smi` 查看进程 PID。
- 如果是残留进程未释放，`kill -9 <PID>` 后重试。

### 8.6 训练启动后立刻报错

按顺序排查：

1. 环境是否激活：`which python` 应指向 `sganet` 环境。
2. `CUDA_VISIBLE_DEVICES` 设置是否正确，对应物理卡是否空闲。
3. 必要的环境变量是否都已 export（见 [4.1 节](#41-配置环境变量)）。
4. checkpoint 路径是否存在（见 [4.2 节](#42-启动前自检)）。
5. 查看错误日志（见 [7.4 节](#74-查看所有错误日志)）。

---

## 附录：常用命令速查表

| 场景 | 命令 |
| --- | --- |
| 激活环境 | `source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate /mnt/sdc/wzj/envs/sganet` |
| 进入项目 | `cd /mnt/sdc/wzj/SGA-Net` |
| 查看 GPU | `nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv,noheader` |
| 监控特定卡 | `watch -n 2 "nvidia-smi -i 5,6"` |
| 新建 tmux | `tmux new -s sganet-formal` |
| 分离 tmux | `Ctrl+B` 然后 `D` |
| 重连 tmux | `tmux attach -t sganet-formal` |
| 列出会话 | `tmux ls` |
| 删除会话 | `tmux kill-session -t sganet-formal` |
| 启动训练 | `bash scripts/run_text_guidance_causal_suite.sh manifests/pilot_seed0.tsv` |
| 检查训练进程 | `pgrep -u "$USER" -af 'torchrun\|metatrain_StyleAdv_RN.py'` |
| 查看状态 | `cat runs/2026-07-18/run_status.csv` |
| 实时日志 | `tail -f runs/2026-07-18/logs/*.combined.log` |
| 查看错误 | `find runs/2026-07-18/logs -name "*.stderr.txt" -exec cat {} \;` |
| 停止训练 | `Ctrl+C` |
| 强杀进程 | `kill -9 <PID>` |

---

## 使用建议

1. **每次登录先激活环境**，否则所有命令都会报 `command not found`。
2. **训练一定放在 tmux 里**，断网或关 MobaXterm 不会中断。
3. **启动前用 `nvidia-smi` 抢空闲卡**，别和别人的进程抢显存。
4. **日志路径里的日期**（如 `2026-07-18`）按当天实际日期替换。
5. **环境变量**建议写进一个 `setup_env.sh` 脚本，每次 `source setup_env.sh` 即可，避免手敲出错。
