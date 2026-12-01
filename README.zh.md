# 面向机器人操作的多模态深度强化学习

[English](README.md) · **简体中文**

让 Franka Panda 机械臂在 [robosuite](https://robosuite.ai/) 仿真中学会抓起方块。任务分为三个阶段，用一个 PPO 策略（[Stable-Baselines3](https://stable-baselines3.readthedocs.io/)）贯穿训练：

`接近（reaching） -> 抓取（grasping） -> 抬升（lifting）`

策略有两个版本：

| 版本 | 观测 | 策略 |
| --- | --- | --- |
| 仅状态 | 关节、末端执行器、方块和夹爪的状态向量 | `MlpPolicy` |
| 视觉（多模态） | 状态向量 + 手眼相机 RGB-D 图像（`4 x H x W`） | 带 CNN 特征提取器的 `MultiInputPolicy` |

## 演示

基础环境（`python run_env.py`）：

![1778915957274](image/README/1778915957274.png)

训练好的策略（`python run_models.py`，加 `-vision` 运行视觉版本）：

![1778916406208](image/README/1778916406208.gif)
![1778916998943](image/README/1778916998943.gif)

## 项目结构

```text
v30/
├─ env/
│  ├─ reset.py
│  └─ objects/
├─ train/
│  ├─ main/train_OSC_POSE.py
│  ├─ reward/
│  ├─ observation/
│  ├─ network/
│  ├─ PPO_config
│  ├─ PPO_config_vision
│  ├─ models_save_config
│  ├─ models_save_config_vision
│  └─ reward_config
├─ test/
│  ├─ test_common.py
│  └─ test_3000.py
├─ env.md
├─ observation.md
├─ panda.md
├─ reward.md
└─ train.md
```

## 训练

仅状态输入：

```bash
python train/main/train_OSC_POSE.py
```

视觉输入：

```bash
python train/main/train_OSC_POSE.py -vision=true --ppo-config train/PPO_config_vision --models-config train/models_save_config_vision
```

## 测试

标准测试：

```bash
python test/test_common.py --model-path "<model.zip>"
```

大规模测试（默认 `episodes=3000`，`num_envs=8`）：

```bash
python test/test_3000.py --model-path "<model.zip>" --csv-path ".\\test_3000_results.csv"
```

## 环境说明

训练和测试共用这一层运行环境。

### 职责

- `env/reset.py`
  - 构建场景物体（机器人、桌子、方块）
  - 执行重置和随机化
  - 提供几何 / 状态辅助函数（`get_eef_pos`、`get_cube_pos`、旋转、接触）
- `train/main/train_OSC_POSE.py`
  - 把基础环境封装成兼容 Gym 的训练环境
  - 实现分阶段控制逻辑并接入奖励流程

### 场景默认值

- 桌面中心：`(0.0, 0.0, 0.9)`
- 方块尺寸：`0.04`
- Panda 重置时的末端执行器参考位姿定义在 `env/objects/robot.py`

### 控制

- 控制器：`OSC_POSE`
- 增量动作空间，每个轴的输出范围约为 `[-0.01, +0.01]`

### 各阶段行为（概要）

- 接近：
  - 策略控制 XY（锁定 / 解锁逻辑见 `train_OSC_POSE.py`）
  - Z 由脚本分两段控制（`1.4 -> 1.0`，再 `1.0 -> 0.93`）
  - 夹爪保持张开
- 抓取：
  - 机械臂停止运动
  - 夹爪闭合
- 抬升：
  - XY 向世界原点微调
  - Z 向上运动
  - 夹爪保持闭合

## 观测说明

支持两种观测模式。

### 1）仅状态

- 来源：`train/observation/state.py`
- 输出：一维向量（`float32`）
- 配合 `MlpPolicy` + 状态特征提取器使用

通常包含：

- 关节位置 / 速度
- 末端执行器位姿摘要
- 方块位姿
- 相对目标的误差
- 夹爪状态信号

### 2）视觉（多模态）

- 来源：
  - `train/observation/state.py`
  - `train/observation/vision.py`
- 输出：`Dict(state, vision)`
  - `state`：一维向量
  - `vision`：RGBD 张量（`4 x H x W`）

配合使用：

- `MultiInputPolicy`
- `train/network/vision_cnn.py` 中的 `LocateMultimodalFeatureExtractor`

## Panda 姿态说明

本项目中姿态的使用约定。

### 旋转矩阵约定

对于末端执行器旋转矩阵 `R_eef`：

- `R_eef[:, 0]` = 局部 X 轴在世界坐标系中的方向
- `R_eef[:, 1]` = 局部 Y 轴在世界坐标系中的方向
- `R_eef[:, 2]` = 局部 Z 轴在世界坐标系中的方向

### 朝下对齐指标

代码中常用：

- `world_down = [0, 0, -1]`
- `alignment = dot(R_eef[:,2], world_down)`
- `down_angle_deg = acos(clamp(alignment, -1, 1))`（单位：度）

含义：

- alignment 越接近 `1.0`，越朝下
- 角度越小，越朝下

这个指标用于日志，以及接近阶段的姿态修正逻辑。

## 奖励说明

奖励逻辑实现于：

- `train/reward/reaching.py`
- `train/reward/grasping.py`
- `train/reward/lifting.py`
- `train/reward/total_reward.py`

配置文件：

- `train/reward_config`

### 流程

分三个阶段：

1. 接近
2. 抓取
3. 抬升

`total_reward` 按配置的阶段权重合并各阶段奖励：

- 阶段 0：`reach_total_reward * reaching_reward`
- 阶段 1：`reach_total_reward + grasp_total_reward * grasping_reward`
- 阶段 2：`reach_total_reward + grasp_total_reward + lift_total_reward * lifting_reward`

### 接近奖励

- 当前的接近奖励基于 XY（归一化到 `[0, 1]`）
- 使用配置中的 `k_xy`、`w_x`、`w_y`
- Z 误差仍会记录在日志中，但不计入接近奖励

### 抓取奖励

- 二值化的抓取成功信号（来自接触判断逻辑）

### 抬升奖励

- 奖励由夹爪闭合项 + 抬升高度项组成
- 最终是否成功取决于相对抬升高度：
  - `lift_height >= success_lift_height`（可配置，当前为 `0.2`）

### 任务成功

任务成功（`is_success=True`）要求各阶段的连续成功计数都达到要求：

- `reach_ready_consecutive_steps`
- `grasp_success_consecutive_steps`
- `lift_success_consecutive_steps`

## 训练说明

本节概述 `train/main/train_OSC_POSE.py` 的训练行为。

### 配置文件

- PPO（状态）：`train/PPO_config`
- PPO（视觉）：`train/PPO_config_vision`
- 模型输出（状态）：`train/models_save_config`
- 模型输出（视觉）：`train/models_save_config_vision`
- 奖励：`train/reward_config`

### 训练输出

对于配置为 `<model_save_path>/<model_name>` 的训练：

- `<model_name>.zip`
- `<model_name>_checkpoint_latest.zip`（如启用）
- `<model_name>_interrupted.zip`（如启用）
- `tensorboard/`
- `terminal.log`

### 日志

训练期间输出：

- 进度条（`tqdm`）
- 每个 episode 的汇总表（奖励和位姿摘要）
- SB3 的 PPO 训练统计

### 策略设置

- 状态模式：
  - `MlpPolicy`
  - `LocateStateFeatureExtractor`
- 视觉模式：
  - `MultiInputPolicy`
  - `LocateMultimodalFeatureExtractor`
