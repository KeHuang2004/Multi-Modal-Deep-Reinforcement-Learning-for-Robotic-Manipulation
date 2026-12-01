# Multi-Modal Deep Reinforcement Learning for Robotic Manipulation

**English** · [简体中文](README.zh.md)

A Franka Panda arm learns to pick up a cube in [robosuite](https://robosuite.ai/). The task is split into three stages, and one PPO policy ([Stable-Baselines3](https://stable-baselines3.readthedocs.io/)) is trained across them:

`reaching -> grasping -> lifting`

The policy comes in two variants:

| Variant | Observation | Policy |
| --- | --- | --- |
| State-only | Joint, end-effector, cube and gripper state vector | `MlpPolicy` |
| Vision (multimodal) | State vector + eye-in-hand RGB-D image (`4 x H x W`) | `MultiInputPolicy` with a CNN feature extractor |

## Demo

The base environment (`python run_env.py`):

![1778915957274](image/README/1778915957274.png)

The trained policies (`python run_models.py`, add `-vision` for the vision policy):

![1778916406208](image/README/1778916406208.gif)
![1778916998943](image/README/1778916998943.gif)

## Project Structure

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

## Training

State-only:

```bash
python train/main/train_OSC_POSE.py
```

Vision:

```bash
python train/main/train_OSC_POSE.py -vision=true --ppo-config train/PPO_config_vision --models-config train/models_save_config_vision
```

## Testing

Standard test:

```bash
python test/test_common.py --model-path "<model.zip>"
```

Large test (defaults: `episodes=3000`, `num_envs=8`):

```bash
python test/test_3000.py --model-path "<model.zip>" --csv-path ".\\test_3000_results.csv"
```

## Environment Specification

This runtime environment layer is used by both training and tests.

### Responsibilities

- `env/reset.py`
  - Builds scene objects (robot, table, cube)
  - Performs reset/randomization
  - Exposes geometry/state helpers (`get_eef_pos`, `get_cube_pos`, rotation, contacts)
- `train/main/train_OSC_POSE.py`
  - Wraps the base env into a Gym-compatible training env
  - Applies staged control logic and reward pipeline integration

### Scene Defaults

- Table top center: `(0.0, 0.0, 0.9)`
- Cube size: `0.04`
- Panda reset EEF reference is defined in `env/objects/robot.py`

### Control

- Controller: `OSC_POSE`
- Delta action space with per-axis output range around `[-0.01, +0.01]`

### Current Stage Behavior (High Level)

- Reaching:
  - Policy controls XY (with current lock/unlock logic in `train_OSC_POSE.py`)
  - Z is stage-scripted in two phases (`1.4 -> 1.0`, then `1.0 -> 0.93`)
  - Gripper commanded open
- Grasping:
  - Arm motion frozen
  - Gripper commanded close
- Lifting:
  - XY nudged toward world origin
  - Z commanded upward
  - Gripper commanded close

## Observation Specification

Two observation modes are supported.

### 1) State-only

- Source: `train/observation/state.py`
- Output: flat vector (`float32`)
- Used with `MlpPolicy` + state feature extractor

Typical contents include:

- Joint positions / velocities
- EEF pose summary
- Cube pose
- Target-relative errors
- Gripper state signals

### 2) Vision (multimodal)

- Sources:
  - `train/observation/state.py`
  - `train/observation/vision.py`
- Output: `Dict(state, vision)`
  - `state`: flat vector
  - `vision`: RGBD tensor (`4 x H x W`)

Used with:

- `MultiInputPolicy`
- `LocateMultimodalFeatureExtractor` in `train/network/vision_cnn.py`

## Panda Orientation Notes

Reference for orientation usage in this project.

### Rotation Matrix Convention

For end-effector rotation `R_eef`:

- `R_eef[:, 0]` = local X axis in world frame
- `R_eef[:, 1]` = local Y axis in world frame
- `R_eef[:, 2]` = local Z axis in world frame

### Downward Alignment Metric

The code commonly uses:

- `world_down = [0, 0, -1]`
- `alignment = dot(R_eef[:,2], world_down)`
- `down_angle_deg = acos(clamp(alignment, -1, 1))` in degrees

Interpretation:

- Alignment closer to `1.0` means more downward
- Smaller angle means more downward

This metric is used in logs and in the reaching-stage orientation correction logic.

## Reward Specification

Reward logic is implemented in:

- `train/reward/reaching.py`
- `train/reward/grasping.py`
- `train/reward/lifting.py`
- `train/reward/total_reward.py`

and configured by:

- `train/reward_config`

### Pipeline

Three stages:

1. Reaching
2. Grasping
3. Lifting

`total_reward` combines stage rewards using configured stage weights:

- Stage 0: `reach_total_reward * reaching_reward`
- Stage 1: `reach_total_reward + grasp_total_reward * grasping_reward`
- Stage 2: `reach_total_reward + grasp_total_reward + lift_total_reward * lifting_reward`

### Reaching Reward

- Current reaching reward is XY-based (normalized to `[0, 1]`)
- Uses `k_xy`, `w_x`, `w_y` from config
- Z is still tracked as error metric in logs but not part of reaching reward score

### Grasping Reward

- Binary-style grasping success signal (from contact logic)

### Lifting Reward

- Reward uses gripper close term + lift height term
- Final success is based on relative lift height:
  - `lift_height >= success_lift_height` (configured, currently `0.2`)

### Task Success

Task success (`is_success=True`) requires stage-wise consecutive success counters to pass:

- `reach_ready_consecutive_steps`
- `grasp_success_consecutive_steps`
- `lift_success_consecutive_steps`

## Training Specification

This section summarizes training behavior of `train/main/train_OSC_POSE.py`.

### Configuration Files

- PPO (state): `train/PPO_config`
- PPO (vision): `train/PPO_config_vision`
- Model output (state): `train/models_save_config`
- Model output (vision): `train/models_save_config_vision`
- Reward: `train/reward_config`

### Training Outputs

For a run configured with `<model_save_path>/<model_name>`:

- `<model_name>.zip`
- `<model_name>_checkpoint_latest.zip` (if enabled)
- `<model_name>_interrupted.zip` (if enabled)
- `tensorboard/`
- `terminal.log`

### Logging

During training:

- Progress bar (`tqdm`)
- Per-episode summary tables (reward and pose summary)
- PPO training stats from SB3

### Policy Setup

- State mode:
  - `MlpPolicy`
  - `LocateStateFeatureExtractor`
- Vision mode:
  - `MultiInputPolicy`
  - `LocateMultimodalFeatureExtractor`
