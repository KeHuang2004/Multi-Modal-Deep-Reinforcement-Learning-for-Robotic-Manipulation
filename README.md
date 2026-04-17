# Multimodal Panda Lift Project

## 1. Overview

This is a multimodal deep reinforcement learning project built on top of robosuite, MuJoCo, and Stable-Baselines3. The goal is to train a Panda robot arm to solve a simplified Lift task:

- A cube is placed at the center of the table.
- After reset, the Panda arm is initialized above the tabletop workspace.
- The policy uses multimodal observations to move above the target, descend, close the gripper, and lift the cube.

The project follows a layered design:

- `env/` defines the simulation world and task objects.
- `train/` defines the training wrapper, multimodal observations, reward functions, and network structure.
- `train.py` runs training.
- `run_models.py` loads a trained model for short playback tests.
- `test_models.py` evaluates trained models in batches.
- `run_env.py` directly inspects the environment and camera outputs.

  ![1776405746585](image/README/1776405746585.png)

## 2. Project Structure

```text
v22/
├─ run_env.py
├─ run_models.py
├─ test_models.py
├─ train.py
├─ env/
│  ├─ __init__.py
│  ├─ environment/
│  │  ├─ __init__.py
│  │  └─ custom_env.py
│  ├─ objects/
│  │  ├─ __init__.py
│  │  ├─ cube.py
│  │  ├─ panda.py
│  │  └─ table.py
│  └─ tasks/
│     ├─ __init__.py
│     └─ lift.py
└─ train/
   ├─ __init__.py
   ├─ multimodal_env.py
   ├─ runtime.py
   ├─ network/
   │  ├─ __init__.py
   │  ├─ multimodal_extractor.py
   │  └─ policy_kwargs.py
   ├─ observations/
   │  ├─ __init__.py
   │  ├─ dict_builder.py
   │  ├─ state_obs.py
   │  ├─ stage_obs.py
   │  └─ vision_obs.py
   └─ reward/
      ├─ __init__.py
      ├─ stage_metrics.py
      └─ staged_lift_reward.py
```

## 3. What `env/` Defines

`env/` is the low-level simulation layer. It does not implement the training algorithm directly. Instead, it builds the robot, table, cube, and task scene.

### `env/__init__.py`

It re-exports the main objects:

- `PandaObject`
- `TableObject`
- `CubeObject`
- `LiftTask`
- `CustomEnvironment`

This allows other code to import those components directly from the `env` package.

### `env/objects/`

This layer defines the configuration objects for scene objects and the robot.

Under the current default setup, the Lift scene contains three fixed elements:

- 1 Panda robot arm
- 1 table
- 1 cube

#### `env/objects/panda.py`

`PandaObject` is a configuration container for the Panda robot arm. It is not the robot simulation entity itself, but rather the set of parameters used to build one Panda arm.

Under the default environment settings, `PandaObject` can be understood as:

- Number of robots: 1 Panda
- Number of grippers: 1 default gripper
- Number of cameras: 1 eye-in-hand camera named `robot0_eye_in_hand`
- Image resolution: `256 x 256`
- Control frequency: `20 Hz`
- Maximum steps per episode: `300`
- Reset EEF target height: `0.4 m` above the table
- Workspace margin: `0.05 m` from each table edge
- Maximum IK reset attempts: `100`
- Maximum IK iterations per solve: `200`
- IK position tolerance: `5e-4`
- IK orientation tolerance: `5e-3`
- IK step size: `0.5`
- IK damping: `1e-4`
- IK orientation weight: `0.35`

The default gripper can be understood as the standard robosuite Panda two-finger gripper:

- The maximum opening is determined by the default Panda gripper joint range and is roughly `0.08 m` in total.
- The gripper has two finger sliding joints, but from a control perspective it behaves like a single open-close degree of freedom.
- The two `pad` parts are the contact surfaces mounted on the inner front side of each finger and are the surfaces that actually touch and pinch the object.

![1776374943560](image/README/1776374943560.png)

#### `env/objects/table.py`

`TableObject` describes the table. In the current default environment there is exactly one table, with the following parameters:

- Length: `1.0 m`
- Width: `1.0 m`
- Thickness: `0.05 m`
- World coordinates of the tabletop center: `(0.0, 0.0, 0.9)`
- Friction parameters: `(1.0, 0.005, 0.0001)`

These friction values control sliding resistance, in-place rotational resistance, and rolling resistance on the tabletop. The current configuration mainly suppresses lateral sliding while applying only weaker constraints to rotation and rolling.

Geometrically, the usable tabletop is a square plane of `1.0 m x 1.0 m`, centered above the world origin at `z = 0.9`.

#### `env/objects/cube.py`

`CubeObject` describes the task cube. In the current default environment there is exactly one cube, with the following parameters:

- Edge length: `0.04 m`
- Half edge length: `0.02 m`
- Color: `(1.0, 0.0, 0.0, 1.0)`, which is red
- Name: `cube`

In the current configuration, the cube is not randomly placed. It is reset to the exact center of the table every time. Given the tabletop height and the cube size, its center is located at:

- `x = 0.0`
- `y = 0.0`
- `z = 0.9 + 0.02 = 0.92`

### `env/tasks/`

This layer defines the task goal itself.

#### `env/tasks/lift.py`

`LiftTask` is intentionally simple and mainly describes:

- the task name
- the target lift height `target_lift_height`

This class only describes what the task goal is. It does not implement reward, observation, or reset behavior.

### `env/environment/`

This layer defines the actual environment class.

#### `env/environment/custom_env.py`

`CustomEnvironment` inherits from robosuite's `ManipulationEnv` and is the core of the low-level scene.

Its main responsibilities are:

- loading the Panda robot model
- creating the table arena
- creating the cube object
- combining the robot, table, and cube into a `ManipulationTask`
- fixing the cube pose during reset
- using Jacobian IK during reset to initialize the Panda end effector at a feasible pose inside the tabletop workspace
- providing debugging helpers such as cube position, EEF position, and task success status

This environment has several important design choices:

1. `reward()` always returns `0`.
   The base environment does not define the training reward. The real reward is provided by the training wrapper in `train/`.
2. The cube spawn position is fixed.
   This keeps the task difficulty more controlled and makes it easier to first learn the lift behavior.
3. Panda reset is not just random joint sampling.
   It first samples an EEF target inside the tabletop workspace, then solves IK for the arm joints. This is more stable than random joints and is better aligned with training from reasonable starting poses.
4. The end effector is kept facing downward during reset.
   This injects a grasping pose prior directly into the reset process.

## 4. What `train/` Defines

`train/` is the training logic layer. It turns the low-level environment into a Gymnasium environment suitable for PPO, and defines multimodal observations, reward functions, and network structure.

### `train/__init__.py`

It exports:

- `make_train_env`
- `resolve_model_load_path`

so training and testing scripts can call them directly.

### `train/runtime.py`

This file is the assembly hub for training components. It is responsible for:

- defining checkpoint and TensorBoard paths
- creating output directories
- building the Panda controller config
- building the base `CustomEnvironment`
- building the `StagedLiftReward`
- assembling the final `MultiModalLiftTrainEnv`

The trained model is currently overwritten to a single file:

- `checkpoints/ppo_multimodal_lift.zip`

`build_osc_pose_controller_config()` is especially important because it tries to set the Panda right arm to `OSC_POSE`, which makes the policy output behave more like end-effector pose delta control.

### `train/multimodal_env.py`

`MultiModalLiftTrainEnv` is the actual Gymnasium environment used during training.

Its responsibilities are central to the project:

- receiving the base `CustomEnvironment`
- converting raw robosuite observations into a multimodal Dict observation
- replacing the reward with a staged rewarder
- constraining policy actions to stabilize training
- maintaining episode-level logging fields in `info`, such as initial/current cube positions, initial/current left and right pad positions, and the reward stage index

This file contains the core training design of the project.

#### Action Constraint Logic

The policy is not allowed to freely control every dimension all the time. Instead, action usage is constrained by the current stage:

- the `move_xy` stage mainly controls horizontal motion
- the `move_z` stage mainly controls vertical descent
- the `close_gripper` stage mainly controls gripper closing
- the `lift` stage mainly controls upward lifting

In addition, it also:

- clamps the EEF target position to the tabletop workspace
- prevents the end effector from moving below the table surface
- keeps the end effector orientation close to the fixed reset orientation using orientation error feedback

This effectively writes multiple control priors into the training environment and reduces PPO exploration difficulty.

### `train/observations/`

This layer defines how multimodal observations are constructed.

#### `train/observations/vision_obs.py`

Defines the visual modality:

- take an image from the raw observation
- convert it to `float32`
- normalize it to `[0, 1]`
- convert it from `HWC` to `CHW`

The output is used as input to the CNN.

![1776405684206](image/README/1776405684206.png)

#### `train/observations/state_obs.py`

Defines the low-dimensional state modality, including:

- robot joint positions
- robot joint velocities

  ![1776405721737](image/README/1776405721737.png)
- cube world position
- a binary signal indicating whether the gripper is touching an external object
- a normalized signal indicating whether the gripper is close to fully open
- world coordinates of the two pad centers

  ![1776405714210](image/README/1776405714210.png)

The gripper opening information added here is not a simple binary switch but a continuous signal:

- `1.0` means the gripper is at the maximum-open state required by reset
- `0.0` means the gripper is far from maximum-open and can be treated as closer to closed

In the current version, the state modality only keeps grasp geometry, proprioceptive state, and gripper opening information. The stage encoding is no longer mixed into the state vector itself.

#### `train/observations/stage_obs.py`

Defines a virtual `stage` modality:

- a one-hot encoding of the current stage

This modality does not come from a physical sensor. It comes from the stage machine inside the training environment and explicitly tells the policy which subtask stage it is currently in.

#### `train/observations/dict_builder.py`

Builds a Gym Dict observation by combining the three modalities:

- `vision`
- `state`
- `stage`

It also infers `observation_space` automatically from a sample observation.

### `train/reward/`

This layer defines the task reward and the geometric helpers used by that reward.

#### `train/reward/stage_metrics.py`

This file contains helper functions for reward computation, including:

- quaternion to rotation matrix conversion
- vector normalization
- angle computation
- downward EEF error
- pad midpoint XY error
- whether the disk defined by the two pads as a diameter covers the cube
- whether the pad line is parallel to the table edge
- pad Z-height error
- the error between effective pad opening and cube edge length
- cube lift distance

These functions do not define the reward directly. They provide geometric quantities used by the reward.

#### `train/reward/staged_lift_reward.py`

Defines `StagedLiftReward`, the real reward core used during training.

It breaks the Lift task into four stages:

1. `move_xy`
   Align the midpoint of the two pads with the cube center in XY, while ensuring the disk formed by the pad line as a diameter covers the entire cube.
2. `move_z`
   Lower the two pads in Z until they are near the cube center height.
3. `close_gripper`
   Close the gripper and use cube contact together with the effective pad opening to determine whether the cube is actually grasped.
4. `lift`
   Keep the gripper closed and lift the cube while continuously verifying that the grasp remains valid.

Besides the stage reward, the training environment also applies a set of hard control constraints:

- keep the orientation facing downward
- prevent the pad centers from going below the tabletop
- keep the pad centers inside the tabletop range at all times
- force maximum gripper opening during the first two stages
- force gripper closure during the last two stages
- keep the line formed by the two pads parallel to the table edge through a fixed orientation prior

The advantages of this design are:

- PPO does not need to solve the entire long-horizon grasping task at once
- the difficult task is split into easier subtasks
- training becomes more stable and converges faster

### `train/network/`

This layer defines how the policy network processes multimodal input.

#### `train/network/multimodal_extractor.py`

Defines `MultiModalExtractor`, a custom SB3 feature extractor.

Its structure is:

- `vision` goes through a CNN
- `state` goes through an MLP
- `stage` goes through an MLP
- the three branches are concatenated and passed through a fusion MLP

The final fused feature vector is then sent to PPO's policy head and value head.

#### `train/network/policy_kwargs.py`

Defines PPO `policy_kwargs`, including:

- using `MultiModalExtractor`
- setting the feature dimension
- setting the MLP structure of the policy and value heads
- disabling SB3 image auto-normalization because the image has already been divided by 255 during observation construction

## 5. What the Top-Level Scripts Do

### `train.py`

Training entry point.

Its main responsibilities are:

- creating the training environment
- creating the PPO model
- injecting the custom multimodal feature extractor
- configuring logger and TensorBoard output
- running `learn()`
- overwriting the same checkpoint file at the end of each rollout

`RolloutOverwriteCallback` will, at the end of each rollout:

- overwrite `checkpoints/ppo_multimodal_lift.zip`
- print one geometry summary line for every finished episode in the rollout, including:
  - initial cube position
  - initial left and right pad positions
  - final cube position
  - final left and right pad positions
- print the step counts for each stage in that episode
- print the accumulated reward for each stage in that episode

So the current training script output is no longer centered on EEF debugging info. It is centered on cube/pad geometry trajectories and per-stage episode summaries.

### `run_models.py`

Model playback test script.

### `test_models.py`

Batch model evaluation script.

Its main responsibilities are:

- automatically finding a loadable model file
- creating a rendered training environment
- loading the PPO model
- running several episodes with a deterministic policy
- printing, for each episode:
  - initial cube position
  - initial left and right pad positions
  - final cube position
  - final left and right pad positions
  - step counts for each stage
  - accumulated reward for each stage

It is closer to an evaluation script than to a unit test.

### `run_env.py`

Environment and camera debugging script.

Its main responsibilities are:

- creating the base environment
- printing the available camera names in the environment
- selecting usable cameras and displaying multiple image streams
- repeatedly executing zero actions
- printing cube position, EEF position, and task success status

It is useful before training to verify that the environment, cameras, and object positions are all correct.

## 6. Training Data Flow

The training pipeline can be understood as the following chain:

1. `train.py` calls `make_train_env()`
2. `train/runtime.py` builds `CustomEnvironment` and `StagedLiftReward`
3. `train/multimodal_env.py` wraps the base environment as a Gymnasium training environment
4. At every reset / step, the raw robosuite observation is converted into:
   - `vision`
   - `state`
   - `stage`
5. `MultiModalExtractor` extracts and fuses features from the three modalities
6. PPO outputs an action
7. `MultiModalLiftTrainEnv` constrains the action based on the current stage
8. The base environment executes the action and returns the next state
9. `StagedLiftReward` computes the current-stage reward and success flag

In other words, the actual training logic of this project is not implemented in the low-level environment. It is implemented in the `train/` layer.
