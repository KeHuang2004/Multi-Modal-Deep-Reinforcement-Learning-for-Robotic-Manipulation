import argparse
import json
import logging
import multiprocessing as mp
import sys
import warnings
from pathlib import Path
from typing import Any, Dict


class _RobosuiteFilteredStream:
    def __init__(self, stream):
        self._stream = stream

    def write(self, data):
        text = str(data)
        filtered_lines: list[str] = []
        for line in text.splitlines(keepends=True):
            if "[robosuite WARNING]" in line or "[robosuite INFO" in line:
                continue
            filtered_lines.append(line)
        filtered = "".join(filtered_lines)
        if filtered:
            return self._stream.write(filtered)
        return len(text)

    def flush(self):
        return self._stream.flush()

    def isatty(self):
        return self._stream.isatty() if hasattr(self._stream, "isatty") else False


if not isinstance(sys.stdout, _RobosuiteFilteredStream):
    sys.stdout = _RobosuiteFilteredStream(sys.stdout)
if not isinstance(sys.stderr, _RobosuiteFilteredStream):
    sys.stderr = _RobosuiteFilteredStream(sys.stderr)

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from robosuite.controllers import load_composite_controller_config
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:   
    sys.path.insert(0, str(ROOT_DIR))

from env import CubeObject, PandaRobotObject, ResetEnvironment, TableObject
from train.network import LocateMultimodalFeatureExtractor, LocateStateFeatureExtractor
from train.observation import EyeInHandRGBDObservation, LocateStateObservation
from train.reward import (
    GraspingRewardConfig,
    LiftingRewardConfig,
    ReachingRewardConfig,
    TotalRewardPipeline,
    TotalRewardPipelineConfig,
    validate_reward_config,
)


class TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        text = str(data)
        filtered_lines: list[str] = []
        for line in text.splitlines(keepends=True):
            if "[robosuite WARNING]" in line or "[robosuite INFO" in line:
                continue
            filtered_lines.append(line)

        filtered = "".join(filtered_lines)
        if filtered:
            for stream in self.streams:
                stream.write(filtered)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def _suppress_robosuite_output() -> None:
    warnings.filterwarnings("ignore", category=UserWarning, module=r"robosuite(\\..*)?")
    warnings.filterwarnings("ignore", message=r".*robosuite.*")
    warnings.filterwarnings("ignore", message=r".*No private macro file found.*")
    warnings.filterwarnings("ignore", message=r".*Could not import robosuite_models.*")

    for logger_name in ("robosuite", "robosuite_logs"):
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.ERROR)
        logger.propagate = False

    try:
        from robosuite.utils.log_utils import ROBOSUITE_DEFAULT_LOGGER

        ROBOSUITE_DEFAULT_LOGGER.setLevel(logging.ERROR)
        ROBOSUITE_DEFAULT_LOGGER.propagate = False
    except Exception:
        pass


# Apply once at import time so subprocess workers inherit suppression as well.
_suppress_robosuite_output()


class V30LocateTrainingEnv(gym.Env):
    metadata = {"render_modes": ["human"]}
    REACH_Z_TARGET = 0.93

    def __init__(
        self,
        seed: int | None = None,
        horizon: int = 1000,
        max_episode_steps: int = 250,
        render: bool = False,
        terminate_on_success: bool = True,
        vision_enabled: bool = False,
        reward_config: Dict[str, Any] | None = None,
    ):
        super().__init__()

        # Re-apply inside each env instance for subprocess worker safety.
        _suppress_robosuite_output()

        self.max_episode_steps = int(max_episode_steps)
        self.render_enabled = bool(render)
        self.terminate_on_success = bool(terminate_on_success)
        self.vision_enabled = bool(vision_enabled)
        self.offscreen_enabled = bool(self.vision_enabled)

        self.base_env = ResetEnvironment(
            robot_obj=PandaRobotObject(),
            table_obj=TableObject(
                length=0.8,
                width=1.0,
                thickness=0.05,
                tabletop_center_world=(0.0, 0.0, 0.9),
            ),
            cube_obj=CubeObject(
                size=0.04,
                x_random_range=0.15,
                y_random_range=0.25,
                rgba=(1.0, 0.0, 0.0, 1.0),
                name="cube",
            ),
            controller_configs=self._build_osc_pose_controller_config(),
            has_renderer=self.render_enabled,
            has_offscreen_renderer=self.offscreen_enabled,
            use_camera_obs=self.vision_enabled,
            use_object_obs=True,
            render_camera="frontview",
            camera_names="robot0_eye_in_hand" if self.vision_enabled else "frontview",
            camera_heights=128,
            camera_widths=128,
            camera_depths=True if self.vision_enabled else False,
            control_freq=20,
            horizon=horizon,
            ignore_done=True,
            seed=seed,
        )

        low, high = self.base_env.action_spec
        self.action_space = spaces.Box(
            low=np.asarray(low, dtype=np.float32),
            high=np.asarray(high, dtype=np.float32),
            dtype=np.float32,
        )

        self.state_builder = LocateStateObservation()
        self.vision_builder = EyeInHandRGBDObservation(height=128, width=128)

        if self.vision_enabled:
            self.observation_space = spaces.Dict(
                {
                    "state": spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(self.state_builder.dim,),
                        dtype=np.float32,
                    ),
                    "vision": spaces.Box(
                        low=0.0,
                        high=1.0,
                        shape=(4, 128, 128),
                        dtype=np.float32,
                    ),
                }
            )
        else:
            self.observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.state_builder.dim,),
                dtype=np.float32,
            )

        self.reward_pipeline_cfg = self._build_reward_pipeline_config(reward_config or {})
        self.reward_fn = TotalRewardPipeline(self.reward_pipeline_cfg)
        self.reaching_cfg = self.reward_pipeline_cfg.reaching

        # Panda gripper command convention in this setup: -1 open, +1 close.
        self.gripper_open_cmd = -1.0
        self.gripper_close_cmd = 1.0

        self.prev_eef_pos = np.zeros(3, dtype=np.float64)
        self.episode_init_eef_pos = np.zeros(3, dtype=np.float64)
        self.episode_init_cube_pos = np.zeros(3, dtype=np.float64)
        self.episode_init_down_angle_deg = 0.0
        self.step_count = 0
        # reaching 阶段 action 锁定标志 [x, y, z]
        self.reaching_locked = [False, False, False]

    def _build_reward_pipeline_config(self, raw_cfg: Dict[str, Any]) -> TotalRewardPipelineConfig:
        reaching_cfg = ReachingRewardConfig(**dict(raw_cfg.get("reaching", {})))
        grasping_cfg = GraspingRewardConfig(**dict(raw_cfg.get("grasping", {})))
        lifting_cfg = LiftingRewardConfig(**dict(raw_cfg.get("lifting", {})))
        pipeline_cfg = dict(raw_cfg.get("pipeline", {}))

        return TotalRewardPipelineConfig(
            reaching=reaching_cfg,
            grasping=grasping_cfg,
            lifting=lifting_cfg,
            **pipeline_cfg,
        )

    def _get_stage(self) -> int:
        return int(getattr(self.reward_fn, "stage", TotalRewardPipeline.STAGE_REACHING))

    def _gripper_open_ratio(self) -> float:
        return float(self.state_builder._gripper_open_ratio(self.base_env))

    def _finger_cube_contacts(self) -> tuple[bool, bool]:
        model = self.base_env.sim.model
        data = self.base_env.sim.data

        cube_geom_ids = set()
        left_finger_geom_ids = set()
        right_finger_geom_ids = set()

        for geom_id in range(model.ngeom):
            geom_name = model.geom_id2name(geom_id)
            if not geom_name:
                continue
            if geom_name.startswith("cube_"):
                cube_geom_ids.add(int(geom_id))
            if "finger1" in geom_name:
                left_finger_geom_ids.add(int(geom_id))
            if "finger2" in geom_name:
                right_finger_geom_ids.add(int(geom_id))

        left_contact = False
        right_contact = False

        for contact_idx in range(int(data.ncon)):
            c = data.contact[contact_idx]
            geom1 = int(c.geom1)
            geom2 = int(c.geom2)

            if geom1 in cube_geom_ids:
                other = geom2
            elif geom2 in cube_geom_ids:
                other = geom1
            else:
                continue

            if other in left_finger_geom_ids:
                left_contact = True
            if other in right_finger_geom_ids:
                right_contact = True

            if left_contact and right_contact:
                break

        both = bool(left_contact and right_contact)
        single = bool((left_contact and not right_contact) or (right_contact and not left_contact))
        return both, single

    def _build_osc_pose_controller_config(self) -> Dict[str, Any]:
        controller_config = load_composite_controller_config(controller="BASIC")
        right = controller_config["body_parts"]["right"]

        # Keep only the Panda right-arm controller config to avoid unrelated part warnings.
        controller_config["body_parts"] = {"right": right}

        right["type"] = "OSC_POSE"
        right["input_max"] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        right["input_min"] = [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0]
        right["output_max"] = [0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
        right["output_min"] = [-0.01, -0.01, -0.01, -0.01, -0.01, -0.01]
        right["input_type"] = "delta"
        right["input_ref_frame"] = "base"
        right["impedance_mode"] = "fixed"

        return controller_config

    def _target_pos(self) -> np.ndarray:
        cube_pos = self.base_env.get_cube_pos()
        return np.array(
            [cube_pos[0], cube_pos[1], self.REACH_Z_TARGET],
            dtype=np.float64,
        )

    def reset(self, *, seed: int | None = None, options: Dict[str, Any] | None = None):
        if seed is not None:
            self.base_env.rng = np.random.default_rng(seed)

        _ = options
        reset_ret = self.base_env.reset()
        if isinstance(reset_ret, tuple):
            raw_obs = reset_ret[0]
        else:
            raw_obs = reset_ret

        self.step_count = 0
        self.prev_eef_pos = self.base_env.get_eef_pos().copy()
        cube_pos0 = self.base_env.get_cube_pos().copy()
        eef_rotmat0 = self.base_env.get_eef_rotation_matrix().copy()
        world_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        down_align0 = float(np.clip(float(np.dot(eef_rotmat0[:, 2], world_down)), -1.0, 1.0))
        self.episode_init_down_angle_deg = float(np.degrees(np.arccos(down_align0)))
        self.episode_init_eef_pos = self.prev_eef_pos.copy()
        self.episode_init_cube_pos = cube_pos0.copy()
        self.reward_fn.reset(cube_pos=cube_pos0)
        # reset 时解除锁定
        self.reaching_locked = [False, False, False]

        state_obs = self.state_builder.extract(
            env=self.base_env,
            target_pos=self._target_pos(),
            prev_eef_pos=self.prev_eef_pos,
        )
        if self.vision_enabled:
            obs = {
                "state": state_obs,
                "vision": self.vision_builder.extract(raw_obs),
            }
        else:
            obs = state_obs
        return obs, {}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        stage = self._get_stage()
        current_eef_pos = self.base_env.get_eef_pos().copy()
        if stage == TotalRewardPipeline.STAGE_REACHING and action.shape[0] >= 3:
            # Dynamic xy lock/unlock: lock axis when in tolerance, unlock when drifting out.
            xy_tol = float(getattr(self.reaching_cfg, "xy_success_tolerance", 0.01))
            target_pos = self._target_pos()
            self.reaching_locked[0] = bool(abs(current_eef_pos[0] - target_pos[0]) <= xy_tol)
            self.reaching_locked[1] = bool(abs(current_eef_pos[1] - target_pos[1]) <= xy_tol)
            self.reaching_locked[2] = False
            if self.reaching_locked[0]:
                action[0] = 0.0
            if self.reaching_locked[1]:
                action[1] = 0.0
        if stage == TotalRewardPipeline.STAGE_GRASPING:
            self.reaching_locked = [False, False, False]

        # Stage-based explicit commands:
        # - reaching: keep gripper open, let policy control xyz, and servo wrist +z toward world-down
        # - grasping: freeze xyz+rot to zero and close gripper
        # - lifting: drive xyz toward (0, 0, 1.4), keep rot zero, close gripper
        if stage == TotalRewardPipeline.STAGE_REACHING:
            if action.shape[0] >= 3:
                # Two-phase z descending:
                # - before xy ready: descend to z=1.0
                # - after  xy ready: descend to z_target (0.93)
                z_pre_align = 1.0
                z_max = float(self.REACH_Z_TARGET)
                xy_tol = float(getattr(self.reaching_cfg, "xy_success_tolerance", 0.01))
                target_pos = self._target_pos()
                xy_ready = bool(
                    abs(current_eef_pos[0] - target_pos[0]) <= xy_tol
                    and abs(current_eef_pos[1] - target_pos[1]) <= xy_tol
                )
                current_z = float(current_eef_pos[2])
                if (not xy_ready) and current_z > z_pre_align:
                    # OSC_POSE output range is +/-0.01 m, so action[2] = -0.8 => -0.008 m.
                    action[2] = -0.8
                elif xy_ready and current_z > z_max:
                    # Keep the same descent speed after xy is ready.
                    action[2] = -0.8
                else:
                    action[2] = 0.0
            if action.shape[0] >= 6:
                # Axis-angle style orientation servo: drive current tool z-axis to world-down.
                current_eef_rotmat = self.base_env.get_eef_rotation_matrix().copy()
                local_z_world = np.asarray(current_eef_rotmat[:, 2], dtype=np.float64)
                world_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
                rot_error = np.cross(local_z_world, world_down)
                rot_error_norm = float(np.linalg.norm(rot_error))
                down_align = float(np.clip(float(np.dot(local_z_world, world_down)), -1.0, 1.0))
                down_angle_rad = float(np.arctan2(rot_error_norm, down_align))

                if down_angle_rad < np.deg2rad(2.0):
                    action[3:6] = 0.0
                else:
                    rot_cmd = 2.5 * rot_error
                    action[3] = float(np.clip(rot_cmd[0], -1.0, 1.0))
                    action[4] = float(np.clip(rot_cmd[1], -1.0, 1.0))
                    action[5] = float(np.clip(rot_cmd[2], -1.0, 1.0))
            if action.shape[0] >= 7:
                action[6] = self.gripper_open_cmd

        elif stage == TotalRewardPipeline.STAGE_GRASPING:
            if action.shape[0] >= 6:
                action[0:6] = 0.0
            if action.shape[0] >= 7:
                action[6] = self.gripper_close_cmd

        elif stage == TotalRewardPipeline.STAGE_LIFTING:
            if action.shape[0] >= 6:
                action[3:6] = 0.0
            if action.shape[0] >= 3:
                # Keep nudging xy toward world origin, and always command z upward.
                action[0] = float(np.clip((0.0 - current_eef_pos[0]) / 0.01, -1.0, 1.0))
                action[1] = float(np.clip((0.0 - current_eef_pos[1]) / 0.01, -1.0, 1.0))
                action[2] = 1.0
            if action.shape[0] >= 7:
                action[6] = self.gripper_close_cmd

        action = np.clip(action, self.action_space.low, self.action_space.high)

        step_ret = self.base_env.step(action)
        if len(step_ret) == 4:
            raw_obs, _, done, info = step_ret
            terminated = bool(done)
            truncated = False
        else:
            raw_obs, _, terminated, truncated, info = step_ret
            terminated = bool(terminated)
            truncated = bool(truncated)

        eef_pos = self.base_env.get_eef_pos().copy()
        eef_rotmat = self.base_env.get_eef_rotation_matrix().copy()
        cube_pos = self.base_env.get_cube_pos().copy()
        gripper_open_ratio = self._gripper_open_ratio()
        both_finger_contact, single_finger_contact = self._finger_cube_contacts()

        reward, reward_info = self.reward_fn.evaluate(
            eef_pos=eef_pos,
            cube_pos=cube_pos,
            eef_rotmat=eef_rotmat,
            gripper_open_ratio=gripper_open_ratio,
            both_fingers_contact_cube=both_finger_contact,
            single_finger_contact_cube=single_finger_contact,
        )

        self.step_count += 1
        success = bool(reward_info.get("is_success", self.reward_fn.last_is_success))
        if self.terminate_on_success and success:
            terminated = True

        if self.step_count >= self.max_episode_steps:
            truncated = True

        target_pos = self._target_pos()
        state_obs = self.state_builder.extract(
            env=self.base_env,
            target_pos=target_pos,
            prev_eef_pos=self.prev_eef_pos,
        )
        if self.vision_enabled:
            obs = {
                "state": state_obs,
                "vision": self.vision_builder.extract(raw_obs),
            }
        else:
            obs = state_obs
        self.prev_eef_pos = eef_pos.copy()

        world_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        down_align = float(np.clip(float(np.dot(eef_rotmat[:, 2], world_down)), -1.0, 1.0))
        down_angle_deg = float(np.degrees(np.arccos(down_align)))

        out_info = dict(reward_info)
        out_info.update(
            {
                "eef_pos": eef_pos.copy(),
                "cube_pos": cube_pos.copy(),
                "target_pos": target_pos.copy(),
                "down_angle_deg": float(down_angle_deg),
                "init_eef_pos": self.episode_init_eef_pos.copy(),
                "init_cube_pos": self.episode_init_cube_pos.copy(),
                "init_down_angle_deg": float(self.episode_init_down_angle_deg),
                "step_count": int(self.step_count),
            }
        )

        _ = info
        _ = gripper_open_ratio
        _ = both_finger_contact
        _ = single_finger_contact

        return obs, float(reward), bool(terminated), bool(truncated), out_info

    def render(self):
        if self.render_enabled:
            self.base_env.render()

    def close(self):
        self.base_env.close()


class TrainProgressCallback(BaseCallback):
    def __init__(
        self,
        total_timesteps: int,
        checkpoint_path: Path | None = None,
    ):
        super().__init__()
        self.total_timesteps = int(total_timesteps)
        self.checkpoint_path = checkpoint_path
        self.episode_idx = 0
        self.n_envs = 1
        self.per_env_state: list[Dict[str, Any]] = []
        self.progress_bar = None
        self.last_timesteps = 0

    def _new_ep_state(self) -> Dict[str, Any]:
        return {
            "ret": 0.0,
            "steps": 0,
            "init_info": {},
            "last_info": {},
        }

    @staticmethod
    def _to_vec3(value: Any) -> str:
        if value is None:
            return "[nan, nan, nan]"
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size < 3:
            return "[nan, nan, nan]"
        return f"[{arr[0]:+.3f}, {arr[1]:+.3f}, {arr[2]:+.3f}]"

    @staticmethod
    def _vec3(value: Any) -> np.ndarray:
        if value is None:
            return np.array([np.nan, np.nan, np.nan], dtype=np.float64)
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if arr.size < 3:
            return np.array([np.nan, np.nan, np.nan], dtype=np.float64)
        return arr[:3].copy()

    @staticmethod
    def _f(info: Dict[str, Any], key: str, default: float = float("nan")) -> float:
        return float(info.get(key, default))

    @staticmethod
    def _fmt_reward(v: float) -> str:
        if not np.isfinite(v):
            return "NA"
        return f"{v:.3f}"

    @staticmethod
    def _print_table(headers: list[str], rows: list[list[str]]) -> None:
        widths = [len(h) for h in headers]
        for row in rows:
            for i, cell in enumerate(row):
                widths[i] = max(widths[i], len(cell))

        sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        print(sep, flush=True)
        print("| " + " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers))) + " |", flush=True)
        print(sep, flush=True)
        for row in rows:
            print("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |", flush=True)
        print(sep, flush=True)

    def _print_episode_summary(self, env_idx: int, ep_state: Dict[str, Any]) -> None:
        self.episode_idx += 1
        info = ep_state.get("last_info", {})

        rr = self._f(info, "reward_reaching", float("nan"))
        rx = self._f(info, "reward_reaching_x", float("nan"))
        ry = self._f(info, "reward_reaching_y", float("nan"))
        rg = self._f(info, "reward_grasping", float("nan"))
        rl = self._f(info, "reward_lifting", float("nan"))
        rt = self._f(info, "total_reward", 0.0)

        stage_name = str(info.get("pipeline_stage_name", "unknown"))
        success = bool(info.get("is_success", False))
        init_eef_pos = self._to_vec3(info.get("init_eef_pos"))
        final_eef_pos = self._to_vec3(info.get("eef_pos"))
        init_cube_pos = self._to_vec3(info.get("init_cube_pos"))
        final_cube_pos = self._to_vec3(info.get("cube_pos"))
        init_down_deg = self._f(info, "init_down_angle_deg", float("nan"))
        down_deg = self._f(info, "down_angle_deg", float("nan"))

        print("", flush=True)
        print(
            f"[EPISODE] env {env_idx:02d} | ep {self.episode_idx:05d} | gstep {self.num_timesteps} | "
            f"stage {stage_name} | success {success} | return {ep_state['ret']:.3f} | final_reward {rt:.3f}",
            flush=True,
        )
        print("[REWARD]", flush=True)
        self._print_table(
            headers=[
                "reach_x",
                "reach_y",
                "reach",
                "grasp",
                "lift",
                "total",
            ],
            rows=[
                [
                    self._fmt_reward(rx),
                    self._fmt_reward(ry),
                    self._fmt_reward(rr),
                    self._fmt_reward(rg),
                    self._fmt_reward(rl),
                    f"{rt:.3f}",
                ]
            ],
        )
        print("[POSE]", flush=True)
        self._print_table(
            headers=["metric", "initial", "final"],
            rows=[
                ["eef", init_eef_pos, final_eef_pos],
                ["cube", init_cube_pos, final_cube_pos],
                ["down_angle_deg", f"{init_down_deg:.3f}", f"{down_deg:.3f}"],
            ],
        )
        print("", flush=True)

    def _on_training_start(self) -> None:
        self.n_envs = int(getattr(self.training_env, "num_envs", 1))
        self.per_env_state = [self._new_ep_state() for _ in range(self.n_envs)]
        print("[train_OSC_POSE] training started", flush=True)
        if tqdm is None:
            print("[warn] tqdm not available, progress bar disabled. Install tqdm for live progress.", flush=True)
        else:
            # Write to real terminal stream so progress bar remains visible
            # even when stdout is wrapped by TeeStream for file logging.
            self.progress_bar = tqdm(
                total=self.total_timesteps,
                desc="training",
                unit="step",
                dynamic_ncols=True,
                leave=True,
                file=sys.__stdout__,
            )
        self.last_timesteps = 0

    def _on_step(self) -> bool:
        if self.progress_bar is not None:
            delta = int(self.num_timesteps) - int(self.last_timesteps)
            if delta > 0:
                self.progress_bar.update(delta)
                self.last_timesteps = int(self.num_timesteps)

        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        rewards = self.locals.get("rewards", [])

        for idx in range(min(len(infos), len(dones), len(self.per_env_state))):
            ep = self.per_env_state[idx]
            ep["ret"] += float(rewards[idx]) if idx < len(rewards) else 0.0
            ep["steps"] = int(ep["steps"]) + 1
            ep["last_info"] = dict(infos[idx]) if isinstance(infos[idx], dict) else {}

            if bool(dones[idx]):
                self._print_episode_summary(env_idx=idx, ep_state=ep)
                self.per_env_state[idx] = self._new_ep_state()

        return True

    def _on_rollout_end(self) -> None:
        if self.checkpoint_path is not None:
            self.model.save(str(self.checkpoint_path))

    def _on_training_end(self) -> None:
        if self.progress_bar is not None:
            remaining = self.total_timesteps - int(self.last_timesteps)
            if remaining > 0:
                self.progress_bar.update(remaining)
            self.progress_bar.close()


def parse_args():
    def _str2bool(v):
        if isinstance(v, bool):
            return v
        s = str(v).strip().lower()
        if s in {"1", "true", "t", "yes", "y", "on"}:
            return True
        if s in {"0", "false", "f", "no", "n", "off"}:
            return False
        raise argparse.ArgumentTypeError(f"Invalid boolean value: {v}")

    parser = argparse.ArgumentParser(description="Train PPO OSC_POSE policy with staged reaching-grasping-lifting reward.")
    parser.add_argument("-vision", "--vision", type=_str2bool, nargs="?", const=True, default=False)
    parser.add_argument(
        "--ppo-config",
        type=str,
        default=None,
        help="Path to PPO config JSON file (default: train/PPO_config)",
    )
    parser.add_argument(
        "--models-config",
        type=str,
        default=None,
        help="Path to models save config JSON file (default: train/models_save_config)",
    )
    parser.add_argument(
        "--reward-config",
        type=str,
        default=None,
        help="Path to reward config JSON file (default: train/reward_config)",
    )
    return parser.parse_args()


def _resolve_config_path(path_str: str | None, default_path: Path) -> Path:
    if path_str is None or str(path_str).strip() == "":
        return default_path
    p = Path(str(path_str).strip())
    if not p.is_absolute():
        p = (ROOT_DIR / p).resolve()
    return p


def load_reward_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(
            f"Reward config file not found: {config_path}. "
            "Please create train/reward_config."
        )

    raw = config_path.read_text(encoding="utf-8")
    cfg = json.loads(raw)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid reward config format in {config_path}: root must be an object.")
    return validate_reward_config(cfg)


def load_ppo_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(
            f"PPO config file not found: {config_path}. "
            "Please create train/PPO_config."
        )

    raw = config_path.read_text(encoding="utf-8")
    cfg = json.loads(raw)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid PPO config format in {config_path}: root must be an object.")

    required_keys = {
        "seed",
        "num_envs",
        "rollout_steps",
        "episode_steps",
        "total_timesteps",
        "batch_size",
        "learning_rate",
        "n_epochs",
        "gamma",
        "gae_lambda",
        "ent_coef",
        "vf_coef",
        "max_grad_norm",
        "clip_range",
        "target_kl",
    }
    missing = sorted(k for k in required_keys if k not in cfg)
    if missing:
        raise ValueError(f"Missing keys in {config_path}: {', '.join(missing)}")

    return cfg


def _resolve_vec_env_backend(cfg: Dict[str, Any]) -> tuple[type, Dict[str, Any], str, str]:
    backend = str(cfg.get("vec_env_type", "subproc")).strip().lower()
    requested_method = str(cfg.get("subproc_start_method", "forkserver")).strip().lower()

    if backend in {"dummy", "dummyvecenv"}:
        return DummyVecEnv, {}, "dummy", "n/a"

    if backend not in {"subproc", "subprocvecenv"}:
        print(f"[warn] unknown vec_env_type={backend}, fallback to subproc.")
        backend = "subproc"

    available_methods = [m.lower() for m in mp.get_all_start_methods()]
    selected_method = None

    if requested_method == "auto":
        for candidate in ("forkserver", "fork", "spawn"):
            if candidate in available_methods:
                selected_method = candidate
                break
    elif requested_method in available_methods:
        selected_method = requested_method
    else:
        print(
            f"[warn] subproc_start_method={requested_method} unavailable on this platform, "
            f"available={available_methods}."
        )
        for candidate in ("forkserver", "fork", "spawn"):
            if candidate in available_methods:
                selected_method = candidate
                break

    if selected_method is None:
        print("[warn] no multiprocessing start method available, fallback to DummyVecEnv.")
        return DummyVecEnv, {}, "dummy(fallback)", "n/a"

    return SubprocVecEnv, {"start_method": selected_method}, "subproc", selected_method


def load_models_save_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(
            f"Models save config file not found: {config_path}. "
            "Please create train/models_save_config."
        )

    raw = config_path.read_text(encoding="utf-8")
    cfg = json.loads(raw)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid models save config format in {config_path}: root must be an object.")

    for k in ("model_name", "save_interrupted", "save_checkpoints"):
        if k not in cfg:
            raise ValueError(f"Missing keys in {config_path}: {k}")

    if "model_save_path" not in cfg:
        cfg["model_save_path"] = str(ROOT_DIR)

    return cfg


def main():
    _suppress_robosuite_output()
    args = parse_args()

    ppo_config_path = _resolve_config_path(args.ppo_config, ROOT_DIR / "train" / "PPO_config")
    models_config_path = _resolve_config_path(args.models_config, ROOT_DIR / "train" / "models_save_config")
    reward_config_path = _resolve_config_path(args.reward_config, ROOT_DIR / "train" / "reward_config")
    cfg = load_ppo_config(ppo_config_path)
    model_cfg = load_models_save_config(models_config_path)
    reward_cfg = load_reward_config(reward_config_path)

    model_name = str(model_cfg["model_name"]).strip()
    if not model_name:
        raise ValueError("models_save_config.model_name cannot be empty.")

    model_save_path = Path(str(model_cfg.get("model_save_path", ROOT_DIR)))
    if not model_save_path.is_absolute():
        model_save_path = (ROOT_DIR / model_save_path).resolve()
    model_save_path.mkdir(parents=True, exist_ok=True)

    # All outputs are organized under one experiment folder: <model_save_path>/<model_name>/
    run_dir = model_save_path / model_name
    run_dir.mkdir(parents=True, exist_ok=True)

    final_path = run_dir / model_name
    interrupted_path = run_dir / f"{model_name}_interrupted"
    checkpoint_path = run_dir / f"{model_name}_checkpoint_latest"

    script_stem = Path(__file__).stem
    tb_dir = run_dir / "tensorboard"
    tb_dir.mkdir(parents=True, exist_ok=True)
    terminal_log_path = run_dir / "terminal.log"

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    terminal_log_file = terminal_log_path.open("w", encoding="utf-8")
    sys.stdout = TeeStream(original_stdout, terminal_log_file)
    sys.stderr = TeeStream(original_stderr, terminal_log_file)

    vec_env = None
    try:
        def _print_kv_table(title: str, rows: list[tuple[str, str]]) -> None:
            key_w = max(len("key"), *(len(k) for k, _ in rows))
            val_w = max(len("value"), *(len(v) for _, v in rows))
            sep = "+" + "-" * (key_w + 2) + "+" + "-" * (val_w + 2) + "+"
            print(title, flush=True)
            print(sep, flush=True)
            print(f"| {'key'.ljust(key_w)} | {'value'.ljust(val_w)} |", flush=True)
            print(sep, flush=True)
            for k, v in rows:
                print(f"| {k.ljust(key_w)} | {v.ljust(val_w)} |", flush=True)
            print(sep, flush=True)

        rollout_batch = int(cfg["num_envs"]) * int(cfg["rollout_steps"])
        batch_size = int(cfg["batch_size"])
        if batch_size > rollout_batch:
            print(
                f"[warn] batch_size={batch_size} > rollout_batch={rollout_batch}, "
                f"auto set batch_size={rollout_batch}."
            )
            batch_size = rollout_batch

        vec_env_cls, vec_env_kwargs, _, _ = _resolve_vec_env_backend(cfg)

        _print_kv_table(
            "[RUN]",
            [
                ("run_dir", str(run_dir)),
                ("tensorboard", str(tb_dir)),
                ("total_timesteps", str(cfg["total_timesteps"])),
            ],
        )
        _print_kv_table(
            "[PPO_CONFIG]",
            [
                ("seed", str(cfg["seed"])),
                ("num_envs", str(cfg["num_envs"])),
                ("n_steps", str(cfg["rollout_steps"])),
                ("episode_steps", str(cfg["episode_steps"])),
                ("batch_size", str(batch_size)),
                ("learning_rate", str(cfg["learning_rate"])),
                ("n_epochs", str(cfg["n_epochs"])),
                ("gamma", str(cfg["gamma"])),
                ("gae_lambda", str(cfg["gae_lambda"])),
                ("clip_range", str(cfg["clip_range"])),
                ("ent_coef", str(cfg["ent_coef"])),
                ("vf_coef", str(cfg["vf_coef"])),
                ("max_grad_norm", str(cfg["max_grad_norm"])),
                ("target_kl", str(cfg["target_kl"])),
            ],
        )
        _print_kv_table(
            "[MODEL]",
            [
                ("name", model_name),
                ("final", f"{final_path}.zip"),
                ("checkpoint", f"{checkpoint_path}.zip"),
                ("save_checkpoints", str(bool(model_cfg["save_checkpoints"]))),
            ],
        )

        vec_env = make_vec_env(
            V30LocateTrainingEnv,
            n_envs=int(cfg["num_envs"]),
            seed=int(cfg["seed"]),
            vec_env_cls=vec_env_cls,
            vec_env_kwargs=vec_env_kwargs,
            env_kwargs={
                "horizon": max(int(cfg["episode_steps"]), int(cfg["rollout_steps"])) + 50,
                "max_episode_steps": int(cfg["episode_steps"]),
                "render": False,
                "terminate_on_success": True,
                "vision_enabled": bool(args.vision),
                "reward_config": reward_cfg,
            },
        )

        if args.vision:
            policy_name = "MultiInputPolicy"
            policy_kwargs = {
                "features_extractor_class": LocateMultimodalFeatureExtractor,
                "features_extractor_kwargs": {
                    "state_dim": 128,
                    "vision_dim": 256,
                    "fused_dim": 256,
                },
            }
        else:
            policy_name = "MlpPolicy"
            policy_kwargs = {
                "features_extractor_class": LocateStateFeatureExtractor,
                "features_extractor_kwargs": {
                    "features_dim": 128,
                },
            }

        model = PPO(
            policy=policy_name,
            env=vec_env,
            policy_kwargs=policy_kwargs,
            learning_rate=float(cfg["learning_rate"]),
            n_steps=int(cfg["rollout_steps"]),
            batch_size=batch_size,
            n_epochs=int(cfg["n_epochs"]),
            gamma=float(cfg["gamma"]),
            gae_lambda=float(cfg["gae_lambda"]),
            clip_range=float(cfg["clip_range"]),
            ent_coef=float(cfg["ent_coef"]),
            vf_coef=float(cfg["vf_coef"]),
            max_grad_norm=float(cfg["max_grad_norm"]),
            target_kl=float(cfg["target_kl"]),
            tensorboard_log=str(tb_dir),
            verbose=1,
            seed=int(cfg["seed"]),
            device="auto",
        )

        callback = TrainProgressCallback(
            total_timesteps=int(cfg["total_timesteps"]),
            checkpoint_path=checkpoint_path if bool(model_cfg["save_checkpoints"]) else None,
        )

        try:
            model.learn(
                total_timesteps=int(cfg["total_timesteps"]),
                callback=callback,
                progress_bar=False,
                tb_log_name=script_stem,
            )
            model.save(str(final_path))
            print(f"[train_OSC_POSE] done, saved: {final_path}.zip", flush=True)
        except KeyboardInterrupt:
            if bool(model_cfg["save_interrupted"]):
                model.save(str(interrupted_path))
                print(f"[train_OSC_POSE] interrupted, saved: {interrupted_path}.zip", flush=True)
            else:
                print("[train_OSC_POSE] interrupted, model saving is disabled by config.", flush=True)
    finally:
        if vec_env is not None:
            vec_env.close()
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        terminal_log_file.close()


if __name__ == "__main__":
    main()
