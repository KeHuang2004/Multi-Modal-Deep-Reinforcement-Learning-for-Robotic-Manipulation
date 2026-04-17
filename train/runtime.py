from pathlib import Path

from robosuite.controllers import load_composite_controller_config

from env import PandaObject, TableObject, CubeObject, LiftTask, CustomEnvironment
from train.multimodal_env import MultiModalLiftTrainEnv
from train.reward import StagedLiftReward
from train.reward.staged_lift_reward import RewardConfig


ROOT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
TENSORBOARD_DIR = ROOT_DIR / "tensorboard_logs"
MODEL_STEM = CHECKPOINT_DIR / "ppo_multimodal_lift"
TARGET_LIFT_HEIGHT = 0.1


def ensure_runtime_dirs():
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    TENSORBOARD_DIR.mkdir(parents=True, exist_ok=True)


def build_osc_pose_controller_config():
    """
    Start from the BASIC composite config and try to switch the right arm to OSC_POSE.
    """
    cfg = load_composite_controller_config(controller="BASIC")

    removable_parts = {"left", "torso", "head", "base", "legs"}

    def prune_unused_parts(node):
        if not isinstance(node, dict):
            return
        for key in list(node.keys()):
            if key in removable_parts:
                node.pop(key, None)
                continue
            prune_unused_parts(node[key])

    prune_unused_parts(cfg)

    try:
        right = cfg["body_parts"]["arms"]["right"]
        right["type"] = "OSC_POSE"
        right["input_max"] = 1
        right["input_min"] = -1
        right["output_max"] = [0.03, 0.03, 0.03, 0.20, 0.20, 0.20]
        right["output_min"] = [-0.03, -0.03, -0.03, -0.20, -0.20, -0.20]
        right["kp"] = 150
        right["damping_ratio"] = 1
        right["control_delta"] = True
        right["input_type"] = "delta"
        right["input_ref_frame"] = "world"
        right["interpolation"] = None
        right["ramp_ratio"] = 0.2
    except Exception:
        pass

    return cfg


def make_base_env(
    *,
    has_renderer=False,
    has_offscreen_renderer=True,
    camera_name="robot0_eye_in_hand",
    camera_height=128,
    camera_width=128,
    render_camera="frontview",
    horizon=300,
):
    controller_config = build_osc_pose_controller_config()

    panda = PandaObject(
        controller_configs=controller_config,
        use_camera_obs=True,
        use_object_obs=True,
        camera_names=camera_name,
        camera_heights=camera_height,
        camera_widths=camera_width,
        camera_depths=False,
        render_camera=render_camera,
        control_freq=20,
        horizon=horizon,
        eef_target_height_above_table=0.4,
        eef_xy_workspace_margin=0.05,
        max_init_attempts=100,
    )

    table = TableObject(
        length=1.0,
        width=1.0,
        thickness=0.05,
        tabletop_center_world=(0.0, 0.0, 0.9),
    )

    cube = CubeObject(
        size=0.04,
        rgba=(1.0, 0.0, 0.0, 1.0),
        name="cube",
    )

    task = LiftTask(
        name="lift",
        target_lift_height=TARGET_LIFT_HEIGHT,
    )

    return CustomEnvironment(
        panda_obj=panda,
        table_obj=table,
        cube_obj=cube,
        task_obj=task,
        has_renderer=has_renderer,
        has_offscreen_renderer=has_offscreen_renderer,
    )


def make_rewarder():
    reward_cfg = RewardConfig(
        cube_size=0.04,
        target_lift_height=TARGET_LIFT_HEIGHT,
        cube_center_xy=(0.0, 0.0),
        xy_tolerance=0.01,
        z_tolerance=0.01,
        gap_tolerance=0.005,
        parallel_tolerance_deg=5.0,
        move_xy_position_scale=4.0,
        move_xy_progress_scale=20.0,
        move_xy_regress_scale=12.0,
        move_xy_disk_scale=1.5,
        move_xy_disk_progress_scale=8.0,
        move_xy_parallel_scale=0.25,
        move_xy_step_penalty_scale=0.2,
        move_xy_bonus_scale=25.0,
        move_z_position_scale=1.0,
        move_z_xy_hold_scale=1.0,
        move_z_parallel_scale=1.0,
        move_z_bonus_scale=1.0,
        quat_format="xyzw",
        tool_down_axis_local=(0.0, 0.0, -1.0),
    )
    return StagedLiftReward(config=reward_cfg)


def make_train_env(
    *,
    has_renderer=False,
    has_offscreen_renderer=True,
    image_key="robot0_eye_in_hand_image",
    camera_name="robot0_eye_in_hand",
    camera_height=128,
    camera_width=128,
    render_camera="frontview",
    horizon=300,
):
    base_env = make_base_env(
        has_renderer=has_renderer,
        has_offscreen_renderer=has_offscreen_renderer,
        camera_name=camera_name,
        camera_height=camera_height,
        camera_width=camera_width,
        render_camera=render_camera,
        horizon=horizon,
    )

    rewarder = make_rewarder()

    return MultiModalLiftTrainEnv(
        base_env=base_env,
        rewarder=rewarder,
        image_key=image_key,
    )


def resolve_model_load_path():
    model_zip = MODEL_STEM.with_suffix(".zip")
    nested_model_zip = ROOT_DIR / "ppo_multimodal_lift" / "checkpoints" / "ppo_multimodal_lift.zip"
    legacy_latest_zip = CHECKPOINT_DIR / "ppo_multimodal_lift_latest.zip"
    legacy_final_zip = ROOT_DIR / "ppo_multimodal_lift_final.zip"

    if nested_model_zip.exists():
        return nested_model_zip
    if model_zip.exists():
        return model_zip
    if legacy_latest_zip.exists():
        return legacy_latest_zip
    if legacy_final_zip.exists():
        return legacy_final_zip

    raise FileNotFoundError(
        "No trained model found. Expected one of: "
        f"{nested_model_zip}, {model_zip}, {legacy_latest_zip}, or {legacy_final_zip}"
    )