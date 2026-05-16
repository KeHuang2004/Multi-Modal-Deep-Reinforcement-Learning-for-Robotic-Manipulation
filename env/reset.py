from typing import Any, Dict, Optional

import numpy as np

from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.placement_samplers import UniformRandomSampler

from env.objects import CubeObject, PandaRobotObject, TableObject


class ResetEnvironment(ManipulationEnv):
    """
    Base reset environment for v30.

    This class owns only the scene objects and reset state:
        - table geometry
        - cube geometry and random reset placement
        - Panda fixed init_qpos

    Controller selection and training observation design are intentionally kept
    outside this env package.
    """

    def __init__(
        self,
        robot_obj: Optional[PandaRobotObject] = None,
        table_obj: Optional[TableObject] = None,
        cube_obj: Optional[CubeObject] = None,
        controller_configs: Optional[Dict[str, Any]] = None,
        has_renderer: bool = True,
        has_offscreen_renderer: bool = False,
        render_collision_mesh: bool = False,
        render_visual_mesh: bool = True,
        use_camera_obs: bool = False,
        use_object_obs: bool = True,
        camera_names: Any = "frontview",
        camera_heights: Any = 256,
        camera_widths: Any = 256,
        camera_depths: Any = False,
        render_camera: str = "frontview",
        control_freq: int = 20,
        horizon: int = 1000,
        ignore_done: bool = True,
        hard_reset: bool = True,
        seed: Optional[int] = None,
    ):
        self.robot_obj = robot_obj if robot_obj is not None else PandaRobotObject()
        self.table_obj = table_obj if table_obj is not None else TableObject()
        self.cube_obj = cube_obj if cube_obj is not None else CubeObject()
        self.rng = np.random.default_rng(seed)

        self._last_reset_success = False
        self._last_cube_initial_pos = None

        self.placement_initializer = UniformRandomSampler(
            name="V30CubeResetSampler",
            mujoco_objects=[],
            x_range=[0.0, 0.0],
            y_range=[0.0, 0.0],
            rotation=[0.0, 0.0],
            rotation_axis="z",
            ensure_object_boundary_in_range=False,
            ensure_valid_placement=False,
            reference_pos=self.table_obj.table_offset,
            z_offset=self.cube_obj.half_size,
        )

        super().__init__(
            robots=self.robot_obj.robot_name,
            env_configuration="default",
            controller_configs=controller_configs,
            base_types="default",
            gripper_types=self.robot_obj.gripper_type,
            initialization_noise=self.robot_obj.initialization_noise,
            use_camera_obs=use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            render_camera=render_camera,
            render_collision_mesh=render_collision_mesh,
            render_visual_mesh=render_visual_mesh,
            render_gpu_device_id=-1,
            control_freq=control_freq,
            horizon=horizon,
            ignore_done=ignore_done,
            hard_reset=hard_reset,
            camera_names=camera_names,
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            camera_depths=camera_depths,
            camera_segmentations=None,
        )

        self.use_object_obs = use_object_obs

    def _load_model(self):
        super()._load_model()

        xpos = self.robots[0].robot_model.base_xpos_offset["table"](
            self.table_obj.table_full_size[0]
        )
        self.robots[0].robot_model.set_base_xpos(xpos)
        self._override_robot_init_qpos()

        mujoco_arena = self.table_obj.build_arena()
        mujoco_arena.set_origin([0, 0, 0])

        self.cube = self.cube_obj.build_object()

        self.placement_initializer.reset()
        self.placement_initializer.add_objects(self.cube)

        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self.cube,
        )

    def _setup_references(self):
        super()._setup_references()
        self.cube_body_id = self.sim.model.body_name2id(self.cube.root_body)

    def _reset_internal(self):
        super()._reset_internal()

        self._set_cube_pose_random_xy()
        self._validate_reset_pose()
        self._last_cube_initial_pos = self.get_cube_pos().copy()

    def _override_robot_init_qpos(self):
        fixed_qpos = self.robot_obj.init_qpos_array
        robot = self.robots[0]
        if fixed_qpos.shape != np.array(robot.init_qpos, dtype=np.float64).shape:
            raise ValueError(
                "Panda init_qpos must match robosuite Panda init_qpos shape. "
                f"Got {fixed_qpos.shape}, expected {np.array(robot.init_qpos).shape}."
            )
        robot.init_qpos = fixed_qpos.copy()

    def _set_cube_pose_random_xy(self):
        cube_pos = self.cube_obj.sample_center_position(
            table_center_xy=self.table_obj.table_offset[:2],
            table_top_z=self.table_obj.table_offset[2],
            rng=self.rng,
        )
        cube_qpos = np.concatenate([cube_pos, self.cube_obj.fixed_quat()])

        self.sim.data.set_joint_qpos(self.cube.joints[0], cube_qpos)
        self.sim.forward()

    def _validate_reset_pose(self):
        target_pos = np.array(self.robot_obj.reset_eef_pos, dtype=np.float64)
        eef_pos = self.get_eef_pos()
        is_down, alignment, angle_deg = self.get_gripper_down_metrics(
            threshold=float(np.cos(np.deg2rad(self.robot_obj.down_axis_tolerance_deg)))
        )
        pos_error = float(np.linalg.norm(eef_pos - target_pos))

        self._last_reset_success = bool(
            is_down and pos_error <= self.robot_obj.reset_position_tolerance
        )

        if self.robot_obj.strict_reset and not self._last_reset_success:
            raise RuntimeError(
                "v30 reset pose validation failed: "
                f"eef={eef_pos}, target={target_pos}, pos_error={pos_error:.12f}, "
                f"down_alignment={alignment:.12f}, angle_deg={angle_deg:.12f}."
            )

    def _get_eef_site_id(self):
        robot = self.robots[0]
        if hasattr(robot, "eef_site_id"):
            site_id = robot.eef_site_id
            if isinstance(site_id, dict):
                site_id = next(iter(site_id.values()))
            return int(site_id)
        return None

    def reward(self, action=None):
        return 0.0

    def check_task_success(self):
        return bool(self._last_reset_success)

    def get_cube_pos(self):
        return self.sim.data.body_xpos[self.cube_body_id].copy()

    def get_eef_pos(self):
        site_id = self._get_eef_site_id()
        if site_id is None:
            raise RuntimeError("Could not resolve Panda EEF site id.")
        return self.sim.data.site_xpos[int(site_id)].copy()

    def get_eef_rotation_matrix(self):
        site_id = self._get_eef_site_id()
        if site_id is None:
            raise RuntimeError("Could not resolve Panda EEF site id.")
        return self.sim.data.site_xmat[int(site_id)].reshape(3, 3).copy()

    def get_gripper_pad_line(self):
        model = self.sim.model
        data = self.sim.data
        left_pad = None
        right_pad = None

        for geom_id in range(model.ngeom):
            geom_name = model.geom_id2name(geom_id)
            if geom_name is None:
                continue
            if geom_name.endswith("finger1_pad_collision"):
                left_pad = data.geom_xpos[geom_id].copy()
            elif geom_name.endswith("finger2_pad_collision"):
                right_pad = data.geom_xpos[geom_id].copy()

        if left_pad is None or right_pad is None:
            return {
                "left_pad": left_pad,
                "right_pad": right_pad,
                "line": None,
                "line_xy_unit": None,
            }

        line = right_pad - left_pad
        xy_norm = np.linalg.norm(line[:2])
        line_xy_unit = None
        if xy_norm > 1e-12:
            line_xy_unit = line[:2] / xy_norm

        return {
            "left_pad": left_pad,
            "right_pad": right_pad,
            "line": line,
            "line_xy_unit": line_xy_unit,
        }

    def get_gripper_down_metrics(self, threshold: float = 0.95):
        R = self.get_eef_rotation_matrix()
        gripper_axis = R[:, 2]
        world_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)

        alignment = float(np.dot(gripper_axis, world_down))
        alignment = float(np.clip(alignment, -1.0, 1.0))
        angle_deg = float(np.degrees(np.arccos(alignment)))
        is_down = bool(alignment >= threshold)

        return is_down, alignment, angle_deg

    def get_debug_info(self):
        eef_pos = self.get_eef_pos()
        cube_pos = self.get_cube_pos()
        R = self.get_eef_rotation_matrix()
        pad_line = self.get_gripper_pad_line()
        target_eef_pos = np.array(self.robot_obj.reset_eef_pos, dtype=np.float64)
        is_down, alignment, angle_deg = self.get_gripper_down_metrics(
            threshold=float(np.cos(np.deg2rad(self.robot_obj.down_axis_tolerance_deg)))
        )

        center_xy = self.table_obj.table_offset[:2]
        cube_xy_offset = cube_pos[:2] - center_xy

        return {
            "cube_pos": cube_pos,
            "cube_xy_offset": cube_xy_offset,
            "cube_xy_in_range": bool(
                abs(cube_xy_offset[0]) <= self.cube_obj.x_random_range
                and abs(cube_xy_offset[1]) <= self.cube_obj.y_random_range
            ),
            "eef_pos": eef_pos,
            "eef_target_pos": target_eef_pos,
            "eef_pos_error": float(np.linalg.norm(eef_pos - target_eef_pos)),
            "eef_rotmat": R,
            "gripper_local_z_world": R[:, 2].copy(),
            "gripper_is_down": is_down,
            "gripper_down_alignment": alignment,
            "gripper_down_angle_deg": angle_deg,
            "gripper_pad_line": pad_line["line"],
            "gripper_pad_line_xy_unit": pad_line["line_xy_unit"],
            "reset_success": bool(self._last_reset_success),
        }
