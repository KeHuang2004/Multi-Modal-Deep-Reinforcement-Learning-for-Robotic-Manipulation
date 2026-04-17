import warnings

import mujoco
import numpy as np

from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.placement_samplers import UniformRandomSampler

from env.objects import PandaObject, TableObject, CubeObject
from env.tasks import LiftTask


class CustomEnvironment(ManipulationEnv):
    def __init__(
        self,
        panda_obj: PandaObject = None,
        table_obj: TableObject = None,
        cube_obj: CubeObject = None,
        task_obj: LiftTask = None,
        has_renderer: bool = True,
        has_offscreen_renderer: bool = False,
        render_collision_mesh: bool = False,
        render_visual_mesh: bool = True,
        ignore_done: bool = False,
        hard_reset: bool = True,
    ):
        self.panda_obj = panda_obj if panda_obj is not None else PandaObject()
        self.table_obj = table_obj if table_obj is not None else TableObject()
        self.cube_obj = cube_obj if cube_obj is not None else CubeObject()
        self.task_obj = task_obj if task_obj is not None else LiftTask()

        self._cube_initial_pos = None
        self._warned_best_effort_init = False
        self._reset_nominal_arm_qpos = None
        self._reset_target_eef_rotmat = None
        self._last_reset_target_eef_pos = None
        self._last_reset_success = False
        self._gripper_pad_geom_ids = None
        self._gripper_contact_geom_ids = None
        self._cube_geom_ids = None
        self._table_geom_ids = None

        self.placement_initializer = UniformRandomSampler(
            name="CubeFixedSampler",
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
            robots=self.panda_obj.robot_name,
            env_configuration="default",
            controller_configs=self.panda_obj.controller_configs,
            base_types="default",
            gripper_types=self.panda_obj.gripper_type,
            initialization_noise=self.panda_obj.initialization_noise,
            use_camera_obs=self.panda_obj.use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            render_camera=self.panda_obj.render_camera,
            render_collision_mesh=render_collision_mesh,
            render_visual_mesh=render_visual_mesh,
            render_gpu_device_id=-1,
            control_freq=self.panda_obj.control_freq,
            horizon=self.panda_obj.horizon,
            ignore_done=ignore_done,
            hard_reset=hard_reset,
            camera_names=self.panda_obj.camera_names,
            camera_heights=self.panda_obj.camera_heights,
            camera_widths=self.panda_obj.camera_widths,
            camera_depths=self.panda_obj.camera_depths,
            camera_segmentations=None,
        )

        self.use_object_obs = self.panda_obj.use_object_obs

    # -------------------------------------------------------------------------
    # Model construction
    # -------------------------------------------------------------------------
    def _load_model(self):
        super()._load_model()

        xpos = self.robots[0].robot_model.base_xpos_offset["table"](
            self.table_obj.table_full_size[0]
        )
        self.robots[0].robot_model.set_base_xpos(xpos)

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

    # -------------------------------------------------------------------------
    # References
    # -------------------------------------------------------------------------
    def _setup_references(self):
        super()._setup_references()
        self.cube_body_id = self.sim.model.body_name2id(self.cube.root_body)
        self._gripper_pad_geom_ids = self._resolve_gripper_pad_geom_ids()
        self._gripper_contact_geom_ids = self._resolve_gripper_contact_geom_ids()
        self._cube_geom_ids = self._resolve_geom_ids_by_prefix(f"{self.cube_obj.name}_")
        self._table_geom_ids = self._resolve_geom_ids_by_prefix("table_")

    # -------------------------------------------------------------------------
    # Reset
    # -------------------------------------------------------------------------
    def _reset_internal(self):
        super()._reset_internal()

        self._set_cube_pose_exact()
        self._reset_panda_to_workspace_pose()

        self._cube_initial_pos = self.sim.data.body_xpos[self.cube_body_id].copy()

    def _set_cube_pose_exact(self):
        cube_pos = self.cube_obj.fixed_center_position(self.table_obj.table_offset[2])
        cube_quat = self.cube_obj.fixed_quat()
        cube_qpos = np.concatenate([cube_pos, cube_quat])

        self.sim.data.set_joint_qpos(self.cube.joints[0], cube_qpos)
        self.sim.forward()

    def _reset_panda_to_workspace_pose(self):
        robot = self.robots[0]

        if not hasattr(robot, "init_qpos"):
            return

        arm_joint_names = self._get_arm_joint_names()
        gripper_joint_names = self._get_gripper_joint_names()

        self._cache_nominal_reset_pose(
            arm_joint_names=arm_joint_names,
            gripper_joint_names=gripper_joint_names,
        )

        nominal = self._reset_nominal_arm_qpos.copy()
        target_rotmat = self._reset_target_eef_rotmat.copy()

        fallback_xy = self.table_obj.table_offset[:2].astype(np.float64)
        target_pos = self._sample_workspace_target_eef_pos()
        solved_qpos = None

        for _ in range(self.panda_obj.max_init_attempts):
            target_pos = self._sample_workspace_target_eef_pos()
            solved_qpos = self._solve_arm_ik(
                arm_joint_names=arm_joint_names,
                gripper_joint_names=gripper_joint_names,
                initial_arm_qpos=nominal,
                target_pos=target_pos,
                target_rotmat=target_rotmat,
            )
            if solved_qpos is not None:
                break

        if solved_qpos is None:
            target_pos = np.array(
                [
                    float(fallback_xy[0]),
                    float(fallback_xy[1]),
                    self.table_obj.table_offset[2] + self.panda_obj.eef_target_height_above_table,
                ],
                dtype=np.float64,
            )
            solved_qpos = self._solve_arm_ik(
                arm_joint_names=arm_joint_names,
                gripper_joint_names=gripper_joint_names,
                initial_arm_qpos=nominal,
                target_pos=target_pos,
                target_rotmat=target_rotmat,
            )

        if solved_qpos is None:
            self._apply_robot_joint_state(
                arm_joint_names=arm_joint_names,
                arm_qpos=nominal,
                gripper_joint_names=gripper_joint_names,
            )
            self._last_reset_target_eef_pos = None
            self._last_reset_success = False
            if not self._warned_best_effort_init:
                warnings.warn(
                    "Failed to solve Panda reset IK for the requested workspace pose. Using nominal reset pose.",
                    RuntimeWarning,
                )
                self._warned_best_effort_init = True
            return

        self._apply_robot_joint_state(
            arm_joint_names=arm_joint_names,
            arm_qpos=solved_qpos,
            gripper_joint_names=gripper_joint_names,
        )
        self._last_reset_target_eef_pos = target_pos.copy()
        self._last_reset_success = True

    def _cache_nominal_reset_pose(self, arm_joint_names, gripper_joint_names):
        if self._reset_nominal_arm_qpos is not None and self._reset_target_eef_rotmat is not None:
            return

        robot = self.robots[0]
        nominal = np.array(robot.init_qpos, dtype=np.float64)
        self._apply_robot_joint_state(
            arm_joint_names=arm_joint_names,
            arm_qpos=nominal,
            gripper_joint_names=gripper_joint_names,
        )

        site_id = self._get_eef_site_id()
        if site_id is None:
            raise RuntimeError("Failed to resolve Panda EEF site id for reset IK.")

        self._reset_nominal_arm_qpos = nominal
        self._reset_target_eef_rotmat = self.sim.data.site_xmat[site_id].reshape(3, 3).copy()

    def _get_arm_joint_names(self):
        return list(self.robots[0].robot_model.joints)

    def _get_gripper_joint_names(self):
        robot = self.robots[0]
        if not hasattr(robot, "gripper"):
            return []

        gripper = robot.gripper
        if isinstance(gripper, dict):
            joint_names = []
            for gripper_obj in gripper.values():
                joint_names.extend(list(getattr(gripper_obj, "joints", [])))
            return joint_names

        return list(getattr(gripper, "joints", []))

    def _sample_workspace_target_eef_pos(self):
        table_center = self.table_obj.table_offset.astype(np.float64)
        margin = float(self.panda_obj.eef_xy_workspace_margin)
        half_x = max(1e-4, self.table_obj.length / 2.0 - margin)
        half_y = max(1e-4, self.table_obj.width / 2.0 - margin)

        x = np.random.uniform(table_center[0] - half_x, table_center[0] + half_x)
        y = np.random.uniform(table_center[1] - half_y, table_center[1] + half_y)
        z = table_center[2] + self.panda_obj.eef_target_height_above_table
        return np.array([x, y, z], dtype=np.float64)

    def _solve_arm_ik(
        self,
        arm_joint_names,
        gripper_joint_names,
        initial_arm_qpos,
        target_pos,
        target_rotmat,
    ):
        site_id = self._get_eef_site_id()
        if site_id is None:
            return None

        dof_indices = [self.sim.model.jnt_dofadr[self.sim.model.joint_name2id(name)] for name in arm_joint_names]
        qpos_indices = [self.sim.model.jnt_qposadr[self.sim.model.joint_name2id(name)] for name in arm_joint_names]

        q = np.array(initial_arm_qpos, dtype=np.float64).copy()
        for _ in range(self.panda_obj.ik_max_iterations):
            self._apply_robot_joint_state(
                arm_joint_names=arm_joint_names,
                arm_qpos=q,
                gripper_joint_names=gripper_joint_names,
            )

            current_pos = self.sim.data.site_xpos[site_id].copy()
            current_rotmat = self.sim.data.site_xmat[site_id].reshape(3, 3).copy()

            pos_err = target_pos - current_pos
            rot_err = self._orientation_error_vec(target_rotmat, current_rotmat)

            if (
                np.linalg.norm(pos_err) <= self.panda_obj.ik_position_tolerance
                and np.linalg.norm(rot_err) <= self.panda_obj.ik_orientation_tolerance
                and self._eef_xy_within_table(current_pos[:2])
                and current_pos[2] >= self.table_obj.table_offset[2] + self.panda_obj.eef_target_height_above_table - self.panda_obj.ik_position_tolerance
            ):
                return q.copy()

            jacp = np.zeros((3, self.sim.model.nv), dtype=np.float64)
            jacr = np.zeros((3, self.sim.model.nv), dtype=np.float64)
            mujoco.mj_jacSite(self.sim.model._model, self.sim.data._data, jacp, jacr, int(site_id))

            ori_weight = float(self.panda_obj.ik_orientation_weight)
            J = np.vstack([jacp[:, dof_indices], ori_weight * jacr[:, dof_indices]])
            err = np.concatenate([pos_err, ori_weight * rot_err], axis=0)

            JJt = J @ J.T
            damping = float(self.panda_obj.ik_damping)
            step = J.T @ np.linalg.solve(JJt + damping * np.eye(J.shape[0]), err)
            q = q + float(self.panda_obj.ik_step_size) * step

            for joint_idx, joint_name in enumerate(arm_joint_names):
                joint_range = self._get_joint_range(joint_name)
                if joint_range is None:
                    continue
                low, high = joint_range
                q[joint_idx] = np.clip(q[joint_idx], low, high)

            if np.any(~np.isfinite(q)):
                return None

        return None

    def _orientation_error_vec(self, target_rotmat, current_rotmat):
        return 0.5 * (
            np.cross(current_rotmat[:, 0], target_rotmat[:, 0])
            + np.cross(current_rotmat[:, 1], target_rotmat[:, 1])
            + np.cross(current_rotmat[:, 2], target_rotmat[:, 2])
        )

    def _eef_xy_within_table(self, eef_xy):
        center_xy = self.table_obj.table_offset[:2]
        half_x = self.table_obj.length / 2.0
        half_y = self.table_obj.width / 2.0
        return (
            abs(float(eef_xy[0]) - float(center_xy[0])) <= half_x
            and abs(float(eef_xy[1]) - float(center_xy[1])) <= half_y
        )

    def _apply_robot_joint_state(self, arm_joint_names, arm_qpos, gripper_joint_names):
        for joint_name, joint_val in zip(arm_joint_names, arm_qpos):
            self.sim.data.set_joint_qpos(joint_name, joint_val)

        self._set_gripper_max_open(gripper_joint_names)
        self.sim.forward()

        eef_pos = self.get_eef_pos()
        if eef_pos is None:
            return None
        return float(eef_pos[2])

    def _set_gripper_max_open(self, gripper_joint_names):
        if not gripper_joint_names:
            return

        for joint_name in gripper_joint_names:
            try:
                joint_range = self._get_joint_range(joint_name)
                if joint_range is not None:
                    low, high = joint_range
                    q_val = high if abs(high) >= abs(low) else low
                else:
                    continue
                self.sim.data.set_joint_qpos(joint_name, q_val)
            except Exception:
                pass

    def _get_eef_site_id(self):
        try:
            robot = self.robots[0]
            if hasattr(robot, "eef_site_id"):
                site_id = robot.eef_site_id
                if isinstance(site_id, dict):
                    site_id = next(iter(site_id.values()))
                return int(site_id)
        except Exception:
            pass
        return None

    def _get_joint_range(self, joint_name):
        try:
            joint_id = self.sim.model.joint_name2id(joint_name)
            joint_low, joint_high = self.sim.model.jnt_range[joint_id]
            if np.isfinite(joint_low) and np.isfinite(joint_high) and joint_low < joint_high:
                return float(joint_low), float(joint_high)
        except Exception:
            pass
        return None

    def _get_gripper_joint_state(self):
        joint_names = self._get_gripper_joint_names()
        joint_qpos = []
        max_open_targets = []
        open_ratios = []

        for joint_name in joint_names:
            joint_range = self._get_joint_range(joint_name)
            if joint_range is None:
                continue

            low, high = joint_range
            span = max(float(high - low), 1e-8)
            max_open_target = high if abs(high) >= abs(low) else low

            try:
                joint_id = self.sim.model.joint_name2id(joint_name)
                qpos_addr = int(self.sim.model.jnt_qposadr[joint_id])
                joint_qpos_val = float(self.sim.data.qpos[qpos_addr])
            except Exception:
                continue

            open_ratio = 1.0 - abs(joint_qpos_val - max_open_target) / span
            open_ratio = float(np.clip(open_ratio, 0.0, 1.0))

            joint_qpos.append(joint_qpos_val)
            max_open_targets.append(float(max_open_target))
            open_ratios.append(open_ratio)

        if not open_ratios:
            return {
                "joint_names": joint_names,
                "joint_qpos": np.zeros(0, dtype=np.float32),
                "max_open_targets": np.zeros(0, dtype=np.float32),
                "joint_open_ratios": np.zeros(0, dtype=np.float32),
                "open_signal": 0.0,
                "close_signal": 1.0,
                "max_open_error": 1.0,
            }

        open_signal = float(np.mean(open_ratios))
        return {
            "joint_names": joint_names,
            "joint_qpos": np.asarray(joint_qpos, dtype=np.float32),
            "max_open_targets": np.asarray(max_open_targets, dtype=np.float32),
            "joint_open_ratios": np.asarray(open_ratios, dtype=np.float32),
            "open_signal": open_signal,
            "close_signal": float(1.0 - open_signal),
            "max_open_error": float(1.0 - open_signal),
        }

    def _resolve_gripper_pad_geom_ids(self):
        model = self.sim.model
        geom_ids = {
            "left_pad": None,
            "right_pad": None,
        }

        suffix_map = {
            "left_pad": ("finger1_pad_collision",),
            "right_pad": ("finger2_pad_collision",),
        }

        for geom_id in range(model.ngeom):
            geom_name = model.geom_id2name(geom_id)
            if not geom_name:
                continue

            for key, suffixes in suffix_map.items():
                if geom_ids[key] is None and any(geom_name.endswith(suffix) for suffix in suffixes):
                    geom_ids[key] = int(geom_id)

        return geom_ids

    def _resolve_gripper_contact_geom_ids(self):
        model = self.sim.model
        geom_ids = set()
        suffixes = (
            "finger1_pad_collision",
            "finger2_pad_collision",
            "finger1_collision",
            "finger2_collision",
            "hand_collision",
        )

        for geom_id in range(model.ngeom):
            geom_name = model.geom_id2name(geom_id)
            if geom_name and any(geom_name.endswith(suffix) for suffix in suffixes):
                geom_ids.add(int(geom_id))

        return geom_ids

    def _resolve_geom_ids_by_prefix(self, prefix):
        geom_ids = set()
        model = self.sim.model
        for geom_id in range(model.ngeom):
            geom_name = model.geom_id2name(geom_id)
            if geom_name and geom_name.startswith(prefix):
                geom_ids.add(int(geom_id))
        return geom_ids

    def _geom_support_extent_along(self, geom_id, direction_world):
        direction = np.asarray(direction_world, dtype=np.float64)
        norm = np.linalg.norm(direction)
        if norm < 1e-8:
            return 0.0
        direction = direction / norm

        half_sizes = np.asarray(self.sim.model.geom_size[int(geom_id)], dtype=np.float64)
        rotmat = np.asarray(self.sim.data.geom_xmat[int(geom_id)], dtype=np.float64).reshape(3, 3)

        extent = 0.0
        for axis_idx in range(3):
            axis_world = rotmat[:, axis_idx]
            extent += abs(float(np.dot(direction, axis_world))) * float(half_sizes[axis_idx])
        return float(extent)

    def _is_external_contact_geom(self, geom_name):
        if geom_name is None:
            return False

        internal_prefixes = (
            "robot0_",
            "gripper0_",
            "fixed_mount0_",
        )
        return not geom_name.startswith(internal_prefixes)

    # -------------------------------------------------------------------------
    # Minimal core interface
    # -------------------------------------------------------------------------
    def reward(self, action=None):
        return 0.0

    def check_task_success(self):
        if self._cube_initial_pos is None:
            return False

        cube_pos = self.sim.data.body_xpos[self.cube_body_id].copy()
        return cube_pos[2] >= self._cube_initial_pos[2] + self.task_obj.target_lift_height

    def get_cube_pos(self):
        return self.sim.data.body_xpos[self.cube_body_id].copy()

    def get_eef_pos(self):
        try:
            site_id = self._get_eef_site_id()
            if site_id is not None:
                return self.sim.data.site_xpos[int(site_id)].copy()
        except Exception:
            pass

        possible_sites = [
            "robot0_grip_site",
            "gripper0_grip_site",
            "robot0_right_grip_site",
            "eef_site",
        ]
        for site_name in possible_sites:
            try:
                site_id = self.sim.model.site_name2id(site_name)
                return self.sim.data.site_xpos[site_id].copy()
            except Exception:
                continue

        # Fallback: read the value directly from the observation.
        try:
            obs = self._get_observations(force_update=True)
            if "robot0_eef_pos" in obs:
                return obs["robot0_eef_pos"].copy()
        except Exception:
            pass

        return None

    def get_gripper_pad_centers(self):
        if self._gripper_pad_geom_ids is None:
            self._gripper_pad_geom_ids = self._resolve_gripper_pad_geom_ids()

        pad_centers = {
            "left_pad": None,
            "right_pad": None,
        }

        for key, geom_id in self._gripper_pad_geom_ids.items():
            if geom_id is None:
                continue
            try:
                pad_centers[key] = self.sim.data.geom_xpos[int(geom_id)].copy()
            except Exception:
                pad_centers[key] = None

        return pad_centers

    def get_gripper_pad_geometry(self):
        if self._gripper_pad_geom_ids is None:
            self._gripper_pad_geom_ids = self._resolve_gripper_pad_geom_ids()

        pad_centers = self.get_gripper_pad_centers()
        left_pad = pad_centers.get("left_pad")
        right_pad = pad_centers.get("right_pad")

        geometry = {
            "left_pad": left_pad,
            "right_pad": right_pad,
            "midpoint": None,
            "midpoint_xy": None,
            "pad_center_distance": None,
            "pad_inner_gap": None,
            "line_vector": None,
            "line_direction": None,
        }

        if left_pad is None or right_pad is None:
            return geometry

        left_pad = np.asarray(left_pad, dtype=np.float64)
        right_pad = np.asarray(right_pad, dtype=np.float64)
        line_vector = right_pad - left_pad
        distance = float(np.linalg.norm(line_vector))

        geometry["midpoint"] = ((left_pad + right_pad) / 2.0).astype(np.float64)
        geometry["midpoint_xy"] = geometry["midpoint"][:2].copy()
        geometry["pad_center_distance"] = distance
        geometry["line_vector"] = line_vector.astype(np.float64)

        if distance > 1e-8:
            direction = line_vector / distance
            geometry["line_direction"] = direction.astype(np.float64)

            left_geom_id = self._gripper_pad_geom_ids.get("left_pad")
            right_geom_id = self._gripper_pad_geom_ids.get("right_pad")
            if left_geom_id is not None and right_geom_id is not None:
                left_extent = self._geom_support_extent_along(left_geom_id, direction)
                right_extent = self._geom_support_extent_along(right_geom_id, -direction)
                geometry["pad_inner_gap"] = max(0.0, distance - left_extent - right_extent)

        return geometry

    def get_gripper_contact_flags(self):
        if self._gripper_contact_geom_ids is None:
            self._gripper_contact_geom_ids = self._resolve_gripper_contact_geom_ids()
        if self._cube_geom_ids is None:
            self._cube_geom_ids = self._resolve_geom_ids_by_prefix(f"{self.cube_obj.name}_")
        if self._table_geom_ids is None:
            self._table_geom_ids = self._resolve_geom_ids_by_prefix("table_")

        flags = {
            "any_contact": False,
            "cube_contact": False,
            "table_contact": False,
        }

        try:
            for contact_idx in range(int(self.sim.data.ncon)):
                contact = self.sim.data.contact[contact_idx]
                geom1 = int(contact.geom1)
                geom2 = int(contact.geom2)

                if geom1 in self._gripper_contact_geom_ids:
                    other_geom = geom2
                elif geom2 in self._gripper_contact_geom_ids:
                    other_geom = geom1
                else:
                    continue

                other_name = self.sim.model.geom_id2name(other_geom)
                if self._is_external_contact_geom(other_name):
                    flags["any_contact"] = True
                if other_geom in self._cube_geom_ids:
                    flags["cube_contact"] = True
                if other_geom in self._table_geom_ids:
                    flags["table_contact"] = True
        except Exception:
            pass

        return flags

    def get_gripper_contact_signal(self):
        flags = self.get_gripper_contact_flags()
        return 1.0 if flags.get("any_contact", False) else 0.0

    def get_gripper_state(self):
        pad_geometry = self.get_gripper_pad_geometry()
        contact_flags = self.get_gripper_contact_flags()
        joint_state = self._get_gripper_joint_state()
        return {
            **pad_geometry,
            **contact_flags,
            **joint_state,
            "contact_signal": 1.0 if contact_flags.get("any_contact", False) else 0.0,
        }

    def get_debug_info(self):
        gripper_state = self.get_gripper_state()
        return {
            "cube_pos": self.get_cube_pos(),
            "eef_pos": self.get_eef_pos(),
            "gripper_pad_centers": self.get_gripper_pad_centers(),
            "gripper_contact": self.get_gripper_contact_signal(),
            "gripper_contact_flags": {
                "any_contact": gripper_state["any_contact"],
                "cube_contact": gripper_state["cube_contact"],
                "table_contact": gripper_state["table_contact"],
            },
            "gripper_open_signal": gripper_state["open_signal"],
            "gripper_close_signal": gripper_state["close_signal"],
            "gripper_max_open_error": gripper_state["max_open_error"],
            "pad_midpoint": gripper_state["midpoint"],
            "pad_center_distance": gripper_state["pad_center_distance"],
            "pad_inner_gap": gripper_state["pad_inner_gap"],
            "cube_initial_pos": self._cube_initial_pos,
            "reset_target_eef_pos": self._last_reset_target_eef_pos,
            "reset_success": self._last_reset_success,
            "target_cube_z": None if self._cube_initial_pos is None else self._cube_initial_pos[2] + self.task_obj.target_lift_height,
            "task_success": self.check_task_success(),
        }