from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class PandaObject:
    """
    Configuration object for the Panda robot.
    """

    robot_name: str = "Panda"
    gripper_type: str = "default"
    controller_configs: Optional[Dict[str, Any]] = None

    initialization_noise: Dict[str, Any] = field(
        default_factory=lambda: {
            "magnitude": 0.0,
            "type": "uniform",
        }
    )

    # camera
    use_camera_obs: bool = True
    use_object_obs: bool = True
    camera_names: str = "robot0_eye_in_hand"
    camera_heights: int = 256
    camera_widths: int = 256
    camera_depths: bool = False

    # environment timing
    control_freq: int = 20
    horizon: int = 300
    render_camera: str = "frontview"

    # Reset target: fixed downward orientation, random XY over the table, EEF 0.4 m above the tabletop.
    eef_target_height_above_table: float = 0.4
    eef_xy_workspace_margin: float = 0.05

    max_init_attempts: int = 100
    ik_max_iterations: int = 200
    ik_position_tolerance: float = 5e-4
    ik_orientation_tolerance: float = 5e-3
    ik_step_size: float = 0.5
    ik_damping: float = 1e-4
    ik_orientation_weight: float = 0.35

    def to_env_kwargs(self) -> Dict[str, Any]:
        return {
            "robots": self.robot_name,
            "controller_configs": self.controller_configs,
            "gripper_types": self.gripper_type,
            "initialization_noise": self.initialization_noise,
            "use_camera_obs": self.use_camera_obs,
            "use_object_obs": self.use_object_obs,
            "camera_names": self.camera_names,
            "camera_heights": self.camera_heights,
            "camera_widths": self.camera_widths,
            "camera_depths": self.camera_depths,
            "control_freq": self.control_freq,
            "horizon": self.horizon,
            "render_camera": self.render_camera,
        }