from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import numpy as np


@dataclass
class PandaRobotObject:
    robot_name: str = "Panda"
    gripper_type: str = "default"
    initialization_noise: Dict[str, Any] = field(
        default_factory=lambda: {
            "magnitude": 0.0,
            "type": "uniform",
        }
    )

    # Fixed reset qpos:
    # - EEF at [0.1, 0, 1.4] with current table geometry
    # - gripper local +z axis points world-down
    # - gripper pad line is parallel to world Y / front-back table direction
    init_qpos: Tuple[float, float, float, float, float, float, float] = (
        -0.2358151717652054,
        0.3816572052288175,
        0.3228124522856624,
        -1.1743348338039572,
        -0.1184967724313173,
        1.5382404726597347,
        0.8472119442263571,
    )

    reset_eef_pos: Tuple[float, float, float] = (0.1, 0.0, 1.4)
    down_axis_tolerance_deg: float = 1e-3
    reset_position_tolerance: float = 1e-6
    strict_reset: bool = True

    @property
    def init_qpos_array(self) -> np.ndarray:
        return np.array(self.init_qpos, dtype=np.float64)
