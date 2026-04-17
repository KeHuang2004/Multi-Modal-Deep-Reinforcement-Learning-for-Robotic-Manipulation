from dataclasses import dataclass
from typing import Tuple

import numpy as np
from robosuite.models.objects import BoxObject


@dataclass
class CubeObject:
    """
    Configuration object for the task cube.
    """

    size: float = 0.04
    rgba: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0)
    name: str = "cube"

    @property
    def half_size(self) -> float:
        return self.size / 2.0

    def build_object(self) -> BoxObject:
        """
        Build the robosuite BoxObject instance.
        """
        cube = BoxObject(
            name=self.name,
            size_min=[self.half_size, self.half_size, self.half_size],
            size_max=[self.half_size, self.half_size, self.half_size],
            rgba=self.rgba,
        )
        return cube

    def fixed_center_position(self, table_top_z: float) -> np.ndarray:
        """
        Place the cube at the exact center of the tabletop.

        Args:
            table_top_z: Tabletop height on the z-axis.

        Returns:
            The cube center position.
        """
        return np.array(
            [0.0, 0.0, table_top_z + self.half_size],
            dtype=float,
        )

    def fixed_quat(self) -> np.ndarray:
        """
        MuJoCo quaternion format: [w, x, y, z].

        The identity quaternion keeps the cube aligned with the world axes,
        so the cube edges stay parallel to the table edges.
        """
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)