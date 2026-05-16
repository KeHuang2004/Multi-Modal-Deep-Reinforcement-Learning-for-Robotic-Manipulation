from dataclasses import dataclass
from typing import Tuple

import numpy as np
from robosuite.models.objects import BoxObject


@dataclass
class CubeObject:
    size: float = 0.04
    x_random_range: float = 0.3
    y_random_range: float = 0.3
    rgba: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0)
    name: str = "cube"

    @property
    def half_size(self) -> float:
        return self.size / 2.0

    def build_object(self) -> BoxObject:
        return BoxObject(
            name=self.name,
            size_min=[self.half_size, self.half_size, self.half_size],
            size_max=[self.half_size, self.half_size, self.half_size],
            rgba=self.rgba,
        )

    def sample_center_position(
        self,
        table_center_xy,
        table_top_z: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        table_center_xy = np.asarray(table_center_xy, dtype=np.float64)
        xy_noise = np.array(
            [
                rng.uniform(low=-self.x_random_range, high=self.x_random_range),
                rng.uniform(low=-self.y_random_range, high=self.y_random_range),
            ],
            dtype=np.float64,
        )
        xy = table_center_xy + xy_noise
        return np.array(
            [xy[0], xy[1], table_top_z + self.half_size],
            dtype=np.float64,
        )

    def fixed_quat(self) -> np.ndarray:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
