from dataclasses import dataclass
from typing import Tuple

import numpy as np
from robosuite.models.arenas import TableArena


@dataclass
class TableObject:
    """
    Configuration object for the table.
    """

    length: float = 1.0
    width: float = 1.0
    thickness: float = 0.05

    # Interpreted as the center of the tabletop top surface.
    tabletop_center_world: Tuple[float, float, float] = (0.0, 0.0, 0.9)

    # friction = (sliding, torsional, rolling)
    friction: Tuple[float, float, float] = (1.0, 0.005, 0.0001)

    @property
    def table_full_size(self):
        return (self.length, self.width, self.thickness)

    @property
    def table_offset(self):
        return np.array(self.tabletop_center_world, dtype=float)

    def build_arena(self) -> TableArena:
        """
        Build the robosuite TableArena.
        """
        arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.friction,
            table_offset=self.table_offset,
        )
        return arena