from dataclasses import dataclass


@dataclass
class LiftTask:
    """
    Definition of the simplified Lift task.

    This class only describes the task target and does not handle reset,
    reward, or observation logic.
    """

    name: str = "lift"
    target_lift_height: float = 0.3