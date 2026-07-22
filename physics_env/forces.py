"""Small force primitives shared by physical actors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .math3d import as_vector3
from .rigid_body import RigidBody


@dataclass(frozen=True)
class PointForce:
    """A world-space force applied at a world-space point."""

    force: NDArray[np.float64]
    point: NDArray[np.float64]

    def __post_init__(self) -> None:
        object.__setattr__(self, "force", as_vector3(self.force))
        object.__setattr__(self, "point", as_vector3(self.point))

    def apply(self, body: RigidBody) -> None:
        body.apply_force(self.force, self.point)
