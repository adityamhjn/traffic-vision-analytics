"""Track-side state and directional crossing logic (no ML dependencies)."""
from dataclasses import dataclass, field
from math import hypot

Point = tuple[float, float]


def signed_side(point: Point, start: Point, end: Point, tolerance: float = 12.0,
                normalized: bool = False) -> int:
    """Return -1, 0, or +1; 0 indicates the tolerance zone.

    Legacy mode compares the raw cross product, preserving the original
    experiment. Normalized mode compares perpendicular distance in pixels.
    """
    if tolerance < 0:
        raise ValueError("tolerance must be nonnegative")
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = hypot(dx, dy)
    if not length:
        raise ValueError("counting-line endpoints must differ")
    cross = dx * (point[1] - start[1]) - dy * (point[0] - start[0])
    value = cross / length if normalized else cross
    return 1 if value > tolerance else -1 if value < -tolerance else 0


@dataclass
class CrossingCounter:
    start: Point
    end: Point
    tolerance: float = 12.0
    normalized: bool = False
    last_side: dict[int, int] = field(default_factory=dict)
    counted_ids: set[int] = field(default_factory=set)

    def update(self, track_id: int, center: Point) -> bool:
        """Count at most one negative-to-positive crossing per tracker ID."""
        side = signed_side(center, self.start, self.end, self.tolerance, self.normalized)
        if side == 0:
            return False
        previous = self.last_side.get(track_id)
        self.last_side[track_id] = side
        if previous == -1 and side == 1 and track_id not in self.counted_ids:
            self.counted_ids.add(track_id)
            return True
        return False
