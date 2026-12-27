"""Sport-specific court models shared by calibration and visualization."""

from math import cos, isfinite, pi, sin

from src.calibration.pitch_geometry import SoccerPitch


class FutsalCourt:
    """Planar 40 × 20 m default court with curved penalty areas."""

    CENTER_CIRCLE_RADIUS = 3.0
    PENALTY_AREA_RADIUS = 6.0
    GOAL_WIDTH = 3.0
    PENALTY_FRONT_HALF_WIDTH = 1.58

    def __init__(self, length=40.0, width=20.0):
        self.LENGTH = length
        self.WIDTH = width
        x, y = length / 2, width / 2
        self.point_dict = {
            "top_left_corner": (-x, -y), "top_right_corner": (x, -y),
            "bottom_left_corner": (-x, y), "bottom_right_corner": (x, y),
            "top_halfway": (0.0, -y), "bottom_halfway": (0.0, y), "center": (0.0, 0.0),
        }
        for side, sign in (("left", -1), ("right", 1)):
            front = sign * (x - self.PENALTY_AREA_RADIUS)
            half = self.PENALTY_FRONT_HALF_WIDTH
            self.point_dict.update({
                f"{side}_penalty_spot": (front, 0.0),
                f"{side}_second_penalty_spot": (sign * (x - 10.0), 0.0),
                f"{side}_penalty_front_top": (front, -half),
                f"{side}_penalty_front_bottom": (front, half),
                f"{side}_penalty_goal_line_top": (sign*x, -half - self.PENALTY_AREA_RADIUS),
                f"{side}_penalty_goal_line_bottom": (sign*x, half + self.PENALTY_AREA_RADIUS),
            })


def make_playing_area(sport="football", dimensions=None):
    """Build a sport-specific geometry, allowing explicit measured dimensions."""
    if sport not in {"football", "futsal"}:
        raise ValueError("Sport must be football or futsal.")
    defaults = (105.0, 68.0) if sport == "football" else (40.0, 20.0)
    length, width = tuple(map(float, dimensions)) if dimensions is not None else defaults
    if not (isfinite(length) and isfinite(width) and length > width > 0):
        raise ValueError("Playing-area dimensions must be finite and length must exceed width.")
    if sport == "football":
        if length <= 33 or width < 40.32:
            raise ValueError("The rectangle cannot contain the configured football markings.")
        return SoccerPitch(length, width)
    if length <= 20 or width < 15.16:
        raise ValueError("The rectangle cannot contain the configured futsal markings.")
    return FutsalCourt(length, width)


def arc(cx, cy, radius, start, end):
    """Return a drawing polyline in pitch coordinates."""
    angles = [start + (end - start) * index / 32 for index in range(33)]
    return [(cx + radius * cos(angle), cy + radius * sin(angle)) for angle in angles]


def layout(area):
    """Serialize physical lines and spots for a plotting or browser client."""
    x, y = area.LENGTH / 2, area.WIDTH / 2
    futsal = isinstance(area, FutsalCourt)
    lines = [
        [(-x, -y), (x, -y), (x, y), (-x, y), (-x, -y)],
        [(0, -y), (0, y)],
        arc(0, 0, area.CENTER_CIRCLE_RADIUS, 0, 2*pi),
    ]
    spots = [(0.0, 0.0)]
    for side, sign in (("left", -1), ("right", 1)):
        goal = sign*x
        if futsal:
            radius = area.PENALTY_AREA_RADIUS
            half = area.PENALTY_FRONT_HALF_WIDTH
            # Mirror a quarter-circle about the goal line for each outside post edge.
            curve = [(goal - sign*radius*cos(a*pi/64), half + radius*sin(a*pi/64))
                     for a in range(33)]
            lines.append([(px, -py) for px, py in reversed(curve)] + curve)
            spots.append(area.point_dict[f"{side}_second_penalty_spot"])
        else:
            for depth, width in (
                (area.PENALTY_AREA_LENGTH, area.PENALTY_AREA_WIDTH),
                (area.GOAL_AREA_LENGTH, area.GOAL_AREA_WIDTH),
            ):
                half = width / 2
                front = goal - sign*depth
                lines.append([(goal, -half), (front, -half), (front, half), (goal, half)])
        lines.append([(goal, -area.GOAL_WIDTH / 2), (goal, area.GOAL_WIDTH / 2)])
        spots.append(area.point_dict[f"{side}_penalty_spot"])
    corner_radius = 0.25 if futsal else 1.0
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        lines.append([(sx*(x-px), sy*(y-py))
                      for px, py in arc(0, 0, corner_radius, 0, pi/2)])
    return {
        "sport": "futsal" if futsal else "football",
        "length_metres": area.LENGTH, "width_metres": area.WIDTH,
        "players_per_side": 5 if futsal else 11,
        "model_validation": "experimental" if futsal else "development",
        "lines": lines, "spots": spots,
    }
