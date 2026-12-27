
"""Define configurable football pitch dimensions and landmarks."""


class SoccerPitch:
    """Represent a football pitch using dimensions in metres."""

    def __init__(self, length=105.0, width=68.0):

        # Validate the supplied pitch dimensions.
        if length <= 0 or width <= 0:
            raise ValueError("Pitch dimensions must be positive.")

        self.LENGTH = float(length)
        self.WIDTH = float(width)

        # Standard football pitch markings.
        self.PENALTY_AREA_LENGTH = 16.5
        self.PENALTY_AREA_WIDTH = 40.32

        self.GOAL_AREA_LENGTH = 5.5
        self.GOAL_AREA_WIDTH = 18.32

        self.CENTER_CIRCLE_RADIUS = 9.15
        self.PENALTY_MARK_DISTANCE = 11.0
        self.GOAL_WIDTH = 7.32

        # Calculate pitch boundaries.
        half_length = self.LENGTH / 2
        half_width = self.WIDTH / 2

        # Store important pitch landmarks in metres.
        self.point_dict = {
            "top_left_corner": (-half_length, -half_width),
            "top_right_corner": (half_length, -half_width),
            "bottom_left_corner": (-half_length, half_width),
            "bottom_right_corner": (half_length, half_width),
            "center": (0.0, 0.0),
            "top_halfway": (0.0, -half_width),
            "bottom_halfway": (0.0, half_width),

            "left_penalty_spot": (
                -half_length + self.PENALTY_MARK_DISTANCE, 0.0
            ),
            "right_penalty_spot": (
                half_length - self.PENALTY_MARK_DISTANCE, 0.0
            ),
        }

        # Calculate penalty-area boundaries.
        penalty_x = half_length - self.PENALTY_AREA_LENGTH
        penalty_y = self.PENALTY_AREA_WIDTH / 2

        self.point_dict.update({
            "left_penalty_top": (-penalty_x, -penalty_y),
            "left_penalty_bottom": (-penalty_x, penalty_y),
            "right_penalty_top": (penalty_x, -penalty_y),
            "right_penalty_bottom": (penalty_x, penalty_y),
        })
        for side, sign in (("left", -1), ("right", 1)):
            goal_area_x = sign * (half_length - self.GOAL_AREA_LENGTH)
            goal_area_y = self.GOAL_AREA_WIDTH / 2
            self.point_dict.update({
                f"{side}_goal_area_top": (goal_area_x, -goal_area_y),
                f"{side}_goal_area_bottom": (goal_area_x, goal_area_y),
            })
