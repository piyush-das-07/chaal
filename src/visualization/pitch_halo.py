"""Presentation geometry for saved observations. Never changes tracking or pitch data."""

from math import hypot, isfinite

PALETTE = {
    "TEAM_1": "#A78BFA",
    "TEAM_2": "#34D399",
    "REFEREE": "#FBBF24",
    "UNKNOWN": "#94A3B8",
}


class HaloLayout:
    """Tiny causal deadband with bounded correction, reset at gaps, cuts and kit changes."""

    def __init__(self):
        self.previous = {}

    def frame(self, people, index, *, cut=False, selected=None, palette=None):
        if cut:
            self.previous.clear()
        colours = PALETTE | (palette or {})
        result = []
        next_state = {}
        occupied = []
        for p in sorted(people, key=lambda p: p["id"] != selected):
            a, b, c, d = p["box"]
            if not all(isfinite(v) for v in (a, b, c, d)) or c <= a or d <= b:
                continue
            # Existing boxes give a contact proxy only. A valid future pose or
            # segmentation estimate may explicitly supply a better measured contact.
            point = p.get("contact") or [(a + c) / 2, d - 1]
            x, y = point
            if not all(isfinite(v) for v in point):
                continue
            key = (p["id"], p.get("shot", 0))
            team = p.get("team", "UNKNOWN")
            old = self.previous.get(key)
            if old and old["frame"] == index - 1 and old["team"] == team:
                gap = hypot(x - old["x"], y - old["y"])
                if gap <= 1.5:
                    x, y = old["x"], old["y"]
            radius = max(9.0, min(28.0, (d - b) * 0.26))
            uncertainty = (
                p.get("overlap", 0) >= 0.35
                or p.get("score", 1) < 0.3
                or p.get("role") == "UNKNOWN"
            )
            colour = colours.get(
                "REFEREE"
                if p.get("role") in {"REFEREE", "ASSISTANT_REFEREE"}
                else team,
                colours["UNKNOWN"],
            )
            label = str(p["id"]) if p["id"] is not None else "?"
            if uncertainty:
                label += " ?"
            width = 24 + 18 * len(label)
            slot = None
            for dx, dy in [
                (radius + 5, 0),
                (-radius - width - 5, 0),
                (radius + 5, 39),
                (-radius - width - 5, 39),
                (0, 78),
            ]:
                left = max(2, min(1920 - width - 2, x + dx))
                top = max(2, min(1056, y + dy))
                rect = [left, top, left + width, top + 33]
                if all(
                    rect[2] + 3 < q[0]
                    or rect[0] > q[2] + 3
                    or rect[3] + 3 < q[1]
                    or rect[1] > q[3] + 3
                    for q in occupied
                ):
                    slot = rect
                    occupied.append(rect)
                    break
            record = {
                "id": p["id"],
                "x": x,
                "y": y,
                "rx": radius,
                "ry": radius * 0.29,
                "color": colour,
                "label": label,
                "rect": slot,
                "uncertain": uncertainty,
                "selected": p["id"] == selected,
                "box": p["box"],
                "contact_source": "provided_contact"
                if p.get("contact")
                else "box_foot_proxy",
                "correction": hypot(x - point[0], y - point[1]),
                "pitch": p.get("xy"),
            }
            result.append(record)
            next_state[key] = {"x": x, "y": y, "frame": index, "team": team}
        self.previous = next_state
        return result
