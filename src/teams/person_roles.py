"""Keep semantic person roles separate from appearance-based team clusters."""

ROLE_ALIASES = {
    "player": "OUTFIELD_PLAYER", "soccer_player": "OUTFIELD_PLAYER",
    "football_player": "OUTFIELD_PLAYER", "goalkeeper": "GOALKEEPER", "goalie": "GOALKEEPER",
    "referee": "REFEREE", "assistant_referee": "ASSISTANT_REFEREE",
    "coach": "COACH", "staff": "OTHER_PERSON", "other_person": "OTHER_PERSON",
    "person": "UNKNOWN",
}
NON_PLAYER_ROLES = {"REFEREE", "ASSISTANT_REFEREE", "COACH", "OTHER_PERSON"}


def person_classes(names):
    """Resolve model class indices by name; class zero is not always a person."""
    items = names.items() if isinstance(names, dict) else enumerate(names)
    result = {}
    for key, name in items:
        normalized = str(name).strip().lower().replace("-", "_").replace(" ", "_")
        if normalized in ROLE_ALIASES:
            result[int(key)] = ROLE_ALIASES[normalized]
    if not result:
        raise ValueError("The detector has no recognized person/player/official classes.")
    return result


def role_prediction(class_id, confidence, classes, minimum_confidence=0.5):
    """Preserve unknowns below the provisional, uncalibrated detection score gate."""
    role = classes.get(int(class_id), "UNKNOWN")
    if confidence < minimum_confidence:
        role = "UNKNOWN"
    return {"role": role, "role_source": "detector_prediction_unvalidated",
            "role_detection_confidence": float(confidence)}
