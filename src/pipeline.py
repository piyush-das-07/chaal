"""Run bounded player mapping, optional ball detection and descriptive plots."""

import argparse
import json
import logging
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import torch

from src.calibration.frame_journal import CalibrationJournal
from src.calibration.playing_area import layout, make_playing_area
from src.detection.adaptive_ball_search import AdaptiveBallSearch
from src.detection.ball_detector import BallDetector
from src.detection.hybrid_ball import HybridBallDetector
from src.detection.recorded_ball_detector import RecordedBallDetector
from src.evaluation.team_shape import observed_team_shapes
from src.teams.person_roles import NON_PLAYER_ROLES
from src.teams.temporal_roles import RoleBackend, TemporalPersonRoles
from src.tracking.ball_confirmation import confirm_observations
from src.tracking.ball_motion import annotate_motion_states
from src.tracking.ball_tracker import BallTracker
from src.tracking.ball_video import observe_ball_clip
from src.tracking.frame_journal import FrameJournal
from src.tracking.map_player_clip import track_clip, write_positions
from src.video.metadata import video_metadata
from src.video.shot_cut_detector import ShotCutDetector
from src.visualization.clip_spatial_summary import generate_summary

LOGGER = logging.getLogger(__name__)


def fuse_observations(players, ball_frames):
    """Join synchronized image-space ball observations and player records by frame."""
    players_by_frame = defaultdict(list)
    for observation in players:
        players_by_frame[observation["frame"]].append(observation)
    timeline = []
    for frame in ball_frames:
        observations = players_by_frame.pop(frame["frame"], [])
        if any(abs(row["timestamp"] - frame["timestamp"]) > 0.001 for row in observations):
            raise ValueError(f"Player and ball frame clocks differ at frame {frame['frame']}.")
        timeline.append({**frame, "players": observations})
    if players_by_frame:
        raise ValueError("Player frames extend beyond the ball timeline.")
    return timeline


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


def run(config, output_dir):
    """Execute each enabled stage and write a success manifest last."""
    settings = config["players"]
    reference_path = config.get("reference")
    reference = (
        json.loads(Path(reference_path).read_text(encoding="utf-8"))
        if reference_path else {"video": config["video"]}
    )
    source = config.get("tracking_video")
    first, last = config["first_frame"], config["last_frame"]
    area = make_playing_area(config.get("sport", "football"), config.get("dimensions_metres"))
    geometry = layout(area)
    if config.get("automatic_calibration") and geometry["sport"] != "football":
        raise ValueError("PnLCalib automatic calibration currently supports football geometry only.")
    declared_sport = reference.get("sport")
    if declared_sport and declared_sport != geometry["sport"]:
        raise ValueError("Reference labels and analysis specify different sports.")
    guard_shots = config.get("guard_shots", True)
    cut_histogram_threshold = config.get("cut_histogram_threshold", 0)
    minimum = config.get("minimum_observations", 5)
    if minimum < 1:
        raise ValueError("Minimum observations must be positive.")
    device = config.get("device", "0" if torch.cuda.is_available() else "cpu")
    player_weights = Path(settings["weights"])
    tracker_config = Path(settings["tracker"])
    ball_settings = config.get("ball")
    shared_role_ball = config.get("shared_role_ball", False)
    if shared_role_ball and (
        not ball_settings or Path(ball_settings["weights"]).resolve() != player_weights.resolve()
        or ball_settings.get("fallback_weights") or ball_settings.get("adaptive_search")
        or ball_settings.get("image_size", 640) != 640
        or ball_settings.get("confidence", .1) != .1
    ):
        raise ValueError("Shared role inference requires the same 640/.10 model without extra detectors.")
    role_settings = config.get("roles")
    paths = [player_weights, tracker_config, Path(reference["video"])]
    if role_settings:
        if geometry["sport"] != "football":
            raise ValueError("The experimental semantic role model is unvalidated for futsal.")
        paths.append(Path(role_settings["weights"]))
    if source:
        paths.append(Path(source))
    if ball_settings:
        paths.append(Path(ball_settings["weights"]))
        if ball_settings.get("fallback_weights"):
            if geometry["sport"] != "football":
                raise ValueError("The experimental football ball fallback is unvalidated for futsal.")
            paths.append(Path(ball_settings["fallback_weights"]))
    if missing := [path for path in paths if not path.is_file()]:
        raise FileNotFoundError(f"Missing input files: {missing}")
    source_video = source or reference["video"]
    metadata = video_metadata(source_video)
    if not 0 <= first <= last or (metadata["frame_count"] > 0 and last >= metadata["frame_count"]):
        raise ValueError("The requested interval is outside the source video.")

    output_dir.mkdir(parents=True)
    write_json(output_dir / "config.json", config)
    semantic_roles = TemporalPersonRoles(RoleBackend(
        role_settings["weights"], role_settings.get("cache", "exports/role_cache"), device),
        role_settings.get("interval", 10), role_settings.get("uncertain_interval", 3)) if role_settings else None
    LOGGER.info("Tracking players over frames %s–%s", first, last)
    calibration_sink = None
    if config.get("save_calibration_frames", False):
        calibration_sink = CalibrationJournal(
            output_dir / "calibration_frames", reference["video"],
            {"sport": config.get("sport", "football"), "length": area.LENGTH, "width": area.WIDTH},
            reference.get("reference_frame"),
            [f"manual:{reference.get('reference_frame')}:{name}" for name in reference.get("image_landmarks", {})])
    players = track_clip(
        reference["video"], source, reference, first, last, player_weights, tracker_config,
        device, guard_shots=guard_shots, reanchor_interval=config.get("reanchor_interval", 0),
        area=area, cut_histogram_threshold=cut_histogram_threshold,
        automatic_calibration=config.get("automatic_calibration", False),
        semantic_roles=semantic_roles,
        raw_detection_cache=output_dir / "person_predictions",
        frame_journal=FrameJournal(output_dir / "player_frame_journal") if config.get("frame_journal", False) else None,
        minimum_semantic_refresh_gap=config.get("minimum_semantic_refresh_gap", 1),
        registration_maximum_width=config.get("registration_maximum_width"),
        shared_role_ball=shared_role_ball,
        **({"calibration_sink": calibration_sink} if calibration_sink is not None else {}),
    )
    positions = output_dir / "player_positions.csv"
    write_positions(positions, players)
    summary = {
        "schema_version": 1,
        "role_status": "unvalidated detector predictions; unknowns retained",
        "role_counts": dict(Counter(row.get("role", "UNKNOWN") for row in players)),
        "source_video": str(Path(source_video).resolve()),
        "motion_video": reference["video"],
        "video_metadata": metadata,
        "geometry": geometry,
        "analysis_id": output_dir.name,
        "created_utc": datetime.now(UTC).isoformat(),
        "device": str(device),
        "automatic_calibration_status": (
            "Experimental model-consistency checks; independent positional accuracy unverified."
            if config.get("automatic_calibration") else "disabled"
        ),
        "frame_interval": [first, last],
        "player_observations": len(players),
        "on_pitch_player_observations": sum(row["inside_pitch"] is True for row in players),
        "ball_stage": "disabled",
        "spatial_plots": "insufficient_on_pitch_observations",
    }
    if semantic_roles is not None:
        summary["semantic_roles"] = {"status": "experimental sparse roles; base detector/tracks retained",
                                     "requests": semantic_roles.backend.requests,
                                     "cache_hits": semantic_roles.backend.cache_hits,
                                     "interval": semantic_roles.interval,
                                     "uncertain_interval": semantic_roles.uncertain_interval}

    if ball_settings:
        LOGGER.info("Detecting image-space ball candidates")
        detector = RecordedBallDetector(output_dir / "person_predictions", first) if shared_role_ball else BallDetector(
            Path(ball_settings["weights"]), image_size=ball_settings.get("image_size", 1280),
            confidence=ball_settings.get("confidence", 0.15), device=device,
        )
        if ball_settings.get("fallback_weights"):
            detector = HybridBallDetector(detector, BallDetector(
                Path(ball_settings["fallback_weights"]), image_size=640,
                confidence=ball_settings.get("fallback_confidence", .15), device=device))
        if ball_settings.get("adaptive_search", False):
            detector = AdaptiveBallSearch(detector, metadata["fps"],
                                          ball_settings.get("full_search_interval", 15))
            summary["ball_search"] = "Experimental adaptive ROI with periodic and failure-triggered full search."
        tracker = BallTracker(
            ball_settings["max_jump_per_frame"], ball_settings.get("max_gap_frames", 3)
        )
        ball_frames = observe_ball_clip(
            Path(source or reference["video"]), first, last, detector, tracker,
            ShotCutDetector(histogram_threshold=cut_histogram_threshold) if guard_shots else None,
        )
        if ball_settings.get("confirm_temporally"):
            confirm_observations(ball_frames, ball_settings["max_jump_per_frame"])
            summary["ball_confirmation"] = "Experimental adjacent-frame support; one-frame lookahead."
        summary["ball_stage"] = "unvalidated_image_space_observations"
        summary["ball_observed_frames"] = sum(row["ball"] is not None for row in ball_frames)
    else:
        ball_frames = [
            {"frame": index, "timestamp": index / metadata["fps"],
             "ball": None, "ball_status": "disabled"}
            for index in range(first, last + 1)
        ]
    timeline = fuse_observations(players, ball_frames)
    # Export visible-subset geometry only; this does not validate a full formation.
    for frame in timeline:
        frame["observed_team_shapes"] = observed_team_shapes(
            frame["players"], geometry["length_metres"], geometry["width_metres"])
    write_json(output_dir / "team_shapes.json", {
        "status": "Experimental visible-subset geometry; upstream roles and calibration unvalidated",
        "frames": [{"frame": frame["frame"], "teams": frame["observed_team_shapes"]} for frame in timeline],
    })
    if ball_settings and ball_settings.get("motion_states", False):
        annotate_motion_states(timeline, (metadata["width"], metadata["height"]))
        summary["ball_motion_status"] = "Experimental image-plane alternatives; predictions are not observations."
    write_json(output_dir / "observations.json", {"schema_version": 1, "frames": timeline})

    on_pitch = Counter(
        row["track_id"] for row in players if row["inside_pitch"] and row["track_id"] is not None
        and row.get("role") not in NON_PLAYER_ROLES
    )
    if any(count >= minimum for count in on_pitch.values()):
        LOGGER.info("Rendering spatial summaries")
        position_count, track_count = generate_summary(positions, output_dir / "spatial", minimum, area)
        summary["spatial_plots"] = "generated"
        summary["plotted_observations"] = position_count
        summary["plotted_tracks"] = track_count
    write_json(output_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    print(json.dumps(run(config, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
