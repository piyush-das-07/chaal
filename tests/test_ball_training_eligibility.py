"""Training eligibility must fail closed for identity aliases and uncertain metadata."""

from src.evaluation.ball_training_eligibility import audit_training_sources


def row(name="a", digest="a" * 64, group="match", split="training"):
    return {
        "filename": name,
        "sha256": digest,
        "source_group": group,
        "partition": split,
        "group_confirmed": True,
        "label_status": "human_verified",
        "label_format": "native_ball_xyxy",
        "terms": {
            "data": "verified_training_allowed",
            "model": "not_applicable_from_scratch",
        },
    }


def test_hash_alias_propagates_reserved_status_transitively():
    rows = [
        row(),
        row("alias", "a" * 64, "other", "held_out_reserved"),
        row("clip", "b" * 64, "match"),
    ]
    report = audit_training_sources(rows)
    assert not report["eligible"]
    assert report["hash_aliases"]["a" * 64] == ["a", "alias"]
    assert len(report["conflicts"]) == 1
    assert all(
        "reserved_or_unknown_partition_in_connected_group" in d["reasons"]
        for d in report["decisions"]
    )


def test_consumed_evaluation_blocks_related_match_without_changing_rows():
    rows = [row(), row("clip", "b" * 64)]
    report = audit_training_sources(rows, {"a" * 64})
    assert not report["eligible"]
    assert rows[0]["partition"] == "training"
    assert all(
        "consumed_evaluation_in_connected_group" in d["reasons"]
        for d in report["decisions"]
    )


def test_missing_metadata_labels_and_terms_are_ineligible():
    report = audit_training_sources(
        [{}, row() | {"label_status": "automatic_unverified", "terms": {}}]
    )
    assert not report["eligible"]
    assert "data_training_terms_unverified" in report["blocker_counts"]
    assert "missing_source_metadata" in report["blocker_counts"]
    assert audit_training_sources([row()])["eligible"] == [row()]


def test_confirmation_types_and_null_terms_fail_closed():
    for confirmed in ("false", "true", 1, None):
        result = audit_training_sources([row() | {"group_confirmed": confirmed}])
        assert "unconfirmed_match_group" in result["decisions"][0]["reasons"]
    for terms in (None, [], "verified_training_allowed"):
        result = audit_training_sources([row() | {"terms": terms}])
        assert "data_training_terms_unverified" in result["decisions"][0]["reasons"]
        assert not result["eligible"]


def test_reviewed_points_are_not_detector_box_labels():
    for label_format in (None, "point", "approximate_point", "automatic_xyxy"):
        result = audit_training_sources([row() | {"label_format": label_format}])
        assert not result["eligible"]
        assert "native_ball_box_format_unconfirmed" in result["blocker_counts"]
