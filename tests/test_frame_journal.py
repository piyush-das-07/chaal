import json

import pytest

from src.tracking.frame_journal import FrameJournal


def test_atomic_valid_frame_and_preserve_previous(tmp_path):
    journal = FrameJournal(tmp_path)
    journal.write(8, [{"pitch_x": None}])
    saved = (tmp_path / "00000008.json").read_bytes()
    assert json.loads(saved)["team_assignment"] == "pending"
    assert not list(tmp_path.glob("*.tmp"))
    with pytest.raises(FileExistsError):
        journal.write(8, [])
    assert (tmp_path / "00000008.json").read_bytes() == saved
