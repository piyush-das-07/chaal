"""Discovery parses manual inference files without executing their top-level code."""

from experiments.run_automated_tests import automated_modules


def test_manual_script_is_not_executed_or_collected(tmp_path):
    (tmp_path / "test_video.py").write_text("raise RuntimeError('would run inference')")
    (tmp_path / "test_unit.py").write_text("def test_value():\n    assert True\n")
    (tmp_path / "test_class.py").write_text(
        "class TestValue:\n    def test_ok(self): pass\n"
    )
    selected, manual = automated_modules(tmp_path)
    assert len(selected) == 2 and len(manual) == 1
