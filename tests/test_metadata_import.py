import subprocess
import sys


def test_preflight_does_not_initialize_inference_libraries():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import src.analysis_preflight; assert 'torch' not in sys.modules",
        ],
        capture_output=True,
        check=False,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
