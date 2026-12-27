"""Run declarative tests without importing standalone video-inference scripts."""

import argparse
import ast
from pathlib import Path


def automated_modules(directory):
    selected, manual = [], []
    for path in sorted(Path(directory).glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        tests = any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test_")
            or isinstance(node, ast.ClassDef)
            and node.name.startswith("Test")
            for node in tree.body
        )
        (selected if tests else manual).append(str(path))
    return selected, manual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    args, pytest_args = parser.parse_known_args()
    selected, manual = automated_modules(Path(__file__).resolve().parents[1] / "tests")
    print(f"{len(selected)} automated modules; {len(manual)} manual scripts excluded")
    if args.list:
        print("\n".join(selected))
        return 0
    import pytest

    return pytest.main([*selected, *pytest_args])


if __name__ == "__main__":
    raise SystemExit(main())
