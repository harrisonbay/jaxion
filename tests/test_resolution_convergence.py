import csv
import math
import os
import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).parents[1]
SUBPROCESS_ENV = {
    **os.environ,
    "PYTHONPATH": str(REPOSITORY_ROOT),
}


def run_check(script: str, output_dir: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            script,
            "--check",
            "--output-dir",
            str(output_dir),
        ],
        cwd=REPOSITORY_ROOT,
        env=SUBPROCESS_ENV,
        check=False,
        capture_output=True,
        text=True,
    )


def assert_finite_csv(path: Path) -> None:
    with path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert rows
    for row in rows:
        for key, value in row.items():
            if key == "case" or value == "":
                continue
            assert math.isfinite(float(value)), (key, value)


def test_fast_analytic_resolution_ladders_pass(tmp_path):
    completed = run_check(
        "examples/resolution_convergence/run.py",
        tmp_path,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "acceptance: PASS" in completed.stdout
    assert_finite_csv(tmp_path / "convergence.csv")
    assert "<svg" in (tmp_path / "convergence.svg").read_text(encoding="utf-8")


def test_independent_soliton_mapping_ladder_passes(tmp_path):
    completed = run_check(
        "examples/resolution_convergence/run_soliton_reference.py",
        tmp_path,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "acceptance: PASS" in completed.stdout
    assert_finite_csv(tmp_path / "soliton_reference.csv")
    assert "<svg" in (tmp_path / "soliton_reference.svg").read_text(encoding="utf-8")


def test_soliton_cli_can_start_from_repository_root():
    completed = subprocess.run(
        [
            sys.executable,
            "examples/resolution_convergence/run_soliton_reference.py",
            "--help",
        ],
        cwd=REPOSITORY_ROOT,
        env=SUBPROCESS_ENV,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
