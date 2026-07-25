#!/usr/bin/env python3
"""Generate an independent soliton mapping convergence ladder."""

from __future__ import annotations

import os

os.environ["JAX_ENABLE_X64"] = "true"
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.environ.get("TMPDIR", "/tmp"), "jaxion-matplotlib-cache"),
)

import argparse
import csv
import math
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure

if __package__:
    from .soliton_ground_state import (
        m_per_hbar_from_m22,
        map_ground_state_to_grid,
        soliton_metrics,
        solve_dimensionless_ground_state,
    )
else:
    from soliton_ground_state import (
        m_per_hbar_from_m22,
        map_ground_state_to_grid,
        soliton_metrics,
        solve_dimensionless_ground_state,
    )

matplotlib.rcParams["svg.hashsalt"] = "jaxion-soliton-reference-v1"

DEFAULT_RESOLUTIONS = (32, 64, 128)
MAX_BVP_RESIDUAL = 1.0e-8
MAX_FINE_MASS_ERROR = 2.0e-4
MAX_FINE_CORE_ERROR = 1.0e-2
MAX_FINE_CENTRAL_DENSITY_ERROR = 1.0e-2


@dataclass(frozen=True)
class SolitonResult:
    resolution: int
    dx: float
    cells_per_core_radius: float
    mass_relative_error: float
    core_radius_relative_error: float
    central_density_relative_error: float
    virial_residual: float
    unresolved_power_fraction: float
    unresolved_kinetic_fraction: float


def spectral_fractions(psi, dx: float, cells_per_wavelength: float = 2.5):
    """Return NumPy equivalents of the runtime guard's two spectral metrics."""
    import numpy as np

    n = psi.shape[0]
    wave_numbers = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    kx, ky, kz = np.meshgrid(wave_numbers, wave_numbers, wave_numbers, indexing="ij")
    k_squared = kx**2 + ky**2 + kz**2
    cutoff_squared = (2.0 * np.pi / (cells_per_wavelength * dx)) ** 2
    amplitude = np.abs(np.fft.fftn(psi))
    scale = np.max(amplitude)
    power = (amplitude / scale) ** 2 if scale > 0.0 else np.zeros_like(amplitude)
    unresolved = k_squared >= cutoff_squared
    power_fraction = np.sum(power[unresolved]) / np.sum(power)
    kinetic_power = k_squared * power
    kinetic_fraction = np.sum(kinetic_power[unresolved]) / np.sum(kinetic_power)
    return float(power_fraction), float(kinetic_fraction)


def run_ladder(resolutions: tuple[int, ...]) -> tuple[list[SolitonResult], float]:
    profile = solve_dimensionless_ground_state()
    results = []
    for resolution in resolutions:
        print(f"mapping independent soliton at {resolution}^3", flush=True)
        grid = map_ground_state_to_grid(resolution, profile=profile)
        metrics = soliton_metrics(
            grid.psi,
            grid.box_size,
            m_per_hbar_from_m22(1.0),
        )
        power_fraction, kinetic_fraction = spectral_fractions(grid.psi, grid.dx)
        results.append(
            SolitonResult(
                resolution=resolution,
                dx=grid.dx,
                cells_per_core_radius=grid.core_radius / grid.dx,
                mass_relative_error=abs(metrics["mass"] / grid.physical_mass - 1.0),
                core_radius_relative_error=abs(
                    metrics["core_radius"] / grid.core_radius - 1.0
                ),
                central_density_relative_error=abs(
                    metrics["central_density"] / grid.central_density - 1.0
                ),
                virial_residual=metrics["virial_residual"],
                unresolved_power_fraction=power_fraction,
                unresolved_kinetic_fraction=kinetic_fraction,
            )
        )
    return results, profile.residual_rms


def write_csv(results: list[SolitonResult], bvp_residual: float, path: Path) -> None:
    fields = ["bvp_residual_rms", *SolitonResult.__dataclass_fields__]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for result in results:
            row = {
                name: (
                    result.resolution
                    if name == "resolution"
                    else f"{getattr(result, name):.12e}"
                )
                for name in SolitonResult.__dataclass_fields__
            }
            row["bvp_residual_rms"] = f"{bvp_residual:.12e}"
            writer.writerow(row)


def write_svg(results: list[SolitonResult], path: Path) -> None:
    figure = Figure(figsize=(8.6, 3.8))
    axes = figure.subplots(1, 2)
    resolutions = [result.resolution for result in results]
    for name, marker, label in (
        ("mass_relative_error", "o", "mass"),
        ("core_radius_relative_error", "s", "half-density radius"),
        ("central_density_relative_error", "^", "central density"),
    ):
        axes[0].loglog(
            resolutions,
            [getattr(result, name) for result in results],
            marker + "-",
            label=label,
        )
    axes[0].set(
        title="Independent soliton mapping",
        xlabel="linear resolution",
        ylabel="relative discretization error",
    )
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend()

    axes[1].semilogy(
        resolutions,
        [result.unresolved_power_fraction for result in results],
        "o-",
        label="unresolved power",
    )
    axes[1].semilogy(
        resolutions,
        [result.unresolved_kinetic_fraction for result in results],
        "s-",
        label="unresolved kinetic weight",
    )
    axes[1].axhline(1.0e-6, color="black", linestyle=":", label="default power limit")
    axes[1].set(
        title="2.5-cell spectral guard",
        xlabel="linear resolution",
        ylabel="fraction",
    )
    axes[1].grid(True, which="both", alpha=0.25)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path, format="svg", metadata={"Date": None})


def acceptance_failures(results: list[SolitonResult], bvp_residual: float) -> list[str]:
    results = sorted(results, key=lambda result: result.resolution)
    failures = []
    all_metrics = [
        bvp_residual,
        *(
            value
            for result in results
            for name, value in result.__dict__.items()
            if name != "resolution"
        ),
    ]
    if not all(math.isfinite(value) for value in all_metrics):
        failures.append("all BVP and mapping metrics must be finite")
    if bvp_residual > MAX_BVP_RESIDUAL:
        failures.append(f"BVP residual {bvp_residual:.3e} > {MAX_BVP_RESIDUAL:.3e}")
    if len(results) < 3:
        return [*failures, "soliton convergence check requires at least 3 resolutions"]
    finest = results[-1]
    limits = (
        ("mass", finest.mass_relative_error, MAX_FINE_MASS_ERROR),
        ("core radius", finest.core_radius_relative_error, MAX_FINE_CORE_ERROR),
        (
            "central density",
            finest.central_density_relative_error,
            MAX_FINE_CENTRAL_DENSITY_ERROR,
        ),
    )
    for name, value, limit in limits:
        if value > limit:
            failures.append(f"fine {name} error {value:.3e} > {limit:.3e}")
    for name in (
        "mass_relative_error",
        "core_radius_relative_error",
        "central_density_relative_error",
        "unresolved_power_fraction",
        "unresolved_kinetic_fraction",
    ):
        values = [getattr(result, name) for result in results]
        if any(fine >= coarse for coarse, fine in pairwise(values)):
            failures.append(f"{name} did not improve at every spatial refinement")
    return failures


def parse_resolutions(value: str) -> tuple[int, ...]:
    try:
        resolutions = tuple(sorted(int(item) for item in value.split(",")))
    except ValueError as error:
        raise argparse.ArgumentTypeError("use comma-separated integers") from error
    if len(resolutions) < 3 or any(item < 16 or item % 2 for item in resolutions):
        raise argparse.ArgumentTypeError(
            "provide at least three even resolutions >= 16"
        )
    if len(set(resolutions)) != len(resolutions):
        raise argparse.ArgumentTypeError("resolutions must be unique")
    return resolutions


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check an independent radial soliton mapped to refined cubes."
    )
    parser.add_argument(
        "--resolutions",
        type=parse_resolutions,
        default=DEFAULT_RESOLUTIONS,
        help="comma-separated even linear resolutions (default: 32,64,128)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).with_name("results"),
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    results, residual = run_ladder(args.resolutions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "soliton_reference.csv"
    svg_path = args.output_dir / "soliton_reference.svg"
    write_csv(results, residual, csv_path)
    write_svg(results, svg_path)
    print(f"wrote {csv_path}")
    print(f"wrote {svg_path}")
    failures = acceptance_failures(results, residual)
    if failures:
        print("acceptance: FAIL")
        for failure in failures:
            print(f"  - {failure}")
        return 1 if args.check else 0
    print("acceptance: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
