#!/usr/bin/env python3
"""Reproducible analytic resolution checks for Jaxion."""

from __future__ import annotations

import os

# JAX reads this setting during import. Keep it above every JAX/Jaxion import.
os.environ["JAX_ENABLE_X64"] = "true"
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.environ.get("TMPDIR", "/tmp"), "jaxion-matplotlib-cache"),
)

import argparse
import csv
import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
from matplotlib.figure import Figure

import jaxion
from jaxion.constants import constants
from jaxion.quantum import quantum_resolution_diagnostic

jax.config.update("jax_enable_x64", True)
matplotlib.rcParams["svg.hashsalt"] = "jaxion-resolution-convergence-v1"


DEFAULT_RESOLUTIONS = (16, 24, 32)
GAUSSIAN_WAVE_TOLERANCE = 1.0e-5
GAUSSIAN_DENSITY_TOLERANCE = 1.0e-5
JEANS_MODE_TOLERANCE = 1.0e-4
MASS_TOLERANCE = 2.0e-12
MIN_TEMPORAL_ORDER = 1.8
DIAGNOSTIC_CELLS_PER_WAVELENGTH = 2.5
DEFAULT_POWER_LIMIT = 1.0e-6


@dataclass(frozen=True)
class Result:
    case: str
    resolution: int
    dx: float
    end_time: float
    timesteps: int
    numerical: float
    analytic: float
    wave_relative_l2: float
    density_relative_l2: float
    mode_relative_error: float
    mass_relative_error: float
    unresolved_power_fraction: float
    unresolved_kinetic_fraction: float


def relative_l2(numerical: np.ndarray, analytic: np.ndarray) -> float:
    return float(
        np.linalg.norm((numerical - analytic).ravel())
        / np.linalg.norm(analytic.ravel())
    )


def simulation(
    resolution: int,
    *,
    box_size: float,
    end_time: float,
    gravity: bool,
    timesteps: int | None = None,
) -> jaxion.Simulation:
    safety_factor = 1.0
    if timesteps is not None:
        axion_mass = (
            1.0e-22 * constants["electron_volt"] / constants["speed_of_light"] ** 2
        )
        mass_per_hbar = axion_mass / constants["reduced_planck_constant"]
        dx = box_size / resolution
        safety_factor = (end_time / timesteps) * 6.0 / (mass_per_hbar * dx**2)
    params = {
        "physics": {
            "quantum": True,
            "gravity": gravity,
            "hydro": False,
            "particles": False,
            "cosmology": False,
            "external_potential": False,
        },
        "domain": {
            "box_size": box_size,
            "resolution_base": resolution,
            "resolution_multiplier": 1,
        },
        "time": {
            "start": 0.0,
            "end": end_time,
            "safety_factor": safety_factor,
            "adaptive": False,
        },
        "output": {
            "save": False,
            "num_checkpoints": 1,
        },
        "quantum": {
            # The analytic inputs are deliberately well below the Nyquist limit.
            "min_de_broglie_cells": None,
        },
    }
    return jaxion.Simulation(params)


def final_resolution_diagnostic(sim: jaxion.Simulation) -> tuple[float, float]:
    kx, ky, kz = sim.kgrid
    k_sq = kx**2 + ky**2 + kz**2
    cutoff_k_sq = (2.0 * jnp.pi / (DIAGNOSTIC_CELLS_PER_WAVELENGTH * sim.dx)) ** 2
    diagnostic = quantum_resolution_diagnostic(sim.state["psi"], k_sq, cutoff_k_sq)
    if not bool(diagnostic.finite):
        raise FloatingPointError("final spectral resolution diagnostic is nonfinite")
    return (
        float(diagnostic.unresolved_power_fraction),
        float(diagnostic.unresolved_kinetic_fraction),
    )


def run_gaussian(resolution: int) -> Result:
    """Evolve the exact free traveling Gaussian of Li, Hui & Bryan (2019)."""
    box_size = 16.0
    end_time = 0.05
    alpha = 1.0
    center = 0.5 * box_size

    sim = simulation(resolution, box_size=box_size, end_time=end_time, gravity=False)
    hbar_per_mass = 1.0 / float(sim.m_per_hbar)
    # Make the carrier phase periodic; the exponentially small Gaussian tails
    # then set the only infinite-line/periodic-domain mismatch.
    carrier_k = 2.0 * math.pi / box_size
    velocity = hbar_per_mass * carrier_k
    x = sim.grid[0]
    displacement = x - center
    psi_initial = jnp.exp(-(displacement**2) / (2.0 * alpha))
    psi_initial *= jnp.exp(1.0j * carrier_k * displacement)
    sim.state["psi"] = psi_initial

    mass_initial = float(jnp.mean(jnp.abs(psi_initial) ** 2))
    sim.run()
    psi_numerical = np.asarray(sim.state["psi"][:, 0, 0])

    x_host = np.asarray(x[:, 0, 0])
    width = alpha + 1.0j * hbar_per_mass * end_time
    translated = x_host - center - velocity * end_time
    psi_analytic = np.sqrt(alpha / width) * np.exp(
        -(translated**2) / (2.0 * width)
        + 1.0j * carrier_k * (x_host - center - 0.5 * velocity * end_time)
    )
    rho_numerical = np.abs(psi_numerical) ** 2
    rho_analytic = np.abs(psi_analytic) ** 2
    mass_final = float(jnp.mean(jnp.abs(sim.state["psi"]) ** 2))
    unresolved_power, unresolved_kinetic = final_resolution_diagnostic(sim)

    return Result(
        case="gaussian",
        resolution=resolution,
        dx=float(sim.dx),
        end_time=end_time,
        timesteps=sim.nt,
        numerical=float(np.max(rho_numerical)),
        analytic=float(np.max(rho_analytic)),
        wave_relative_l2=relative_l2(psi_numerical, psi_analytic),
        density_relative_l2=relative_l2(rho_numerical, rho_analytic),
        mode_relative_error=math.nan,
        mass_relative_error=abs(mass_final / mass_initial - 1.0),
        unresolved_power_fraction=unresolved_power,
        unresolved_kinetic_fraction=unresolved_kinetic,
    )


def jeans_parameters(sim: jaxion.Simulation) -> tuple[float, float, float]:
    """Return rho_bar, fundamental k, and k_J for one growing/one stable mode."""
    fundamental_k = 2.0 * math.pi / float(sim.box_size)
    jeans_k = 1.3 * fundamental_k
    gravitational_constant = constants["gravitational_constant"]
    background_density = jeans_k**4 / (
        16.0 * math.pi * gravitational_constant * float(sim.m_per_hbar) ** 2
    )
    return background_density, fundamental_k, jeans_k


def run_jeans(
    resolution: int,
    *,
    growing: bool,
    timesteps: int | None = None,
) -> Result:
    """Validate a linear Jeans eigenmode in a static periodic background."""
    box_size = 10.0
    end_time = 0.10
    epsilon = 1.0e-5
    sim = simulation(
        resolution,
        box_size=box_size,
        end_time=end_time,
        gravity=True,
        timesteps=timesteps,
    )
    background_density, fundamental_k, jeans_k = jeans_parameters(sim)
    mode_k = fundamental_k if growing else 2.0 * fundamental_k
    hbar_per_mass = 1.0 / float(sim.m_per_hbar)
    if growing:
        omega = 0.5 * hbar_per_mass * math.sqrt(jeans_k**4 - mode_k**4)
    else:
        omega = 0.5 * hbar_per_mass * math.sqrt(mode_k**4 - jeans_k**4)

    x = sim.grid[0]
    mode = jnp.cos(mode_k * x)
    imaginary_amplitude = (
        2.0 * float(sim.m_per_hbar) * omega * epsilon / mode_k**2 if growing else 0.0
    )
    sim.state["psi"] = jnp.sqrt(background_density) * (
        1.0 + epsilon * mode + 1.0j * imaginary_amplitude * mode
    )
    mass_initial = float(jnp.mean(jnp.abs(sim.state["psi"]) ** 2))
    sim.run()

    density = jnp.abs(sim.state["psi"]) ** 2
    density_contrast = density / jnp.mean(density) - 1.0
    # For rho/rho_bar - 1 = 2 epsilon cos(kx), this projection returns epsilon.
    numerical_amplitude = float(jnp.mean(density_contrast * mode))
    analytic_amplitude = epsilon * (
        math.exp(omega * end_time) if growing else math.cos(omega * end_time)
    )
    mass_final = float(jnp.mean(density))
    unresolved_power, unresolved_kinetic = final_resolution_diagnostic(sim)
    if timesteps is not None:
        case = "jeans_stable_temporal"
    else:
        case = "jeans_growing" if growing else "jeans_stable"

    return Result(
        case=case,
        resolution=resolution,
        dx=float(sim.dx),
        end_time=end_time,
        timesteps=sim.nt,
        numerical=numerical_amplitude,
        analytic=analytic_amplitude,
        wave_relative_l2=math.nan,
        density_relative_l2=math.nan,
        mode_relative_error=abs(numerical_amplitude / analytic_amplitude - 1.0),
        mass_relative_error=abs(mass_final / mass_initial - 1.0),
        unresolved_power_fraction=unresolved_power,
        unresolved_kinetic_fraction=unresolved_kinetic,
    )


def format_number(value: float) -> str:
    return "" if math.isnan(value) else f"{value:.12e}"


def write_csv(results: list[Result], path: Path) -> None:
    fieldnames = [
        "case",
        "resolution",
        "dx_kpc",
        "end_time_kpc_per_km_s",
        "timesteps",
        "numerical",
        "analytic",
        "wave_relative_l2",
        "density_relative_l2",
        "mode_relative_error",
        "mass_relative_error",
        "unresolved_power_fraction",
        "unresolved_kinetic_fraction",
        "temporal_order",
    ]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "case": result.case,
                    "resolution": result.resolution,
                    "dx_kpc": format_number(result.dx),
                    "end_time_kpc_per_km_s": format_number(result.end_time),
                    "timesteps": result.timesteps,
                    "numerical": format_number(result.numerical),
                    "analytic": format_number(result.analytic),
                    "wave_relative_l2": format_number(result.wave_relative_l2),
                    "density_relative_l2": format_number(result.density_relative_l2),
                    "mode_relative_error": format_number(result.mode_relative_error),
                    "mass_relative_error": format_number(result.mass_relative_error),
                    "unresolved_power_fraction": format_number(
                        result.unresolved_power_fraction
                    ),
                    "unresolved_kinetic_fraction": format_number(
                        result.unresolved_kinetic_fraction
                    ),
                    "temporal_order": format_number(
                        temporal_orders(results).get(result.timesteps, math.nan)
                        if result.case == "jeans_stable_temporal"
                        else math.nan
                    ),
                }
            )


def temporal_orders(results: list[Result]) -> dict[int, float]:
    selected = sorted(
        (result for result in results if result.case == "jeans_stable_temporal"),
        key=lambda result: result.timesteps,
    )
    orders: dict[int, float] = {}
    for coarse, fine in pairwise(selected):
        dt_ratio = fine.timesteps / coarse.timesteps
        error_ratio = coarse.mode_relative_error / fine.mode_relative_error
        orders[fine.timesteps] = math.log(error_ratio) / math.log(dt_ratio)
    return orders


def write_svg(results: list[Result], path: Path) -> None:
    figure = Figure(figsize=(12.8, 3.8))
    axes = figure.subplots(1, 3)
    gaussian = [result for result in results if result.case == "gaussian"]
    axes[0].loglog(
        [result.resolution for result in gaussian],
        [result.wave_relative_l2 for result in gaussian],
        "o-",
        label=r"$\psi$ relative $L_2$",
    )
    axes[0].loglog(
        [result.resolution for result in gaussian],
        [result.density_relative_l2 for result in gaussian],
        "s-",
        label=r"$\rho$ relative $L_2$",
    )
    axes[0].set(title="Traveling Gaussian", xlabel="linear resolution", ylabel="error")
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend()

    for case, marker, label in (
        ("jeans_stable", "o", "stable"),
        ("jeans_growing", "s", "growing"),
    ):
        selected = [result for result in results if result.case == case]
        axes[1].loglog(
            [result.resolution for result in selected],
            [result.mode_relative_error for result in selected],
            marker + "-",
            label=label,
        )
    axes[1].set(
        title="Linear Jeans spatial ladder",
        xlabel="linear resolution",
        ylabel="mode-amplitude relative error",
    )
    axes[1].grid(True, which="both", alpha=0.25)
    axes[1].legend()

    temporal = sorted(
        (result for result in results if result.case == "jeans_stable_temporal"),
        key=lambda result: result.timesteps,
    )
    if temporal:
        steps = [result.timesteps for result in temporal]
        errors = [result.mode_relative_error for result in temporal]
        axes[2].loglog(
            steps,
            errors,
            "^-",
            label="measured",
        )
        axes[2].loglog(
            steps,
            [errors[0] * (steps[0] / step) ** 2 for step in steps],
            ":",
            label=r"$\Delta t^2$ reference",
        )
    axes[2].set(
        title=r"Stable Jeans temporal ladder ($32^3$)",
        xlabel="number of time steps",
        ylabel="mode-amplitude relative error",
    )
    axes[2].grid(True, which="both", alpha=0.25)
    axes[2].legend()
    figure.tight_layout()
    figure.savefig(path, format="svg", metadata={"Date": None})


def acceptance_failures(results: list[Result]) -> list[str]:
    failures: list[str] = []
    by_case = {
        case: sorted(
            (result for result in results if result.case == case),
            key=lambda result: result.resolution,
        )
        for case in ("gaussian", "jeans_stable", "jeans_growing")
    }
    missing = [case for case, selected in by_case.items() if not selected]
    if missing:
        failures.append("missing cases: " + ", ".join(missing))
        return failures

    required_metrics = []
    for result in results:
        required_metrics.extend(
            (
                result.dx,
                result.end_time,
                result.numerical,
                result.analytic,
                result.mass_relative_error,
                result.unresolved_power_fraction,
                result.unresolved_kinetic_fraction,
            )
        )
        if result.case == "gaussian":
            required_metrics.extend(
                (result.wave_relative_l2, result.density_relative_l2)
            )
        else:
            required_metrics.append(result.mode_relative_error)
    if not all(math.isfinite(value) for value in required_metrics):
        failures.append("all required convergence metrics must be finite")

    finest_gaussian = by_case["gaussian"][-1]
    if finest_gaussian.wave_relative_l2 > GAUSSIAN_WAVE_TOLERANCE:
        failures.append(
            "Gaussian wave error "
            f"{finest_gaussian.wave_relative_l2:.3e} > "
            f"{GAUSSIAN_WAVE_TOLERANCE:.3e}"
        )
    if finest_gaussian.density_relative_l2 > GAUSSIAN_DENSITY_TOLERANCE:
        failures.append(
            "Gaussian density error "
            f"{finest_gaussian.density_relative_l2:.3e} > "
            f"{GAUSSIAN_DENSITY_TOLERANCE:.3e}"
        )
    for case in ("jeans_stable", "jeans_growing"):
        finest = by_case[case][-1]
        if finest.mode_relative_error > JEANS_MODE_TOLERANCE:
            failures.append(
                f"{case} mode error {finest.mode_relative_error:.3e} > "
                f"{JEANS_MODE_TOLERANCE:.3e}"
            )
    maximum_mass_error = max(result.mass_relative_error for result in results)
    if maximum_mass_error > MASS_TOLERANCE:
        failures.append(f"mass error {maximum_mass_error:.3e} > {MASS_TOLERANCE:.3e}")

    for case, metric in (
        ("gaussian", lambda result: result.density_relative_l2),
        ("jeans_stable", lambda result: result.mode_relative_error),
        ("jeans_growing", lambda result: result.mode_relative_error),
    ):
        selected = by_case[case]
        if any(metric(fine) >= metric(coarse) for coarse, fine in pairwise(selected)):
            failures.append(f"{case} did not improve at every spatial refinement")
    gaussian = by_case["gaussian"]
    if gaussian[0].unresolved_power_fraction <= DEFAULT_POWER_LIMIT:
        failures.append("coarsest Gaussian did not exercise the default guard limit")
    if gaussian[-1].unresolved_power_fraction > DEFAULT_POWER_LIMIT:
        failures.append("finest Gaussian did not clear the default guard limit")
    orders = temporal_orders(results)
    if not orders:
        failures.append("missing fixed-grid Jeans temporal ladder")
    elif not all(math.isfinite(order) for order in orders.values()):
        failures.append("all Jeans temporal orders must be finite")
    elif min(orders.values()) < MIN_TEMPORAL_ORDER:
        failures.append(
            f"minimum Jeans temporal order {min(orders.values()):.3f} < "
            f"{MIN_TEMPORAL_ORDER:.3f}"
        )
    return failures


def parse_resolutions(value: str) -> tuple[int, ...]:
    try:
        resolutions = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("use comma-separated integers") from error
    if not resolutions or any(value < 8 or value % 2 for value in resolutions):
        raise argparse.ArgumentTypeError("resolutions must be even integers >= 8")
    if len(set(resolutions)) != len(resolutions):
        raise argparse.ArgumentTypeError("resolutions must be unique")
    return tuple(sorted(resolutions))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run exact Gaussian and linear Jeans convergence ladders."
    )
    parser.add_argument(
        "--resolutions",
        type=parse_resolutions,
        default=DEFAULT_RESOLUTIONS,
        help="comma-separated even linear resolutions (default: 16,24,32)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).with_name("results"),
        help="directory for convergence.csv and convergence.svg",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit nonzero unless documented acceptance metrics pass",
    )
    parser.add_argument(
        "--skip-temporal",
        action="store_true",
        help="skip the fixed-32^3 Jeans timestep ladder (incompatible with --check)",
    )
    args = parser.parse_args()
    if args.check and args.skip_temporal:
        parser.error("--check requires the fixed-grid temporal ladder")
    if args.check and len(args.resolutions) < 3:
        parser.error("--check requires at least three spatial resolutions")

    cases: tuple[tuple[str, Callable[[int], Result]], ...] = (
        ("gaussian", run_gaussian),
        ("jeans_stable", lambda resolution: run_jeans(resolution, growing=False)),
        ("jeans_growing", lambda resolution: run_jeans(resolution, growing=True)),
    )
    results: list[Result] = []
    for resolution in args.resolutions:
        for name, run_case in cases:
            print(f"running {name} at {resolution}^3", flush=True)
            result = run_case(resolution)
            results.append(result)
            error = (
                result.density_relative_l2
                if name == "gaussian"
                else result.mode_relative_error
            )
            print(
                f"  nt={result.timesteps}, error={error:.6e}, "
                f"mass_error={result.mass_relative_error:.3e}",
                flush=True,
            )

    if not args.skip_temporal:
        for timesteps in (15, 30, 60, 120):
            print(
                f"running jeans_stable temporal at 32^3 with nt={timesteps}",
                flush=True,
            )
            result = run_jeans(32, growing=False, timesteps=timesteps)
            results.append(result)
            print(
                f"  error={result.mode_relative_error:.6e}, "
                f"mass_error={result.mass_relative_error:.3e}",
                flush=True,
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "convergence.csv"
    svg_path = args.output_dir / "convergence.svg"
    write_csv(results, csv_path)
    write_svg(results, svg_path)
    print(f"wrote {csv_path}")
    print(f"wrote {svg_path}")

    failures = acceptance_failures(results)
    if failures:
        print("acceptance: FAIL")
        for failure in failures:
            print(f"  - {failure}")
        return 1 if args.check else 0
    print("acceptance: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
