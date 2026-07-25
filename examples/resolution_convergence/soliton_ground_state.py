"""Independent stationary-soliton reference for resolution studies.

This module deliberately does not use Jaxion's empirical soliton initializer.
It solves the spherically symmetric, dimensionless Schrödinger--Poisson
eigenproblem with :func:`scipy.integrate.solve_bvp` and then applies the exact
scaling symmetry of the equations to obtain a field in Jaxion's physical units.

For ``q(x) exp(-i gamma tau)`` the dimensionless equations used here are

    q'' + 2 q'/x = 2 (U - gamma) q,
    U'' + 2 U'/x = 4 pi q**2.

The normalization ``q(0)=1`` selects one member of the scaling family; a
requested half-density radius selects its physical scale.  The equations and
their solitonic ground states are standard in fuzzy-dark-matter calculations;
see Schive et al., Phys. Rev. Lett. 113, 261302 (2014),
doi:10.1103/PhysRevLett.113.261302, and the pseudo-spectral convergence
discussion in Edwards et al., JCAP 10 (2018) 027,
doi:10.1088/1475-7516/2018/10/027.

The public functions are intended for a separate N=32/64/128 harness:

* :func:`solve_dimensionless_ground_state` builds the independent radial BVP.
* :func:`map_ground_state_to_grid` maps it to a cell-centred periodic cube.
* :func:`fixed_dt_simulation_parameters` returns Jaxion parameters with the
  same requested physical ``dt`` at every resolution.
* :func:`soliton_metrics` reports mass, core radius, central density and virial
  residual.
* :func:`compare_fields` reports phase-aligned wavefunction and density errors
  inside three core radii.

SciPy is used only by this benchmark module and is therefore an example-time
dependency rather than a runtime dependency of the ``jaxion`` package.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_bvp, trapezoid
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from jaxion.constants import constants


@dataclass(frozen=True)
class RadialGroundState:
    """Numerical dimensionless ground state and its scale-free observables."""

    radius: np.ndarray
    amplitude: np.ndarray
    potential: np.ndarray
    eigenvalue: float
    half_density_radius: float
    dimensionless_mass: float
    residual_rms: float


@dataclass(frozen=True)
class GridGroundState:
    """A radial ground state mapped to one Jaxion cell-centred cube."""

    psi: np.ndarray
    radius: np.ndarray
    box_size: float
    dx: float
    core_radius: float
    radial_scale: float
    time_scale: float
    physical_mass: float
    central_density: float
    angular_frequency: float


def _initial_guess(radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a nodeless seed and a negative-potential seed for ``solve_bvp``."""
    amplitude = np.exp(-radius)
    amplitude_prime = -amplitude
    potential = -4.0 * np.pi / (1.0 + radius)
    potential -= potential[-1]
    potential_prime = 4.0 * np.pi / (1.0 + radius) ** 2
    return (
        np.vstack((amplitude, amplitude_prime, potential, potential_prime)),
        np.asarray([-1.0]),
    )


@lru_cache(maxsize=8)
def solve_dimensionless_ground_state(
    outer_radius: float = 15.0,
    mesh_points: int = 800,
    tolerance: float = 1.0e-8,
) -> RadialGroundState:
    """Solve the isolated, nodeless radial Schrödinger--Poisson eigenproblem.

    The origin is replaced by a very small positive radius and regular Taylor
    conditions are imposed there. At the outer boundary the wavefunction and
    the potential's temporary solve gauge are set to zero; the returned
    potential and eigenvalue are shifted to the isolated
    ``U(infinity)=0`` gauge. ``outer_radius=15`` makes the decaying tail
    negligible while keeping the collocation problem well conditioned.

    Returns
    -------
    RadialGroundState
        Dense radial samples, eigenvalue, half-density radius, mass integral,
        and an RMS differential-equation residual.
    """
    if outer_radius <= 5.0:
        raise ValueError("outer_radius must be greater than 5")
    if mesh_points < 100:
        raise ValueError("mesh_points must be at least 100")
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")

    epsilon = min(1.0e-5, outer_radius / (mesh_points * 100.0))
    radius = np.geomspace(epsilon, outer_radius, mesh_points)
    guess, eigenvalue_guess = _initial_guess(radius)

    def equations(x, y, eigenvalue):
        q, q_prime, potential, potential_prime = y
        gamma = eigenvalue[0]
        return np.vstack(
            (
                q_prime,
                2.0 * (potential - gamma) * q - 2.0 * q_prime / x,
                potential_prime,
                4.0 * np.pi * q**2 - 2.0 * potential_prime / x,
            )
        )

    def boundary_conditions(y_inner, y_outer, eigenvalue):
        gamma = eigenvalue[0]
        q, q_prime, potential, potential_prime = y_inner
        return np.asarray(
            (
                q - 1.0,
                q_prime - (2.0 / 3.0) * (potential - gamma) * epsilon,
                potential_prime - (4.0 * np.pi / 3.0) * q**2 * epsilon,
                y_outer[0],
                y_outer[2],
            )
        )

    solution = solve_bvp(
        equations,
        boundary_conditions,
        radius,
        guess,
        p=eigenvalue_guess,
        tol=tolerance,
        max_nodes=50_000,
        verbose=0,
    )
    if not solution.success:
        raise RuntimeError(f"ground-state BVP failed: {solution.message}")

    dense_radius = np.concatenate(
        ([0.0], np.geomspace(epsilon, outer_radius, 4 * mesh_points))
    )
    dense_values = solution.sol(np.maximum(dense_radius, epsilon))
    amplitude = dense_values[0]
    potential = dense_values[2]
    amplitude[0] = 1.0
    potential[0] = potential[1]
    if np.min(amplitude[:-1]) < -1.0e-7:
        raise RuntimeError(
            "BVP converged to a nodal excited state, not the ground state"
        )

    amplitude_spline = CubicSpline(dense_radius, amplitude)
    half_density_radius = brentq(
        lambda x: amplitude_spline(x) ** 2 - 0.5,
        0.0,
        outer_radius,
    )
    dimensionless_mass = (
        4.0 * np.pi * trapezoid(amplitude**2 * dense_radius**2, dense_radius)
    )
    # solve_bvp reports normalized RMS defects over mesh intervals. Evaluating
    # its collocation spline derivative at those same nodes would instead
    # produce a nearly tautological machine-precision residual.
    residual_rms = float(np.sqrt(np.mean(solution.rms_residuals**2)))

    # The solve uses U(R)=0 for numerical conditioning. Outside the source,
    # U=-M/r in the isolated U(infinity)=0 gauge, so shift U and gamma by
    # -M/R. The differential equations depend only on U-gamma.
    gauge_shift = dimensionless_mass / outer_radius
    potential -= gauge_shift
    eigenvalue = float(solution.p[0] - gauge_shift)

    return RadialGroundState(
        radius=dense_radius,
        amplitude=amplitude,
        potential=potential,
        eigenvalue=eigenvalue,
        half_density_radius=float(half_density_radius),
        dimensionless_mass=float(dimensionless_mass),
        residual_rms=residual_rms,
    )


def m_per_hbar_from_m22(m_22: float) -> float:
    """Return Jaxion's ``m / hbar`` in ``(kpc km/s)^-1``."""
    if not np.isfinite(m_22) or m_22 <= 0.0:
        raise ValueError("m_22 must be finite and positive")
    particle_mass = (
        m_22 * 1.0e-22 * constants["electron_volt"] / constants["speed_of_light"] ** 2
    )
    return particle_mass / constants["reduced_planck_constant"]


def map_ground_state_to_grid(
    resolution: int,
    *,
    profile: RadialGroundState | None = None,
    box_size: float = 12.0,
    core_radius: float = 1.0,
    m_22: float = 1.0,
) -> GridGroundState:
    """Map the radial eigenstate to a centred, cell-centred Jaxion cube.

    ``core_radius`` is the half-central-density radius.  A box at least
    10--12 core radii wide is recommended to suppress interaction with
    periodic images.  At N=32, 64, 128 and the defaults, the core spans about
    2.7, 5.3 and 10.7 cells respectively; the coarse member is intentionally
    under-resolved so the refinement study has a meaningful failure regime.
    """
    if (
        isinstance(resolution, bool)
        or not isinstance(resolution, (int, np.integer))
        or resolution < 8
    ):
        raise ValueError("resolution must be an integer of at least 8")
    if box_size <= 0.0 or core_radius <= 0.0:
        raise ValueError("box_size and core_radius must be positive")
    if box_size < 8.0 * core_radius:
        raise ValueError("box_size must be at least eight core radii")

    profile = profile or solve_dimensionless_ground_state()
    gravitational_constant = constants["gravitational_constant"]
    mass_per_hbar = m_per_hbar_from_m22(m_22)
    radial_scale = core_radius / profile.half_density_radius
    density_scale = 1.0 / (gravitational_constant * mass_per_hbar**2 * radial_scale**4)
    time_scale = mass_per_hbar * radial_scale**2

    dx = box_size / resolution
    coordinate = (np.arange(resolution) + 0.5) * dx - 0.5 * box_size
    xx, yy, zz = np.meshgrid(coordinate, coordinate, coordinate, indexing="ij")
    radius = np.sqrt(xx**2 + yy**2 + zz**2)
    dimensionless_radius = radius / radial_scale
    amplitude = np.interp(
        dimensionless_radius,
        profile.radius,
        profile.amplitude,
        left=1.0,
        right=0.0,
    )
    psi = np.sqrt(density_scale) * amplitude.astype(complex)

    physical_mass = profile.dimensionless_mass / (
        gravitational_constant * mass_per_hbar**2 * radial_scale
    )
    return GridGroundState(
        psi=psi,
        radius=radius,
        box_size=box_size,
        dx=dx,
        core_radius=core_radius,
        radial_scale=radial_scale,
        time_scale=time_scale,
        physical_mass=physical_mass,
        central_density=density_scale,
        angular_frequency=profile.eigenvalue / time_scale,
    )


def fixed_dt_simulation_parameters(
    resolution: int,
    dt: float,
    n_steps: int,
    *,
    box_size: float = 12.0,
    m_22: float = 1.0,
) -> dict:
    """Return parameters that make Jaxion use the requested fixed physical dt.

    Jaxion's kinetic step estimate is
    ``dt_kin = safety_factor * (m/hbar) * dx**2 / 6``.  Choosing the safety
    factor below makes ``dt_kin == dt`` at every N, cleanly separating temporal
    from spatial refinement.  Callers should verify ``sim.nt == n_steps``.
    """
    if dt <= 0.0 or not np.isfinite(dt):
        raise ValueError("dt must be finite and positive")
    if (
        isinstance(n_steps, bool)
        or not isinstance(n_steps, (int, np.integer))
        or n_steps <= 0
    ):
        raise ValueError("n_steps must be a positive integer")
    dx = box_size / resolution
    safety_factor = 6.0 * dt / (m_per_hbar_from_m22(m_22) * dx**2)
    return {
        "physics": {"quantum": True, "gravity": True},
        "domain": {
            "box_size": box_size,
            "resolution_base": resolution,
            "resolution_multiplier": 1,
        },
        "time": {
            "start": 0.0,
            "end": dt * n_steps,
            "safety_factor": safety_factor,
        },
        "output": {"save": False, "num_checkpoints": 1},
        "quantum": {"m_22": m_22},
    }


def phase_align(reference: np.ndarray, candidate: np.ndarray, mask=None) -> np.ndarray:
    """Remove the single physically irrelevant global phase from ``candidate``."""
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    if reference.shape != candidate.shape:
        raise ValueError("reference and candidate must have the same shape")
    if mask is None:
        mask = np.ones(reference.shape, dtype=bool)
    overlap = np.vdot(reference[mask], candidate[mask])
    if overlap == 0.0:
        raise ValueError("cannot phase-align fields with zero overlap")
    return candidate * np.exp(-1.0j * np.angle(overlap))


def _centre_value(field: np.ndarray) -> float:
    """Trilinearly interpolate an even, cell-centred cube to its centre."""
    n = field.shape[0]
    lo = n // 2 - 1
    hi = n // 2
    return float(np.mean(field[np.ix_([lo, hi], [lo, hi], [lo, hi])]))


def _axis_average(field: np.ndarray, radius: float, dx: float) -> float:
    """Trilinearly sample and average the six coordinate-axis directions."""
    n = field.shape[0]
    centre_index = 0.5 * (n - 1)
    offset = radius / dx
    samples = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            position = np.full(3, centre_index)
            position[axis] += sign * offset
            lower = np.floor(position).astype(int)
            fraction = position - lower
            value = 0.0
            for bits in np.ndindex(2, 2, 2):
                index = lower + np.asarray(bits)
                weight = np.prod(np.where(np.asarray(bits), fraction, 1.0 - fraction))
                value += weight * field[tuple(index)]
            samples.append(value)
    return float(np.mean(samples))


def measured_core_radius(density: np.ndarray, box_size: float) -> float:
    """Measure the half-central-density radius from six-axis interpolation."""
    density = np.asarray(density, dtype=float)
    if density.ndim != 3 or len(set(density.shape)) != 1:
        raise ValueError("density must be a cubic three-dimensional array")
    dx = box_size / density.shape[0]
    central_density = _centre_value(density)
    target = 0.5 * central_density
    radii = np.linspace(0.0, 0.45 * box_size, 256)
    profile = np.asarray(
        [central_density if r == 0.0 else _axis_average(density, r, dx) for r in radii]
    )
    crossings = np.flatnonzero(profile <= target)
    if not len(crossings):
        return float("nan")
    upper = int(crossings[0])
    if upper == 0:
        return 0.0
    return float(
        brentq(
            lambda r: _axis_average(density, r, dx) - target,
            radii[upper - 1],
            radii[upper],
        )
    )


def soliton_metrics(
    psi: np.ndarray,
    box_size: float,
    m_per_hbar: float,
    *,
    gravitational_constant: float = constants["gravitational_constant"],
) -> dict[str, float]:
    """Measure mass, core structure, energy and the stationary virial residual.

    The periodic spectral conventions match Jaxion: the zero Fourier mode of
    the potential is set to zero.  Because potential energy is gauge-dependent
    for a nonzero total mass in a periodic box, the virial diagnostic uses the
    gauge-invariant gravitational virial
    ``W_vir = -integral(rho r . grad(Phi))`` and reports
    ``(2 K + W_vir) / |W_vir|``, with
    ``K=integral(|grad psi|^2)/(2 (m/hbar)^2)`` and
    the ordinary potential energy also returned as
    ``W=integral(rho Phi)/2``.  A finite periodic box and interpolation of an
    isolated BVP introduce a nonzero virial baseline; increase box padding to
    distinguish it from spatial-discretization error.
    """
    psi = np.asarray(psi, dtype=complex)
    if psi.ndim != 3 or len(set(psi.shape)) != 1:
        raise ValueError("psi must be a cubic three-dimensional array")
    n = psi.shape[0]
    dx = box_size / n
    density = np.abs(psi) ** 2
    mass = float(np.sum(density) * dx**3)

    wave_numbers = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    kx, ky, kz = np.meshgrid(wave_numbers, wave_numbers, wave_numbers, indexing="ij")
    k_squared = kx**2 + ky**2 + kz**2
    psi_hat = np.fft.fftn(psi)
    gradient_squared_integral = dx**3 / n**3 * np.sum(k_squared * np.abs(psi_hat) ** 2)
    kinetic_energy = float(np.real(gradient_squared_integral) / (2.0 * m_per_hbar**2))

    density_hat = np.fft.fftn(density - np.mean(density))
    potential_hat = np.zeros_like(density_hat, dtype=complex)
    nonzero = k_squared > 0.0
    potential_hat[nonzero] = (
        -4.0
        * np.pi
        * gravitational_constant
        * density_hat[nonzero]
        / k_squared[nonzero]
    )
    potential = np.fft.ifftn(potential_hat).real
    potential_energy = float(0.5 * np.sum(density * potential) * dx**3)
    potential_gradient = tuple(
        np.fft.ifftn(1.0j * component * potential_hat).real
        for component in (kx, ky, kz)
    )
    coordinate = (np.arange(n) + 0.5) * dx - 0.5 * box_size
    xx, yy, zz = np.meshgrid(coordinate, coordinate, coordinate, indexing="ij")
    gravitational_virial = float(
        -np.sum(
            density
            * (
                xx * potential_gradient[0]
                + yy * potential_gradient[1]
                + zz * potential_gradient[2]
            )
        )
        * dx**3
    )
    virial_residual = float(
        (2.0 * kinetic_energy + gravitational_virial) / abs(gravitational_virial)
    )

    return {
        "mass": mass,
        "core_radius": measured_core_radius(density, box_size),
        "central_density": _centre_value(density),
        "kinetic_energy": kinetic_energy,
        "potential_energy": potential_energy,
        "gravitational_virial": gravitational_virial,
        "total_energy": kinetic_energy + potential_energy,
        "virial_residual": virial_residual,
    }


def compare_fields(
    reference: np.ndarray,
    candidate: np.ndarray,
    radius: np.ndarray,
    core_radius: float,
) -> dict[str, float]:
    """Return phase-aligned relative errors inside ``r <= 3 core_radius``."""
    mask = np.asarray(radius) <= 3.0 * core_radius
    aligned = phase_align(reference, candidate, mask)
    reference_norm = np.linalg.norm(reference[mask])
    reference_density = np.abs(reference[mask]) ** 2
    wave_error = np.linalg.norm(aligned[mask] - reference[mask]) / reference_norm
    density_error = np.linalg.norm(
        np.abs(aligned[mask]) ** 2 - reference_density
    ) / np.linalg.norm(reference_density)
    return {
        "phase_aligned_psi_l2": float(wave_error),
        "density_l2": float(density_error),
        "global_phase": float(np.angle(np.vdot(reference[mask], candidate[mask]))),
    }


def self_check() -> dict[str, float]:
    """Run a CPU-only BVP/mapping sanity check without evolving Jaxion."""
    profile = solve_dimensionless_ground_state()
    grid = map_ground_state_to_grid(32, profile=profile)
    metrics = soliton_metrics(
        grid.psi,
        grid.box_size,
        m_per_hbar_from_m22(1.0),
    )
    if profile.eigenvalue >= 0.0:
        raise AssertionError("the bound-state eigenvalue must be negative")
    if profile.residual_rms > 1.0e-5:
        raise AssertionError("radial BVP residual is unexpectedly large")
    if not np.isfinite(metrics["virial_residual"]):
        raise AssertionError("virial metric is not finite")
    if abs(metrics["mass"] / grid.physical_mass - 1.0) > 1.0e-3:
        raise AssertionError("mapped-grid mass does not match the radial mass")
    if abs(metrics["core_radius"] / grid.core_radius - 1.0) > 5.0e-2:
        raise AssertionError("mapped-grid half-density radius is inconsistent")
    if abs(metrics["virial_residual"]) > 1.0e-1:
        raise AssertionError("mapped ground state has a large virial residual")
    return {
        "eigenvalue": profile.eigenvalue,
        "dimensionless_mass": profile.dimensionless_mass,
        "dimensionless_half_density_radius": profile.half_density_radius,
        "bvp_residual_rms": profile.residual_rms,
        **metrics,
    }


if __name__ == "__main__":
    for name, value in self_check().items():
        print(f"{name}: {value:.12g}")
