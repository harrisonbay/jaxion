import jax.numpy as jnp
import pytest

import jaxion
from jaxion.quantum import (
    QuantumResolutionDiagnostic,
    quantum_drift,
    quantum_drift_with_resolution,
    quantum_resolution_diagnostic,
)


def simulation_params(**sections):
    params = {
        "domain": {"resolution_base": 2, "box_size": 1.0},
        "time": {"start": 0.0, "end": 1.0e-4},
        "output": {"save": False, "num_checkpoints": 1},
    }
    for section, values in sections.items():
        params.setdefault(section, {}).update(values)
    return params


def set_step_count(sim, count):
    dt_kin = sim.params["time"]["safety_factor"] * (sim.m_per_hbar / 6.0) * sim.dx**2
    sim.params["time"]["end"] = count * dt_kin


def test_spectral_guard_detects_short_wavelength_power():
    sim = jaxion.Simulation(simulation_params(domain={"resolution_base": 8}))
    grid_index = jnp.indices(sim.shape)
    resolved = jnp.exp(2.0j * jnp.pi * grid_index[0] / sim.resolution)
    underresolved = (-1.0) ** grid_index[0]
    standing_wave = jnp.sin(2.0 * jnp.pi * grid_index[0] / sim.resolution)
    k_sq = sum(k**2 for k in sim.kgrid)
    cutoff_k_sq = (
        2.0 * jnp.pi / (sim.params["quantum"]["min_de_broglie_cells"] * sim.dx)
    ) ** 2

    resolved_diagnostic = quantum_resolution_diagnostic(resolved, k_sq, cutoff_k_sq)
    underresolved_diagnostic = quantum_resolution_diagnostic(
        underresolved, k_sq, cutoff_k_sq
    )
    standing_diagnostic = quantum_resolution_diagnostic(
        standing_wave, k_sq, cutoff_k_sq
    )

    assert isinstance(resolved_diagnostic, QuantumResolutionDiagnostic)
    assert resolved_diagnostic.unresolved_power_fraction == pytest.approx(
        0.0, abs=1.0e-6
    )
    assert underresolved_diagnostic.unresolved_power_fraction == pytest.approx(1.0)
    assert underresolved_diagnostic.unresolved_kinetic_fraction == pytest.approx(1.0)
    assert standing_diagnostic.unresolved_power_fraction == pytest.approx(
        0.0, abs=1.0e-6
    )
    assert (
        resolved_diagnostic.finite
        & underresolved_diagnostic.finite
        & standing_diagnostic.finite
    )

    nonfinite = resolved.at[0, 0, 0].set(jnp.nan)
    nonfinite_diagnostic = quantum_resolution_diagnostic(nonfinite, k_sq, cutoff_k_sq)
    assert not nonfinite_diagnostic.finite


def test_spectral_guard_matches_mixed_mode_power_and_kinetic_fractions():
    resolution = 20
    sim = jaxion.Simulation(simulation_params(domain={"resolution_base": resolution}))
    grid_index = jnp.indices(sim.shape)
    low_mode = 2
    high_mode = 9
    target_high_power_fraction = 0.2
    high_amplitude = jnp.sqrt(
        target_high_power_fraction / (1.0 - target_high_power_fraction)
    )
    psi = jnp.exp(
        2.0j * jnp.pi * low_mode * grid_index[0] / resolution
    ) + high_amplitude * jnp.exp(2.0j * jnp.pi * high_mode * grid_index[0] / resolution)
    k_sq = sum(k**2 for k in sim.kgrid)
    cutoff_k_sq = (
        2.0 * jnp.pi / (sim.params["quantum"]["min_de_broglie_cells"] * sim.dx)
    ) ** 2

    diagnostic = quantum_resolution_diagnostic(psi, k_sq, cutoff_k_sq)
    expected_kinetic_fraction = (
        target_high_power_fraction
        * high_mode**2
        / (
            target_high_power_fraction * high_mode**2
            + (1.0 - target_high_power_fraction) * low_mode**2
        )
    )

    assert diagnostic.unresolved_power_fraction == pytest.approx(
        target_high_power_fraction, abs=2.0e-6
    )
    assert diagnostic.unresolved_kinetic_fraction == pytest.approx(
        expected_kinetic_fraction, abs=2.0e-6
    )
    assert diagnostic.finite


def test_spectral_guard_boundary_scaling_zero_and_diagonal_modes():
    resolution = 20
    sim = jaxion.Simulation(simulation_params(domain={"resolution_base": resolution}))
    grid_index = jnp.indices(sim.shape)
    k_sq = sum(k**2 for k in sim.kgrid)
    cutoff_k_sq = (
        2.0 * jnp.pi / (sim.params["quantum"]["min_de_broglie_cells"] * sim.dx)
    ) ** 2

    # mode 8 has wavelength exactly 2.5 cells and belongs to the guard band.
    boundary = jnp.exp(2.0j * jnp.pi * 8 * grid_index[0] / resolution)
    boundary_diagnostic = quantum_resolution_diagnostic(boundary, k_sq, cutoff_k_sq)
    scaled_diagnostic = quantum_resolution_diagnostic(
        (1.0e30 + 2.0e30j) * boundary, k_sq, cutoff_k_sq
    )
    zero_diagnostic = quantum_resolution_diagnostic(
        jnp.zeros(sim.shape, dtype=complex), k_sq, cutoff_k_sq
    )
    # Each component has wavelength 20/6 cells, but the radial wave number is
    # sqrt(6^2 + 6^2), beyond the spherical mode-8 cutoff.
    diagonal = jnp.exp(2.0j * jnp.pi * 6 * (grid_index[0] + grid_index[1]) / resolution)
    diagonal_diagnostic = quantum_resolution_diagnostic(diagonal, k_sq, cutoff_k_sq)

    assert boundary_diagnostic.unresolved_power_fraction == pytest.approx(1.0)
    assert scaled_diagnostic.unresolved_power_fraction == pytest.approx(1.0)
    assert scaled_diagnostic.unresolved_kinetic_fraction == pytest.approx(1.0)
    assert zero_diagnostic.unresolved_power_fraction == pytest.approx(0.0)
    assert zero_diagnostic.unresolved_kinetic_fraction == pytest.approx(0.0)
    assert zero_diagnostic.finite
    assert diagonal_diagnostic.unresolved_power_fraction == pytest.approx(1.0)


def test_spectral_guard_includes_boundary_despite_float32_rounding():
    resolution = 50
    sim = jaxion.Simulation(
        simulation_params(domain={"resolution_base": resolution, "box_size": 123.4})
    )
    grid_index = jnp.indices(sim.shape)
    boundary_mode = int(resolution / sim.params["quantum"]["min_de_broglie_cells"])
    boundary = jnp.exp(2.0j * jnp.pi * boundary_mode * grid_index[0] / resolution)
    k_sq = sum(k**2 for k in sim.kgrid)
    cutoff_k_sq = (
        2.0 * jnp.pi / (sim.params["quantum"]["min_de_broglie_cells"] * sim.dx)
    ) ** 2

    diagnostic = quantum_resolution_diagnostic(boundary, k_sq, cutoff_k_sq)

    assert diagnostic.unresolved_power_fraction == pytest.approx(1.0, abs=1.0e-6)


def test_spectral_guard_uses_rectangular_fourier_layout():
    sim = jaxion.Simulation(
        simulation_params(
            domain={"resolution_base": 8, "aspect_ratio": 2.0},
        )
    )
    grid_index = jnp.indices(sim.shape)
    resolved = jnp.exp(2.0j * jnp.pi * grid_index[0] / sim.nx)
    underresolved = ((-1.0) ** grid_index[0]).astype(complex)
    k_sq = sum(k**2 for k in sim.kgrid)
    cutoff_k_sq = (
        2.0 * jnp.pi / (sim.params["quantum"]["min_de_broglie_cells"] * sim.dx)
    ) ** 2

    resolved_diagnostic = quantum_resolution_diagnostic(resolved, k_sq, cutoff_k_sq)
    underresolved_diagnostic = quantum_resolution_diagnostic(
        underresolved, k_sq, cutoff_k_sq
    )

    assert resolved_diagnostic.unresolved_power_fraction == pytest.approx(
        0.0, abs=1.0e-6
    )
    assert underresolved_diagnostic.unresolved_power_fraction == pytest.approx(1.0)
    assert resolved_diagnostic.finite & underresolved_diagnostic.finite


def test_resolution_instrumentation_preserves_quantum_drift():
    sim = jaxion.Simulation(simulation_params(domain={"resolution_base": 8}))
    grid_index = jnp.indices(sim.shape)
    psi = jnp.exp(2.0j * jnp.pi * grid_index[0] / sim.resolution)
    psi += 0.1 * jnp.exp(4.0j * jnp.pi * grid_index[1] / sim.resolution)
    k_sq = sum(k**2 for k in sim.kgrid)
    cutoff_k_sq = (
        2.0 * jnp.pi / (sim.params["quantum"]["min_de_broglie_cells"] * sim.dx)
    ) ** 2
    dt = 1.0e-3

    expected = quantum_drift(psi, k_sq, sim.m_per_hbar, dt)
    actual, diagnostic = quantum_drift_with_resolution(
        psi, k_sq, sim.m_per_hbar, dt, cutoff_k_sq
    )

    assert jnp.allclose(actual, expected, rtol=1.0e-6, atol=1.0e-6)
    assert diagnostic.finite


def test_quantum_drift_matches_exact_oblique_plane_wave():
    sim = jaxion.Simulation(simulation_params(domain={"resolution_base": 8}))
    grid_index = jnp.indices(sim.shape)
    modes = (1, 2, -1)
    phase = sum(mode * grid_index[axis] for axis, mode in enumerate(modes)) * (
        2.0j * jnp.pi / sim.resolution
    )
    psi = jnp.exp(phase)
    k_sq = sum(k**2 for k in sim.kgrid)
    dt = 1.0e-3
    physical_k_sq = (2.0 * jnp.pi / sim.box_size) ** 2 * sum(mode**2 for mode in modes)
    expected = psi * jnp.exp(-0.5j * dt * physical_k_sq / sim.m_per_hbar)

    actual = quantum_drift(psi, k_sq, sim.m_per_hbar, dt)

    assert jnp.allclose(actual, expected, rtol=2.0e-6, atol=2.0e-6)


def test_resolution_is_checked_during_each_iteration():
    sim = jaxion.Simulation(
        simulation_params(
            physics={"quantum": True, "gravity": False},
            domain={"resolution_base": 4},
            quantum={
                "de_broglie_check_action": "error",
                "de_broglie_check_interval": 1,
            },
        )
    )
    grid_index = jnp.indices(sim.shape)
    nyquist_wave = ((-1.0) ** grid_index[0]).astype(complex)
    sim.state["psi"] = jnp.ones(sim.shape, dtype=complex)
    set_step_count(sim, 2)

    def inject_after_first_iteration(i, state):
        state["psi"] *= jnp.where(i == 0, nyquist_wave, 1.0)

    sim.callback = inject_after_first_iteration

    with pytest.raises(RuntimeError, match="before quantum drift in step 2"):
        sim.run()


def test_resolution_remembers_transient_violation_between_host_reports():
    sim = jaxion.Simulation(
        simulation_params(
            physics={"quantum": True, "gravity": False},
            domain={"resolution_base": 4},
            quantum={
                "de_broglie_check_action": "error",
                "de_broglie_check_interval": 3,
            },
        )
    )
    grid_index = jnp.indices(sim.shape)
    nyquist_wave = ((-1.0) ** grid_index[0]).astype(complex)
    sim.state["psi"] = jnp.ones(sim.shape, dtype=complex)
    set_step_count(sim, 3)

    def inject_then_remove_transient(i, state):
        state["psi"] *= jnp.where(i == 0, nyquist_wave, 1.0)
        state["psi"] *= jnp.where(i == 1, nyquist_wave, 1.0)

    sim.callback = inject_then_remove_transient

    with pytest.raises(RuntimeError, match="before quantum drift in step 2"):
        sim.run()


def test_resolution_warns_once_for_initial_violation():
    sim = jaxion.Simulation(
        simulation_params(
            physics={"quantum": True, "gravity": False},
            domain={"resolution_base": 4},
        )
    )
    grid_index = jnp.indices(sim.shape)
    sim.state["psi"] = ((-1.0) ** grid_index[0]).astype(complex)
    set_step_count(sim, 1)

    with pytest.warns(
        RuntimeWarning, match="de Broglie resolution guard failed"
    ) as warning_records:
        sim.run()

    assert len(warning_records) == 1


def test_resolution_checks_completed_final_state():
    sim = jaxion.Simulation(
        simulation_params(
            physics={"quantum": True, "gravity": False},
            domain={"resolution_base": 4},
            quantum={
                "de_broglie_check_action": "error",
                "de_broglie_check_interval": 1,
            },
        )
    )
    grid_index = jnp.indices(sim.shape)
    nyquist_wave = ((-1.0) ** grid_index[0]).astype(complex)
    sim.state["psi"] = jnp.ones(sim.shape, dtype=complex)
    set_step_count(sim, 1)

    def inject_after_final_drift(_i, state):
        state["psi"] *= nyquist_wave

    sim.callback = inject_after_final_drift

    with pytest.raises(RuntimeError, match="externally visible state after step 1"):
        sim.run()


def test_kinetic_fraction_can_fail_when_power_fraction_passes():
    resolution = 20
    sim = jaxion.Simulation(
        simulation_params(
            physics={"quantum": True, "gravity": False},
            domain={"resolution_base": resolution},
            quantum={
                "de_broglie_check_action": "error",
                "max_unresolved_kinetic_fraction": 1.0e-5,
            },
        )
    )
    grid_index = jnp.indices(sim.shape)
    high_power_fraction = 5.0e-7
    high_amplitude = jnp.sqrt(high_power_fraction / (1.0 - high_power_fraction))
    sim.state["psi"] = jnp.exp(
        2.0j * jnp.pi * grid_index[0] / resolution
    ) + high_amplitude * jnp.exp(18.0j * jnp.pi * grid_index[0] / resolution)
    set_step_count(sim, 1)

    with pytest.raises(RuntimeError, match="kinetic-weighted fraction"):
        sim.run()


def test_nonfinite_runtime_state_fails_when_resolution_guard_is_disabled():
    sim = jaxion.Simulation(
        simulation_params(
            physics={"quantum": True, "gravity": False},
            domain={"resolution_base": 4},
            quantum={
                "min_de_broglie_cells": None,
                "de_broglie_check_interval": 1,
            },
        )
    )
    sim.state["psi"] = jnp.ones(sim.shape, dtype=complex)
    set_step_count(sim, 2)

    def inject_nonfinite_after_first_iteration(i, state):
        state["psi"] = (
            state["psi"]
            .at[0, 0, 0]
            .set(jnp.where(i == 0, jnp.nan + 0.0j, state["psi"][0, 0, 0]))
        )

    sim.callback = inject_nonfinite_after_first_iteration

    with pytest.raises(
        FloatingPointError, match="externally visible state after step 2"
    ):
        sim.run()


@pytest.mark.parametrize(
    ("quantum", "message"),
    [
        ({"min_de_broglie_cells": 1.5}, "min_de_broglie_cells"),
        ({"min_de_broglie_cells": jnp.inf}, "min_de_broglie_cells"),
        ({"de_broglie_check_action": "ignore"}, "de_broglie_check_action"),
        ({"de_broglie_check_interval": 1.5}, "positive integer"),
        ({"max_unresolved_power_fraction": 1.0}, "in \\[0, 1\\)"),
        ({"max_unresolved_kinetic_fraction": 1.0}, "in \\[0, 1\\)"),
    ],
)
def test_invalid_resolution_configuration_fails_fast(quantum, message):
    with pytest.raises(ValueError, match=message):
        jaxion.Simulation(simulation_params(quantum=quantum))
