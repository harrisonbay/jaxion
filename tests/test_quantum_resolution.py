import jax.numpy as jnp
import pytest

import jaxion
from jaxion.quantum import quantum_resolution_diagnostic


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

    resolved_fraction, resolved_finite = quantum_resolution_diagnostic(
        resolved, k_sq, cutoff_k_sq
    )
    underresolved_fraction, underresolved_finite = quantum_resolution_diagnostic(
        underresolved, k_sq, cutoff_k_sq
    )
    standing_fraction, standing_finite = quantum_resolution_diagnostic(
        standing_wave, k_sq, cutoff_k_sq
    )

    assert resolved_fraction == pytest.approx(0.0, abs=1.0e-6)
    assert underresolved_fraction == pytest.approx(1.0)
    assert standing_fraction == pytest.approx(0.0, abs=1.0e-6)
    assert resolved_finite & underresolved_finite & standing_finite

    nonfinite = resolved.at[0, 0, 0].set(jnp.nan)
    _, nonfinite_flag = quantum_resolution_diagnostic(nonfinite, k_sq, cutoff_k_sq)
    assert not nonfinite_flag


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

    with pytest.raises(RuntimeError, match="state after step 2"):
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

    with pytest.raises(RuntimeError, match="de Broglie resolution guard failed"):
        sim.run()


@pytest.mark.parametrize(
    ("quantum", "message"),
    [
        ({"min_de_broglie_cells": 1.5}, "min_de_broglie_cells"),
        ({"min_de_broglie_cells": jnp.inf}, "min_de_broglie_cells"),
        ({"de_broglie_check_action": "ignore"}, "de_broglie_check_action"),
        ({"de_broglie_check_interval": 1.5}, "positive integer"),
        ({"max_unresolved_power_fraction": 1.0}, "in \\[0, 1\\)"),
    ],
)
def test_invalid_resolution_configuration_fails_fast(quantum, message):
    with pytest.raises(ValueError, match=message):
        jaxion.Simulation(simulation_params(quantum=quantum))
