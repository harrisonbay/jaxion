import jax.numpy as jnp
import pytest

import jaxion
from jaxion.constants import constants


def simulation_params(**sections):
    params = {
        "domain": {"resolution_base": 2, "box_size": 1.0},
        "time": {"start": 0.0, "end": 1.0e-4},
        "output": {"save": False, "num_checkpoints": 1},
    }
    for section, values in sections.items():
        params.setdefault(section, {}).update(values)
    return params


def test_self_interaction_evolves_without_gravity():
    sim = jaxion.Simulation(
        simulation_params(
            physics={
                "quantum": True,
                "gravity": False,
                "external_potential": False,
            },
            quantum={"f_15": -0.8},
        )
    )
    psi = jnp.full(sim.shape, 2.0 + 0.0j)
    sim.state["psi"] = psi
    rho = jnp.abs(psi) ** 2
    a_s = sim.scattering_length
    m = sim.axion_mass
    m_per_hbar = sim.m_per_hbar
    c = constants["speed_of_light"]
    si_coeff = (4.0 * jnp.pi) * (a_s / m) / m_per_hbar**2
    si_coeff2 = (32.0 * jnp.pi / 3.0) * (a_s / (m * c)) ** 2 / m_per_hbar**4
    dt = sim.params["time"]["end"] - sim.params["time"]["start"]
    expected = psi * jnp.exp(
        -1.0j * m_per_hbar * dt * (si_coeff * rho + si_coeff2 * rho**2)
    )

    sim.run()

    assert jnp.allclose(sim.state["psi"], expected, rtol=1.0e-5, atol=1.0e-6)


def test_hydro_timestep_uses_hydro_state_not_disabled_quantum_mass():
    params = simulation_params(
        physics={"quantum": False, "gravity": False, "hydro": True},
        time={"end": 1.0},
        domain={"resolution_base": 32, "box_size": 10.0},
        hydro={"sound_speed": 1000.0},
    )
    sim_light = jaxion.Simulation({**params, "quantum": {"m_22": 0.1}})
    sim_heavy = jaxion.Simulation({**params, "quantum": {"m_22": 100.0}})

    assert sim_light.nt == sim_heavy.nt
    assert 1.0 / sim_light.nt <= sim_light.dx / (3.0 * sim_light.sound_speed)


def test_particle_timestep_tracks_crossing_speed():
    sim = jaxion.Simulation(
        simulation_params(
            physics={"quantum": False, "gravity": False, "particles": True},
            particles={"num_particles": 1},
            time={"end": 1.0},
        )
    )
    stationary_nt = sim.nt
    sim.state["vel"] = jnp.array([[10.0, 0.0, 0.0]])

    assert sim.nt > stationary_nt
    assert 1.0 / sim.nt <= sim.dx / 10.0


def test_particle_timestep_tracks_acceleration_from_external_potential():
    amplitude = 1.0e8
    sim = jaxion.Simulation(
        simulation_params(
            physics={
                "quantum": False,
                "gravity": False,
                "particles": True,
                "external_potential": True,
            },
            particles={"num_particles": 1},
            time={"end": 1.0},
            domain={"resolution_base": 4},
        )
    )
    xx, _, _ = sim.grid
    sim.state["V_ext"] = amplitude * jnp.cos(2.0 * jnp.pi * xx / sim.box_size)
    acceleration = jnp.max(
        jnp.abs(
            (2.0 * jnp.pi * amplitude / sim.box_size)
            * jnp.sin(2.0 * jnp.pi * xx / sim.box_size)
        )
    )

    assert sim.nt > 1
    assert 1.0 / sim.nt <= jnp.sqrt(sim.dx / acceleration)


def test_particle_timestep_combines_velocity_and_acceleration():
    amplitude = 1.0
    speed = 0.5
    sim = jaxion.Simulation(
        simulation_params(
            physics={
                "quantum": False,
                "gravity": False,
                "particles": True,
                "external_potential": True,
            },
            particles={"num_particles": 1},
            time={"end": 1.0},
            domain={"resolution_base": 4},
        )
    )
    xx, _, _ = sim.grid
    sim.state["vel"] = jnp.array([[speed, 0.0, 0.0]])
    sim.state["V_ext"] = amplitude * jnp.cos(2.0 * jnp.pi * xx / sim.box_size)
    acceleration = jnp.max(
        jnp.abs(
            (2.0 * jnp.pi * amplitude / sim.box_size)
            * jnp.sin(2.0 * jnp.pi * xx / sim.box_size)
        )
    )

    dt = 1.0 / sim.nt
    assert speed * dt + acceleration * dt**2 <= sim.dx


def test_particle_timestep_is_stable_for_weak_acceleration():
    amplitude = 1.0e-6
    speed = 10.0
    sim = jaxion.Simulation(
        simulation_params(
            physics={
                "quantum": False,
                "gravity": False,
                "particles": True,
                "external_potential": True,
            },
            particles={"num_particles": 1},
            time={"end": 1.0},
            domain={"resolution_base": 4},
        )
    )
    xx, _, _ = sim.grid
    sim.state["vel"] = jnp.array([[speed, 0.0, 0.0]])
    sim.state["V_ext"] = amplitude * jnp.cos(2.0 * jnp.pi * xx / sim.box_size)

    dt = 1.0 / sim.nt
    assert jnp.isfinite(dt)
    assert dt > 0.0
    assert dt <= sim.dx / speed


def test_quantum_timestep_limits_nonuniform_self_interaction_phase():
    sim = jaxion.Simulation(
        simulation_params(
            physics={"quantum": True, "gravity": False},
            quantum={"f_15": -0.08},
            time={"end": 1.0e-4},
        )
    )
    xx, _, _ = sim.grid
    sim.state["psi"] = 2.0 + jnp.cos(2.0 * jnp.pi * xx / sim.box_size)
    rho = jnp.abs(sim.state["psi"]) ** 2
    a_s = sim.scattering_length
    m = sim.axion_mass
    m_per_hbar = sim.m_per_hbar
    c = constants["speed_of_light"]
    si_coeff = (4.0 * jnp.pi) * (a_s / m) / m_per_hbar**2
    si_coeff2 = (32.0 * jnp.pi / 3.0) * (a_s / (m * c)) ** 2 / m_per_hbar**4
    potential = si_coeff * rho + si_coeff2 * rho**2
    angular_frequency = m_per_hbar * jnp.max(jnp.abs(potential - jnp.mean(potential)))

    dt = (sim.params["time"]["end"] - sim.params["time"]["start"]) / sim.nt
    assert dt * angular_frequency <= sim.params["time"]["safety_factor"]


@pytest.mark.parametrize(
    "time",
    [
        {"start": 0.0, "end": 0.0},
        {"start": 1.0, "end": 0.0},
        {"start": 0.0, "end": 1.0, "safety_factor": 0.0},
        {"start": 0.0, "end": 1.0, "max_timestep": 0.0},
    ],
)
def test_invalid_timestep_parameters_fail_fast(time):
    if time.get("safety_factor") == 0.0 or time.get("max_timestep") == 0.0:
        with pytest.raises(ValueError):
            jaxion.Simulation(simulation_params(time=time))
    else:
        sim = jaxion.Simulation(simulation_params(time=time))
        with pytest.raises(ValueError, match="interval must be positive"):
            _ = sim.nt


def test_invalid_physics_combinations_fail_fast():
    with pytest.raises(ValueError, match="Self-interaction requires quantum"):
        jaxion.Simulation(
            simulation_params(
                physics={"quantum": False},
                quantum={"f_15": -0.8},
            )
        )

    with pytest.raises(ValueError, match="requires both hydro and particles"):
        jaxion.Simulation(
            simulation_params(
                physics={"hydro": True, "particles": False},
                particles={"accrete_gas": True},
            )
        )


def test_external_potential_accelerates_hydro_without_self_gravity():
    sim = jaxion.Simulation(
        simulation_params(
            physics={
                "quantum": False,
                "gravity": False,
                "hydro": True,
                "external_potential": True,
            },
            domain={"resolution_base": 4},
        )
    )
    xx, _, _ = sim.grid
    sim.state["rho"] = jnp.ones(sim.shape)
    sim.state["V_ext"] = jnp.cos(2.0 * jnp.pi * xx / sim.box_size)

    sim.run()

    assert jnp.max(jnp.abs(sim.state["vx"])) > 0.0


@pytest.mark.parametrize("hook", ["kick", "drift"])
def test_custom_hooks_can_be_used_independently(hook):
    sim = jaxion.Simulation(
        simulation_params(
            physics={"quantum": False, "gravity": False},
        )
    )
    sim.state["custom"] = jnp.array(0.0)

    def update(state, _unused, dt):
        state["custom"] += dt
        return state

    if hook == "kick":
        sim.custom_kick = update
    else:
        sim.custom_drift = update

    sim.run()

    assert sim.state["custom"] == pytest.approx(sim.params["time"]["end"])
