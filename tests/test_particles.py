import jax.numpy as jnp
import pytest

from jaxion.particles import bin_particles, particles_accrete_gas, particles_drift


def test_bin_particles_rectangular_shape_conserves_mass():
    dx = 1.0
    shape = (8, 4, 4)
    pos = jnp.array([[1.5, 1.5, 1.5], [6.5, 3.5, 3.5]])
    masses = jnp.array([2.0, 3.0])

    rho = bin_particles(pos, masses, dx, shape, multiple_masses=True)

    assert rho.shape == shape
    assert float(jnp.sum(rho) * dx**3) == pytest.approx(float(jnp.sum(masses)))


def test_particles_drift_wraps_rectangular_domain():
    pos = jnp.array([[7.5, 3.5, 3.5], [0.25, 0.25, 0.25]])
    vel = jnp.array([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])
    domain_size = jnp.array([8.0, 4.0, 4.0])

    pos = particles_drift(pos, vel, dt=1.0, domain_size=domain_size)

    expected = jnp.array([[0.5, 0.5, 0.5], [7.25, 3.25, 3.25]])
    assert jnp.allclose(pos, expected)


def test_accretion_preserves_mass_without_negative_gas():
    mass = jnp.array([1.0, 1.0])
    rho = jnp.ones((2, 2, 2))
    pos = jnp.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])
    total_mass = jnp.sum(mass) + jnp.sum(rho)

    mass, rho = particles_accrete_gas(
        mass,
        rho,
        pos,
        G=1.0,
        sound_speed=1.0,
        dx=1.0,
        dt=1.0,
    )

    assert jnp.min(rho) >= 0.0
    assert jnp.sum(mass) + jnp.sum(rho) == pytest.approx(float(total_mass))


def test_accretion_is_equivariant_to_particle_order():
    mass = jnp.array([1.0, 2.0])
    rho = jnp.ones((2, 2, 2))
    pos = jnp.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])

    forward_mass, forward_rho = particles_accrete_gas(
        mass, rho, pos, G=1.0, sound_speed=1.0, dx=1.0, dt=1.0
    )
    reverse_mass, reverse_rho = particles_accrete_gas(
        mass[::-1], rho, pos[::-1], G=1.0, sound_speed=1.0, dx=1.0, dt=1.0
    )

    assert jnp.allclose(forward_mass, reverse_mass[::-1])
    assert jnp.allclose(forward_rho, reverse_rho)


def test_accretion_conserves_mass_for_nonunit_cell_volume():
    dx = 0.5
    mass = jnp.array([1.0, 2.0])
    rho = jnp.ones((2, 2, 2))
    pos = jnp.array([[0.25, 0.25, 0.25], [0.25, 0.25, 0.25]])
    total_mass = jnp.sum(mass) + jnp.sum(rho) * dx**3

    mass, rho = particles_accrete_gas(
        mass, rho, pos, G=1.0, sound_speed=1.0, dx=dx, dt=1.0
    )

    assert jnp.min(rho) >= 0.0
    assert jnp.sum(mass) + jnp.sum(rho) * dx**3 == pytest.approx(float(total_mass))


def test_accretion_matches_small_step_bondi_rate():
    mass = jnp.array([2.0])
    rho = jnp.full((4, 4, 4), 3.0)
    pos = jnp.array([[0.7, 0.8, 0.9]])
    G = 0.5
    sound_speed = 2.0
    dt = 1.0e-3
    lam = jnp.exp(1.5) / 4.0
    expected_gain = (
        dt * 4.0 * jnp.pi * lam * (G * mass[0]) ** 2 * rho[0, 0, 0] / sound_speed**3
    )

    updated_mass, _ = particles_accrete_gas(
        mass,
        rho,
        pos,
        G=G,
        sound_speed=sound_speed,
        dx=1.0,
        dt=dt,
    )

    assert updated_mass[0] - mass[0] == pytest.approx(float(expected_gain), rel=1.0e-4)
