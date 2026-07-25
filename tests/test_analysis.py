import jax.numpy as jnp
import pytest

import jaxion
from jaxion.analysis import radial_power_spectrum
from jaxion.quantum import quantum_velocity


def test_quantum_velocity_and_radial_power_spectrum():
    sim = jaxion.Simulation({})
    box_size = sim.box_size
    m_per_hbar = sim.m_per_hbar
    dx = sim.dx
    xx, yy, _ = sim.grid
    kx, ky, kz = sim.kgrid

    psi = (
        jnp.cos(2.0 * jnp.pi * xx / box_size) ** 2
        + jnp.cos(2.0 * jnp.pi * yy / box_size) * 1j
    )

    vx, _, _ = quantum_velocity(psi, dx, m_per_hbar)

    Pf, _, total_power = radial_power_spectrum(vx, kx, ky, kz, box_size)

    assert jnp.all(jnp.isfinite(Pf))
    assert total_power > 0


@pytest.mark.parametrize(("box_size", "mode"), [(10.0, 2), (10.0, 3), (1.0, 1)])
def test_radial_power_spectrum_preserves_physical_mode(box_size, mode):
    sim = jaxion.Simulation(
        {
            "domain": {"box_size": box_size},
            "output": {"save": False},
        }
    )
    xx, _, _ = sim.grid
    data = jnp.cos(2.0 * jnp.pi * mode * xx / box_size)

    Pf, k, total_power = radial_power_spectrum(data, *sim.kgrid, box_size)

    assert int(jnp.argmax(Pf)) == mode
    assert float(k[mode]) == pytest.approx(2.0 * jnp.pi * mode / box_size)
    assert float(total_power) == pytest.approx(box_size**3 / 4.0)


def test_radial_power_spectrum_rejects_non_cubic_data():
    data = jnp.ones((8, 4, 4))
    kx = jnp.ones_like(data)
    ky = jnp.ones_like(data)
    kz = jnp.ones_like(data)

    with pytest.raises(ValueError, match="requires cubic data"):
        radial_power_spectrum(data, kx, ky, kz, box_size=1.0)
