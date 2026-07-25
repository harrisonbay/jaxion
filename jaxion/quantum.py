from typing import NamedTuple

import jax.numpy as jnp
import jaxdecomp as jd

# Pure functions for quantum simulation


def quantum_kick(psi, V, m_per_hbar, dt):
    psi = jnp.exp(-1.0j * m_per_hbar * dt * V) * psi
    return psi


def quantum_drift(psi, k_sq, m_per_hbar, dt):
    psi_hat = jd.fft.pfft3d(psi)
    psi_hat = jnp.exp(dt * (-1.0j * k_sq / m_per_hbar / 2.0)) * psi_hat
    psi = jd.fft.pifft3d(psi_hat)
    return psi


class QuantumResolutionDiagnostic(NamedTuple):
    """Spectral guard metrics for a sampled quantum wavefunction."""

    unresolved_power_fraction: jnp.ndarray
    unresolved_kinetic_fraction: jnp.ndarray
    finite: jnp.ndarray


def _spectral_resolution_diagnostic(psi_hat, k_sq, cutoff_k_sq):
    amplitude = jnp.abs(psi_hat)
    amplitude_scale = jnp.max(amplitude)
    scaled_amplitude = jnp.where(
        amplitude_scale > 0.0, amplitude / amplitude_scale, 0.0
    )
    power = scaled_amplitude**2
    total_power = jnp.sum(power)
    # These values can reach the same mathematical boundary through different
    # floating-point expressions. Include a few ulps so an exact configured
    # boundary mode cannot slip below the guard through rounding.
    cutoff_tolerance = 8.0 * jnp.finfo(k_sq.dtype).eps
    unresolved = k_sq >= cutoff_k_sq * (1.0 - cutoff_tolerance)
    unresolved_power = jnp.sum(jnp.where(unresolved, power, 0.0))
    unresolved_fraction = jnp.where(
        total_power > 0.0, unresolved_power / total_power, 0.0
    )

    kinetic_power = k_sq * power
    total_kinetic_power = jnp.sum(kinetic_power)
    unresolved_kinetic_power = jnp.sum(jnp.where(unresolved, kinetic_power, 0.0))
    unresolved_kinetic_fraction = jnp.where(
        total_kinetic_power > 0.0,
        unresolved_kinetic_power / total_kinetic_power,
        0.0,
    )
    finite = (
        jnp.all(jnp.isfinite(psi_hat))
        & jnp.isfinite(amplitude_scale)
        & jnp.isfinite(unresolved_fraction)
        & jnp.isfinite(unresolved_kinetic_fraction)
        & jnp.isfinite(total_power)
        & jnp.isfinite(total_kinetic_power)
    )
    return QuantumResolutionDiagnostic(
        unresolved_power_fraction=unresolved_fraction,
        unresolved_kinetic_fraction=unresolved_kinetic_fraction,
        finite=finite,
    )


def quantum_resolution_diagnostic(psi, k_sq, cutoff_k_sq):
    """Return named high-wavenumber power, kinetic, and finite-state metrics."""
    psi_hat = jd.fft.pfft3d(psi)
    return _spectral_resolution_diagnostic(psi_hat, k_sq, cutoff_k_sq)


def quantum_drift_with_resolution(psi, k_sq, m_per_hbar, dt, cutoff_k_sq):
    """Drift while reusing its FFT for the spatial-resolution diagnostic."""
    psi_hat = jd.fft.pfft3d(psi)
    diagnostic = _spectral_resolution_diagnostic(psi_hat, k_sq, cutoff_k_sq)
    psi_hat = jnp.exp(dt * (-1.0j * k_sq / m_per_hbar / 2.0)) * psi_hat
    psi = jd.fft.pifft3d(psi_hat)
    return psi, diagnostic


def get_gradient(psi, kx, ky, kz):
    """
    Computes gradient of wavefunction psi
    psi: jnp.ndarray (3D)
    Returns: grad_psi_x, grad_psi_y, grad_psi_z
    """
    psi_hat = jd.fft.pfft3d(psi)
    grad_psi_x_hat = 1.0j * kx * psi_hat
    grad_psi_y_hat = 1.0j * ky * psi_hat
    grad_psi_z_hat = 1.0j * kz * psi_hat

    grad_psi_x = jd.fft.pifft3d(grad_psi_x_hat)
    grad_psi_y = jd.fft.pifft3d(grad_psi_y_hat)
    grad_psi_z = jd.fft.pifft3d(grad_psi_z_hat)

    return grad_psi_x, grad_psi_y, grad_psi_z


def quantum_velocity(psi, dx, m_per_hbar):
    """
    Compute the velocity from the wave-function
    v = nabla S / m
    psi = sqrt(rho) exp(i S / hbar)
    dx: cell spacing
    """

    S_per_hbar = jnp.angle(psi)

    # Central differences with phase unwrapping
    # vx = jnp.roll(S_per_hbar, -1, axis=0) - jnp.roll(S_per_hbar, 1, axis=0)
    # vy = jnp.roll(S_per_hbar, -1, axis=1) - jnp.roll(S_per_hbar, 1, axis=1)
    # vz = jnp.roll(S_per_hbar, -1, axis=2) - jnp.roll(S_per_hbar, 1, axis=2)
    # vx = jnp.where(vx > jnp.pi, vx - 2 * jnp.pi, vx)
    # vx = jnp.where(vx <= -jnp.pi, vx + 2 * jnp.pi, vx)
    # vy = jnp.where(vy > jnp.pi, vy - 2 * jnp.pi, vy)
    # vy = jnp.where(vy <= -jnp.pi, vy + 2 * jnp.pi, vy)
    # vz = jnp.where(vz > jnp.pi, vz - 2 * jnp.pi, vz)
    # vz = jnp.where(vz <= -jnp.pi, vz + 2 * jnp.pi, vz)
    # vx = vx / (2.0 * dx) / m_per_hbar
    # vy = vy / (2.0 * dx) / m_per_hbar
    # vz = vz / (2.0 * dx) / m_per_hbar

    # Forward differences
    vx1 = jnp.roll(S_per_hbar, -1, axis=0) - S_per_hbar
    vy1 = jnp.roll(S_per_hbar, -1, axis=1) - S_per_hbar
    vz1 = jnp.roll(S_per_hbar, -1, axis=2) - S_per_hbar
    vx1 = jnp.where(vx1 > jnp.pi, vx1 - 2 * jnp.pi, vx1)
    vx1 = jnp.where(vx1 <= -jnp.pi, vx1 + 2 * jnp.pi, vx1)
    vy1 = jnp.where(vy1 > jnp.pi, vy1 - 2 * jnp.pi, vy1)
    vy1 = jnp.where(vy1 <= -jnp.pi, vy1 + 2 * jnp.pi, vy1)
    vz1 = jnp.where(vz1 > jnp.pi, vz1 - 2 * jnp.pi, vz1)
    vz1 = jnp.where(vz1 <= -jnp.pi, vz1 + 2 * jnp.pi, vz1)
    vx1 = vx1 / dx / m_per_hbar
    vy1 = vy1 / dx / m_per_hbar
    vz1 = vz1 / dx / m_per_hbar

    # Backward differences
    vx2 = S_per_hbar - jnp.roll(S_per_hbar, 1, axis=0)
    vy2 = S_per_hbar - jnp.roll(S_per_hbar, 1, axis=1)
    vz2 = S_per_hbar - jnp.roll(S_per_hbar, 1, axis=2)
    vx2 = jnp.where(vx2 > jnp.pi, vx2 - 2 * jnp.pi, vx2)
    vx2 = jnp.where(vx2 <= -jnp.pi, vx2 + 2 * jnp.pi, vx2)
    vy2 = jnp.where(vy2 > jnp.pi, vy2 - 2 * jnp.pi, vy2)
    vy2 = jnp.where(vy2 <= -jnp.pi, vy2 + 2 * jnp.pi, vy2)
    vz2 = jnp.where(vz2 > jnp.pi, vz2 - 2 * jnp.pi, vz2)
    vz2 = jnp.where(vz2 <= -jnp.pi, vz2 + 2 * jnp.pi, vz2)
    vx2 = vx2 / dx / m_per_hbar
    vy2 = vy2 / dx / m_per_hbar
    vz2 = vz2 / dx / m_per_hbar

    # Average forward and backward
    vx = 0.5 * (vx1 + vx2)
    vy = 0.5 * (vy1 + vy2)
    vz = 0.5 * (vz1 + vz2)

    return vx, vy, vz
