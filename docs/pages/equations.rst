Equations
=========

Jaxion solves the following equations:


Fuzzy Dark Matter
-----------------

Fuzzy dark matter is represented by the wave function, :math:`\psi`, normalized such that its density is :math:`\rho_{\rm dm}=|\psi|^2`. The field has a boson mass of :math:`m` and is evolved according to the Schrödinger–Poisson equations:

.. math::

  i\,\frac{\partial \psi}{\partial t} = -\frac{\hbar}{2m}\,\nabla^2 \psi + \frac{m}{\hbar}\,V \psi

.. math::

  \nabla^2 V = 4\pi G \left(\rho_{\rm tot} - \overline{\rho}_{\rm tot}\right)

where the gravitational potential :math:`V` is sourced by the
total density of matter: :math:`\rho_{\rm tot}=\rho_{\rm dm}+\rho_{\rm gas}+\rho_{\rm stars}`, and :math:`\overline{\rho}_{\rm tot}` is the mean density in the periodic box.

Spatial resolution of the wavefunction
--------------------------------------

For a Fourier mode with wavenumber :math:`k`, the de Broglie wavelength is
:math:`\lambda_{\rm dB}=2\pi/k`. A sampled wave requires
:math:`\lambda_{\rm dB}>2\Delta x` at minimum. During every quantum drift,
Jaxion measures the fraction of wavefunction power in a configurable spectral
guard band near the Nyquist limit. By default it warns once if more than
``1e-6`` of the power is at wavelengths of ``2.5`` cells or fewer. Set
``quantum.de_broglie_check_action`` to ``"error"`` for strict runs and
``quantum.de_broglie_check_interval`` to ``1`` to stop at the first detected
drift. The optional ``quantum.max_unresolved_kinetic_fraction`` applies the
same guard after weighting spectral power by :math:`k^2`, which can reveal a
small high-wavenumber component carrying appreciable kinetic energy.
Checkpoint and final returned states are checked again after their last kick.
Both fractions are included in a failure report even when the kinetic
threshold is disabled.

This diagnostic detects significant power approaching the grid cutoff; it
cannot reconstruct a mode that was already aliased before being sampled. Its
global power fractions can also miss a spatially localized feature below the
configured tolerance, so passing the guard is necessary but does not establish
grid convergence. The cutoff is spherical in Fourier space
(:math:`|\mathbf{k}|`), so it conservatively includes diagonal modes whose
individual Cartesian wavelengths exceed the configured value. The default
2.5-cell guard band and ``1e-6`` tolerance are numerical policies, not
universal physical convergence criteria; production studies should still
demonstrate convergence under spatial and temporal refinement.

For cosmological simulations, one can define:

.. math::

  \tilde{\mathbf{r}} = a^{-1}\mathbf{r}, \qquad d\tilde{t} = a^{-2} dt, \qquad \tilde{\psi} = a^{3/2}e^{-imHr^2/(2\hbar)}\psi, \qquad \tilde{V} = a^2 V

to rewrite the equations as:

.. math::

  i\,\frac{\partial \tilde{\psi}}{\partial \tilde{t}} = -\frac{\hbar}{2m}\,\tilde{\nabla}^2 \tilde{\psi} + \frac{m}{\hbar}\,\tilde{V} \tilde{\psi}

.. math::

  \tilde{\nabla}^2 \tilde{V} = 4\pi G a \left(\tilde{\rho}_{\rm tot} - \overline{\tilde{\rho}}_{\rm tot}\right)

where :math:`a` is the cosmological scale factor, :math:`H\equiv\dot{a}/a` is the Hubble parameter, and :math:`\tilde{t}` is super-comoving time.


Gas
---

For the gas, we consider the compressible isothermal Euler equations, with density :math:`\rho_{\rm gas}\equiv\rho`, velocity :math:`\mathbf{v}`, and (fixed) sound-speed :math:`c_s`:

.. math::

  \frac{\partial}{\partial t}
  \begin{pmatrix}
  \rho \\
  \rho \mathbf{v}
  \end{pmatrix}
  +
  \nabla \cdot
  \begin{pmatrix}
  \rho \mathbf{v} \\
  \rho \mathbf{v}\mathbf{v}^T + \rho c_s^2
  \end{pmatrix}
  =
  \begin{pmatrix}
  0 \\
  -\rho \nabla V
  \end{pmatrix}

(where the gas pressure is :math:`P=\rho c_s^2`).


Stars
-----

Finally, star particles (position :math:`\mathbf{x}_s`, velocity :math:`\mathbf{v}_s`, mass :math:`m_s`) evolve according to the collisionless Boltzmann equation:

.. math::

  \frac{d\mathbf{x}_s}{dt} = \mathbf{v}_s, \qquad \frac{d\mathbf{v}_s}{dt} = -\nabla V
