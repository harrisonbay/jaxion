# Resolution-convergence benchmarks

This example checks Jaxion against one exact solution and two independent
analytic linear-regime modes:

1. an exact traveling Gaussian solution of the free Schrödinger equation; and
2. stable and growing linear modes of the self-gravitating
   Schrödinger–Poisson equations.

The default ladder is deliberately small enough for a CPU smoke test:

```sh
python examples/resolution_convergence/run.py --check
```

Results are written to `results/convergence.csv` and
`results/convergence.svg`. To change the ladder or output location:

```sh
python examples/resolution_convergence/run.py \
  --resolutions 16,24,32,40 \
  --output-dir /tmp/jaxion-convergence \
  --check
```

For fixed dependency and platform versions, the run is byte-reproducible. It
uses no random inputs, enables JAX 64-bit mode before importing JAX, writes CSV
floats at a fixed precision, and removes timestamp and randomized element IDs
from the SVG.

The CSV also records Jaxion's named
`QuantumResolutionDiagnostic.unresolved_power_fraction` and
`unresolved_kinetic_fraction` at the final state. Both use the same
2.5-cells-per-wavelength cutoff as Jaxion's default guard. These are
diagnostics, not substitutes for refinement. The Gaussian ladder deliberately
spans an under-resolved coarse case and a resolved fine case.

## Independent soliton reference

An additional, slower reference ladder solves the isolated, spherically
symmetric Schrödinger--Poisson ground-state boundary-value problem without
using Jaxion's empirical soliton initializer, then maps that solution onto
fixed physical boxes at \(32^3\), \(64^3\), and \(128^3\):

```sh
python examples/resolution_convergence/run_soliton_reference.py --check
```

It writes `results/soliton_reference.csv` and
`results/soliton_reference.svg`. The checks cover the radial differential
equation residual, mass quadrature, half-density core radius, central density,
and independent NumPy proxies for both spectral guard fractions. This is a
spatial mapping/reference test, not an evolution test or a direct test of
Jaxion's guard: an isolated soliton is not an exact equilibrium of Jaxion's
finite, periodic, mean-subtracted Poisson problem. The Gaussian and Jeans
ladders above exercise the evolution operator.

The result also demonstrates why the guard cannot certify convergence. At
\(32^3\), the soliton core has only 2.67 cells per half-density radius and its
mapped central density is wrong by 7.38%, while the unresolved power proxy is
only \(2.20\times10^{-9}\), below the default \(10^{-6}\) threshold. A smooth
compact object can be structurally under-resolved without placing substantial
power in the guard band; explicit refinement remains essential.
The nearly flat mass error is primarily the finite-radius BVP/interpolation
floor, so it should not be interpreted as pseudo-spectral evolution order.

The independent eigenproblem and scaling symmetry follow H.-Y. Schive,
T. Chiueh, and T. Broadhurst, “Understanding the Core-Halo Relation of Quantum
Wave Dark Matter from 3D Simulations,” *Physical Review Letters* **113**,
261302 (2014),
[doi:10.1103/PhysRevLett.113.261302](https://doi.org/10.1103/PhysRevLett.113.261302),
and F. S. Guzmán and L. A. Ureña-López, “Evolution of the Schrödinger-Newton
system for a self-gravitating scalar field,” *Physical Review D* **69**,
124033 (2004),
[doi:10.1103/PhysRevD.69.124033](https://doi.org/10.1103/PhysRevD.69.124033).
The choice to inspect resolution independently of conserved quantities is
also motivated by F. Edwards et al., “PyUltraLight,” *JCAP* **10**, 027
(2018),
[doi:10.1088/1475-7516/2018/10/027](https://doi.org/10.1088/1475-7516/2018/10/027),
which reports that small energy drift alone does not guarantee a resolved
density field.

## Traveling Gaussian

For \(q=\hbar/m\), initial width parameter \(\alpha\), center \(x_0\), and
velocity \(v\), the infinite-line solution used here is

\[
\psi(x,t)=\sqrt{\frac{\alpha}{\alpha+iqt}}
\exp\left[-\frac{(x-x_0-vt)^2}{2(\alpha+iqt)}
+i\frac{v}{q}\left(x-x_0-\frac{vt}{2}\right)\right].
\]

The carrier wave number is chosen from the periodic Fourier lattice. The box
is wide enough that the omitted Gaussian images are exponentially suppressed.
The benchmark measures relative \(L_2\) error in both \(\psi\) and
\(\rho=|\psi|^2\), plus mass drift.

This solution and closely related colliding-packet tests are given by
X. Li, L. Hui, and G. L. Bryan,
“Numerical and perturbative computations of the fuzzy dark matter model,”
*Physical Review D* **99**, 063509 (2019),
[doi:10.1103/PhysRevD.99.063509](https://doi.org/10.1103/PhysRevD.99.063509),
[arXiv:1810.01915](https://arxiv.org/abs/1810.01915), Appendix A.

Because Jaxion applies the free drift in Fourier space, resolved periodic
Fourier modes are propagated exactly apart from floating-point error. The
Gaussian therefore probes the full smooth spectrum and should converge
rapidly until the finite periodic box or repeated-FFT roundoff sets a floor.
It is not a test of kick–drift–kick temporal order because gravity is disabled.

## Linear Jeans modes

For background density \(\bar\rho\), a small Fourier perturbation obeys

\[
\ddot{\delta R}_k =
\left(4\pi G\bar\rho-\frac{\hbar^2k^4}{4m^2}\right)\delta R_k
=\frac{\hbar^2}{4m^2}(k_J^4-k^4)\delta R_k,
\qquad
k_J=\left(\frac{16\pi G\bar\rho m^2}{\hbar^2}\right)^{1/4}.
\]

For \(k>k_J\), the test starts at maximum amplitude and expects
\(\delta R_k=\epsilon\cos(\omega t)\), with
\(\omega=(\hbar/2m)\sqrt{k^4-k_J^4}\). For \(k<k_J\), the imaginary
perturbation is initialized consistently with the growing eigenvector and the
expected amplitude is \(\epsilon e^{\omega t}\), with
\(\omega=(\hbar/2m)\sqrt{k_J^4-k^4}\). The density-mode projection is used
instead of a gauge-dependent pointwise wavefunction phase.

The analytic linear modes follow T.-P. Woo and T. Chiueh,
“High-resolution simulation on structure formation with extremely light
bosonic dark matter,” *The Astrophysical Journal* **697**, 850–861 (2009),
[doi:10.1088/0004-637X/697/1/850](https://doi.org/10.1088/0004-637X/697/1/850),
[arXiv:0806.0232](https://arxiv.org/abs/0806.0232). The fuzzy-dark-matter
Jeans scale was also developed by W. Hu, R. Barkana, and A. Gruzinov,
“Fuzzy Cold Dark Matter: The Wave Properties of Ultralight Particles,”
*Physical Review Letters* **85**, 1158–1161 (2000),
[doi:10.1103/PhysRevLett.85.1158](https://doi.org/10.1103/PhysRevLett.85.1158),
[arXiv:astro-ph/0003365](https://arxiv.org/abs/astro-ph/0003365).

The perturbation amplitude is \(10^{-5}\), keeping nonlinear corrections below
the numerical acceptance threshold. The selected wave numbers stay away from
the marginal \(k=k_J\) case, where small parameter errors cause a large
relative frequency error.

## Acceptance criteria

`--check` requires:

- finest-grid Gaussian wavefunction and density relative \(L_2\) errors below
  \(10^{-5}\);
- finest-grid stable and growing Jeans-mode amplitude errors below
  \(10^{-4}\);
- relative mass drift below \(2\times10^{-12}\) in every run; and
- each primary error to improve from the coarsest to the finest grid;
- the coarse Gaussian to exceed, and the fine Gaussian to clear, the default
  \(10^{-6}\) unresolved-power limit; and
- all required metrics to be finite.

The Jeans runs use Jaxion's normal resolution-dependent timestep. Thus the
ladder combines spectral spatial convergence with the second-order
kick–drift–kick error. The harness therefore also runs a dedicated temporal
ladder with a fixed \(32^3\) grid and 15, 30, 60, and 120 steps. Its adjacent
order estimate is

\[
p=\frac{\log(e_{\rm coarse}/e_{\rm fine})}
        {\log(\Delta t_{\rm coarse}/\Delta t_{\rm fine})}.
\]

`--check` additionally requires every reported temporal order to exceed 1.8,
consistent with second-order convergence before the linearization and
floating-point floors. `--skip-temporal` is available for exploratory runs
without `--check`.
