---
sd_hide_title: true
---
# IDDEFIX

**IDDEFIX** fits resonator models to longitudinal or transverse impedance,
wake functions, and Gaussian wake potentials. It estimates shunt impedance
$R_s$, quality factor $Q$, and resonant frequency $f_r$, then evaluates the
fitted model on frequency or time grids of your choice.

The package provides:

- Analytical resonator formulas for fully and partially decayed wakes
- Peak-based starting estimates and parameter bounds through SmartBounds
- CMA-ES, differential evolution, and local minimization
- Pole-residue models fitted with vector fitting, for impedances and other frequency-domain data
- Model plots, individual resonator contributions, and parameter uncertainties

## Getting started

Start with the [EA fitting workflow](usersguide.md#recommended-workflow).
It contains a runnable example using `EvolutionaryAlgorithm`,
`estimate_bounds()`, a solver, and `plot()`. Separate sections cover input
units, baseline correction, manual bounds, and model editing. For a fast
pole-residue model, see [fitting with vector fitting](usersguide.md#fitting-with-vector-fitting).

The [public API](iddefix.rst) describes arguments and defaults. The
[theory guide](theory.md) collects the resonator, pole-residue, and
peak-estimation formulas.

```{toctree}
:caption: User guide
:maxdepth: 2
usersguide.md
theory.md
iddefix.rst
```

## Examples

The notebooks below show complete fitting and extrapolation workflows.
Their saved results are included in the documentation; the documentation
build does not rerun the simulations or fits. Fitting examples follow the EA
workflow and offer DE or CMA-ES. Separate notebooks cover Neffint transforms
and iterative minimization of smooth resistive-wall spectra. Notebooks 008
and 009 fit pole-residue models with vector fitting to impedances and to the
permittivity of a material.

```{toctree}
:caption: Examples
:maxdepth: 2
examples/001_analytic_impedance
examples/002_simulation_extrapolation
examples/003_SPS_beam_wire_scanner
examples/004_SPS_transitions
examples/005_neffint_transforms
examples/006_SPS_kickers
examples/007_SPS_resistive_wall
examples/008_vector_fitting_impedances
examples/009_vector_fitting_materials
```

Source code and additional examples are available in the
[GitHub repository](https://github.com/ImpedanCEI/IDDEFIX).
