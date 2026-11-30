<img src="https://raw.githubusercontent.com/SebastienJoly/GARFIELD/main/logo.png"  width="100px"/>

# IDDEFIX
> Originally forked from https://github.com/SebastienJoly/IDDEFIX

**I**mpedance **D**etermination through **D**ifferential **E**volution **FI**tting and e**X**trapolation.

[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)
![PyPI - Version](https://img.shields.io/pypi/v/IDDEFIX?style=flat-square&color=green)
![PyPI - License](https://img.shields.io/pypi/l/IDDEFIX?style=flat-square&color=pink)
[![Documentation Status](https://readthedocs.org/projects/iddefix/badge/?version=latest)](https://iddefix.readthedocs.io/en/latest/?badge=latest)
[![nightly_tests_CPU_python3.15](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.15.yml/badge.svg)](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.15.yml)

**IDDEFIX** is a physics-informed resonator fitting framework that fits resonator-based models, parameterized by shunt impedance $R_s$, resonant frequency $f_r$, and quality factor $Q$, to wakefield simulation data (**wake functions, wake potentials, or impedances**) both in longitudinal and transverse planes. It uses evolutionary optimization algorithms, such as **Differential Evolution** and **CMA-ES**, to determine the resonator parameters that best reproduce the simulated electromagnetic response.

By representing wakefield data through a compact $\sum_i (R_{s,i}, Q_i, f_{r,i})$ analytical model, IDDEFIX enables the characterization and **extrapolation of wakefields** beyond the simulated range. This can significantly reduce the simulation time required to capture long-range wakefield effects while preserving the accuracy of the reconstructed response.

## About

IDDEFIX provides analytical resonator formulas, peak-based starting estimates,
CMA-ES and differential-evolution fitting, optional local refinement, model
plots, and parameter uncertainties.

## How to install

IDDEFIX is deployed to the [Python Package Index (pyPI)](https://pypi.org/project/iddefix/) and is tested nightly on Python 3.11 to 3.15. To install it in a conda environment do:
```
pip install iddefix             # core dependencies
pip install iddefix['notebook']  # notebook dependencies for interactive use
pip install iddefix['all']      # with 'notebook' + pyfde
```
It can also be installed directly from the Github source to get the latest changes:
```
pip install git+https://github.com/ImpedanCEI/IDDEFIX
```

## How to use / Examples

Start with the [EA fitting workflow](https://iddefix.readthedocs.io/en/latest/usersguide.html):
construct an `EvolutionaryAlgorithm`, call `model.estimate_bounds()`, fit with
CMA-ES or differential evolution, and inspect `model.plot()`. Direct
SmartBounds construction is available for advanced peak-analysis workflows.

After fitting, retrieve the model arrays on frequency [Hz] and time [s] grids:

```python
impedance = model.get_impedance(frequency)
wake = model.get_wake(time)
wake_potential = model.get_wake_potential(time, sigma=50e-12)
```

See [evaluating the fitted model](https://iddefix.readthedocs.io/en/latest/usersguide.html#evaluating-the-fitted-model)
for units, finite-wake impedance, and parameter selection.

The [documentation](https://iddefix.readthedocs.io/) also includes the theory
and generated public API reference.

The `examples/` notebooks cover:

- [001 — Analytical impedance: longitudinal and transverse](examples/001_analytic_impedance.ipynb)
- [002 — Simulation data: finite-wake fitting and extrapolation](examples/002_simulation_extrapolation.ipynb)
- [003 — SPS wire scanner: coupled longitudinal resonances](examples/003_SPS_beam_wire_scanner.ipynb)
- [004 — SPS transitions: fit a dipolar wake potential or its impedance](examples/004_SPS_transitions.ipynb)
- [005 — Neffint: numerical wake and impedance transforms](examples/005_neffint_transforms.ipynb)
- [006 — SPS kickers: broadband dipolar impedance](examples/006_SPS_kickers.ipynb)
- [007 — SPS resistive wall: iterative resonator fitting](examples/007_SPS_resistive_wall.ipynb)

<img src="https://mattermost.web.cern.ch/files/4si7ipbezfyjdmd1zzr567hswh/public?h=2dcugjRruq3p9yEYea-9f1mXPfUbuujKRNh8dTA77a4"/>

## Contributors :woman_technologist: :man_technologist:
* Author : Sébastien Joly (sebastien.joly@helmholtz-berlin.de)
* Collaborator :
  * Malthe Raschke (malthe@raschke.dk)
    - Refactored code and PYPI deployment
    - Smart Bound Determination
    - Example notebooks for extrapolation of analytical and simulated devices
  * Bernardo Abreu Figueiredo (bernardo.abreu.figueiredo@cern.ch):
    - CMA-ES kernel integration from `pymoo`
* Maintainer: Elena de la Fuente (elena.de.la.fuente.garcia@cern.ch)

## Publications about `iddefix`
- S. Joly, *Resonator impedance extrapolation of a partially decayed wake* presentation @ CERN ABP-CEI section meeting [link](https://indico.cern.ch/event/1265710/contributions/5315305/attachments/2621462/4532440/Partially_decayed_wake.pdf)
- S. Joly, PhD Thesis *Recent advances in the CERN PS impedance model and instability simulations following the LHC Injectors Upgrade project* Sapienza Universita di Roma [link](https://hdl.handle.net/11573/1718791)
- M. Raschke, *Evolutionary Algorithms for Wakefields* @ CERN ABP-CEI section meeting [link](https://indico.cern.ch/event/1496532/contributions/6303923/attachments/2992287/5283277/Evolutionary%20algorithms%20for%20Wakefields%20-%20CERN.pdf)
- B. Figueiredo, *Using Xsuite and (CMA-ES) genetic methods to optimize FCC GHS momentum acceptance* @ CERN ABP-CAP section meeting [link](https://indico.cern.ch/event/1510103/#2-using-xsuite-and-genetic-met)

---
###  Nightly Test badges
[![manual_tests_CPU_python11](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/manual_test.yml/badge.svg)](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/manual_test.yml)
[![nightly_tests_CPU_python3.11](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.11.yml/badge.svg)](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.11.yml) [![nightly_tests_CPU_python3.12](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.12.yml/badge.svg)](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.12.yml) [![nightly_tests_CPU_python3.13](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.13.yml/badge.svg)](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.13.yml)
[![nightly_tests_CPU_python3.14](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.14.yml/badge.svg)](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.14.yml) [![nightly_tests_CPU_python3.15](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.15.yml/badge.svg)](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.15.yml)
