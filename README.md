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


⏩ **Quick start:** fit a simulated cavity impedance and export its wake function:

```python
import numpy as np
import iddefix

# Load the finite-wake impedance
data = np.loadtxt("examples/data/002_impedance_acceleratorCavity_partially_decayed.txt")
frequency = data[:, 0] * 1e9  # GHz to Hz
impedance = data[:, 1] + 1j * data[:, 2]  # Ohm

# Estimate bounds on the full grid before downsampling
model = iddefix.EvolutionaryAlgorithm(
    frequency,
    impedance,
    plane="longitudinal",
    wake_length=25.4,  # m
)
model.remove_baseline() # optional, for numerical noise
model.estimate_bounds(prominence=0.01, show_inspect=False, show_table=False)
model.downsample_data(samples=100, spacing="linear")

# Fit and inspect the resonator model
model.run_cmaes(maxiter=200, popsize=20)
model.run_minimization_algorithm()
model.plot_resonator_components(type="real")

# Evaluate the fitted wake on a time grid [s]
time = np.linspace(0, 20e-9, 1001)
wake = model.get_wake(time)

# Save the fitted wake and resonator parameters
model.save_txt("cavity_wake.txt", time, function="wake")
model.save_resonator_parameters("cavity_resonators.txt")
```

<img src="https://mattermost.web.cern.ch/files/4si7ipbezfyjdmd1zzr567hswh/public?h=2dcugjRruq3p9yEYea-9f1mXPfUbuujKRNh8dTA77a4"/>


### Example notebooks

- [001 — Analytical impedance: longitudinal and transverse](examples/001_analytic_impedance.ipynb)
- [002 — Simulation data: finite-wake fitting and extrapolation](examples/002_simulation_extrapolation.ipynb)
- [003 — SPS wire scanner: coupled longitudinal resonances](examples/003_SPS_beam_wire_scanner.ipynb)
- [004 — SPS transitions: fit a dipolar wake potential or its impedance](examples/004_SPS_transitions.ipynb)
- [005 — Neffint: numerical wake and impedance transforms](examples/005_neffint_transforms.ipynb)
- [006 — SPS kickers: broadband dipolar impedance](examples/006_SPS_kickers.ipynb)
- [007 — SPS resistive wall: iterative resonator fitting](examples/007_SPS_resistive_wall.ipynb)


## Documentation

- **Fit a model:** load data, estimate and inspect bounds, choose a solver, and plot the fit. [Fitting workflow](https://iddefix.readthedocs.io/en/latest/usersguide.html#recommended-workflow)
- **Evaluate and export results:** reconstruct impedance, wakes, and wake potentials, choose finite- or fully decayed impedance, and save results. [Model evaluation](https://iddefix.readthedocs.io/en/latest/usersguide.html#evaluating-the-fitted-model), [Exporting results](https://iddefix.readthedocs.io/en/latest/usersguide.html#saving-data-and-fitted-parameters)
- **Understand the formulas:**  resonator theory, peak-based parameter estimates, and Fourier transform conventions. [Theory guide](https://iddefix.readthedocs.io/en/latest/theory.html)
- **Check the API:** method signatures, arguments, defaults, and return values. [Public API reference](https://iddefix.readthedocs.io/en/latest/iddefix.html)


## Contributors :woman_technologist: :man_technologist:
* Author : Sébastien Joly (sebastien.joly@helmholtz-berlin.de)
* Collaborator :
  * Malthe Raschke (malthe@raschke.dk)
    - Refactored code and PYPI deployment
    - Longitudinal SmartBoundDetermination
    - Example notebooks for extrapolation of analytical and simulated devices
  * Bernardo Abreu Figueiredo (bernardo.abreu.figueiredo@cern.ch):
    - CMA-ES kernel integration from `pymoo`
  * Elena de la Fuente (elena.de.la.fuente.garcia@cern.ch)
    - Extension to broadband resonator formalism Q>0.5
    - Transverse boudns estimation
* Maintainer: Elena de la Fuente (elena.de.la.fuente.garcia@cern.ch)

## Publications about `iddefix`
- S. Joly, *Resonator impedance extrapolation of a partially decayed wake* presentation @ CERN ABP-CEI section meeting [link](https://indico.cern.ch/event/1265710/contributions/5315305/attachments/2621462/4532440/Partially_decayed_wake.pdf)
- S. Joly, PhD Thesis *Recent advances in the CERN PS impedance model and instability simulations following the LHC Injectors Upgrade project* Sapienza Universita di Roma [link](https://hdl.handle.net/11573/1718791)
- M. Raschke, *Evolutionary Algorithms for Wakefields* @ CERN ABP-CEI section meeting [link](https://indico.cern.ch/event/1496532/contributions/6303923/attachments/2992287/5283277/Evolutionary%20algorithms%20for%20Wakefields%20-%20CERN.pdf)
- B. Figueiredo, *Using Xsuite and (CMA-ES) genetic methods to optimize FCC GHS momentum acceptance* @ CERN ABP-CAP section meeting [link](https://indico.cern.ch/event/1510103/#2-using-xsuite-and-genetic-met)
- E. de la Fuente, *Consistent impedance modeling with IDDEFIX* @ FCC impedance meetings [link](https://indico.cern.ch/event/1755291/contributions/7377475/attachments/3388269/6087513/IDDEFIX-FCCeeIM-251126.pdf)

---
###  Nightly Test badges
[![manual_tests_CPU_python11](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/manual_test.yml/badge.svg)](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/manual_test.yml)
[![nightly_tests_CPU_python3.11](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.11.yml/badge.svg)](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.11.yml) [![nightly_tests_CPU_python3.12](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.12.yml/badge.svg)](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.12.yml) [![nightly_tests_CPU_python3.13](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.13.yml/badge.svg)](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.13.yml)
[![nightly_tests_CPU_python3.14](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.14.yml/badge.svg)](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.14.yml) [![nightly_tests_CPU_python3.15](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.15.yml/badge.svg)](https://github.com/ImpedanCEI/IDDEFIX/actions/workflows/nightly_tests_p3.15.yml)
