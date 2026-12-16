# Fitting with IDDEFIX

Use `EvolutionaryAlgorithm` (EA) to keep the data, bounds, solver results,
and plots together. The usual workflow is:

1. Create the EA model from impedance, wake, or wake-potential data
2. Remove a baseline if needed, then call `model.estimate_bounds()`
3. Downsample if needed, then fit with `model.run_cmaes()` or `model.run_differential_evolution()`
4. Inspect the result with `model.plot()` or `model.plot_resonator_components()`
5. Retrive the analytical wake function, wake potential or impedance

For a fast pole-residue model without bounds, see
[fitting with vector fitting](#fitting-with-vector-fitting).

## Recommended workflow

This example fits longitudinal cavity impedance from a finite-wake simulation.
Run it from the repository root to load the bundled data, or replace the path
with your own file. The columns contain frequency [GHz], real impedance [Ohm],
and imaginary impedance [Ohm]. The wake length for this example is 25.4 m:

```python
import numpy as np
import matplotlib.pyplot as plt
import iddefix

# Load the impedance
data = np.loadtxt("examples/data/002_impedance_acceleratorCavity_partially_decayed.txt")
frequency = data[:, 0] * 1e9  # Convert GHz to Hz
impedance = data[:, 1] + 1j * data[:, 2]  # Ohm

# Prepare the model
model = iddefix.EvolutionaryAlgorithm(
    frequency,
    impedance,
    plane="longitudinal",
    wake_length=25.4,  # [m]
)

model.remove_baseline() # Remove numerical artifact drift
bounds = model.estimate_bounds(
    prominence=0.01, show_inspect=False, show_table=False,
)
bounds.inspect(show_bounds=True) # plot the peaks and bounds found
bounds.to_table()

# Fit the model, then refine it locally with minimization
model.downsample_data(samples=100, spacing="linear")
model.run_cmaes(maxiter=200, popsize=20)
model.run_minimization_algorithm()

# Inspect the fit in both domains
fig, axes = model.plot_resonator_components(function="impedance", type="abs")
time = np.linspace(-0.1e-9, 20e-9, 1001)  # [s] from the bunch center
fig, axes = model.plot(time, function="wake potential", sigma=50e-12)

# Reconstruct the analytic impedance, wake or wake potential
impedance = model.get_impedance(frequency) # fully decayed
impedance_pd = model.get_impedance(frequency, wake_length=model.wake_length) # partially decayed
wake_function = model.get_wake(time)
wake_potential = model.get_wake_potential(time, sigma=50e-12) # bunch sigma in [s]

# Save the fitted wake and resonator parameters
model.save_txt("cavity_wake.txt", time, function="wake")
model.save_resonator_parameters("cavity_resonators.txt")
```

`estimate_bounds()` sets the resonator count, bound pairs, and starting
estimates on the model. By default, it also displays the estimated components
and a table; this example calls `inspect()` and `to_table()` explicitly instead. The estimator is available
as `model.bounds` (`model.smart_bounds` is an alias).

Local refinement with `model.run_minimization_algorithm()` is optional.
Both global solvers store their results in `evolutionParameters`; local
refinement stores its result in `minimizationParameters`. Evaluation and
plotting prefer local parameters when available. Pass `use_minimization=False`
to inspect the evolutionary fit instead.

`x_data` and `y_data` retain the original inputs. Baseline correction and
downsampling update the domain arrays used for fitting, such as
`impedance_data` or `wake_potential_data`.

## Input domains and units

The constructor's `fitFunction` selects what data you are fitting:

| `fitFunction` | x values | Longitudinal y values | Transverse y values |
| --- | --- | --- | --- |
| `"impedance"` | Frequency [Hz] | Ohm | Ohm/m |
| `"wake"` | Time [s] | V/C | V/C/m |
| `"wake potential"` | Time [s] | V/C | V/C/m |

Use a space in `"wake potential"`. Transverse wakes must already have their
required displacement normalization. Convert exports in V/pC to V/C before
fitting. For a dipolar wake, divide by the driving offset in metres if the
export has not already applied this normalization.

For a Gaussian wake potential, also pass `sigma`, the RMS bunch duration in
seconds. If the bunch length is given in metres, use `sigma = sigma_z / c`.
The time axis is measured from the bunch center and must cover its Gaussian
profile sufficiently on both sides. FFT/deconvolution requires uniform time
sampling.

```python
model = iddefix.EvolutionaryAlgorithm(
    time,
    wake_potential,
    plane="transverse",
    fitFunction="wake potential",
    sigma=sigma,
    wake_length=L,  # Recorded wake length in metres, if finite
)
bounds = model.estimate_bounds()
model.run_cmaes()
```

For time-domain inputs, `estimate_bounds()` transforms the data internally
for peak detection. Fitting still uses the original domain; there is no need
to calculate an FFT or deconvolution separately to construct bounds.

## Peak detection and sampling

`prominence` is an absolute threshold in the detection trace's units, not a
percentage. Pass `prominence=None` to disable that filter. The default trace
is the real impedance, except for the built-in absolute objective, which uses
magnitude. An explicit `impedance_type` overrides this choice.

`fmax` and `fft_samples` control the temporary frequency grid for time-domain
inputs. For direct impedance, `samples=None` retains the existing grid; an
explicit count linearly interpolates the peak-analysis trace. These options
do not change the fitting data or recover features absent from the input.

Use `model.downsample_data(factor=2, show=True)` to reduce the actual fitting
samples, or select an approximate count with `samples=1000`. This selects
original samples without interpolation. Check that narrow resonances remain
resolved and that time grids remain uniform before using FFT/deconvolution.

If no peaks are detected, inspect the data units, time origin, frequency band,
and prominence. A monotonic trace or an endpoint maximum may not identify a
resonance. If you already know the model order, you can supply a resonator
count and use the default bounds or your own bounds instead.

## Choosing bounds

Peak-based estimates are the recommended starting point. Their settings can
be passed directly to `model.estimate_bounds()`, including `Rs_bounds`,
`Q_bounds`, `fres_bounds`, and `q_side`. See the
[estimation formulas](theory.md#peak-based-parameter-estimation) for how peaks
and widths become bound pairs. The [API reference](iddefix.rst) lists defaults.

If peaks are unsuitable but the resonator count is known, supply
`N_resonators` when constructing EA. Missing bounds are generated from the
input spectrum when fitting begins. These broad defaults do not provide
peak-derived starting estimates.

For explicit bounds, supply three pairs per resonator in `(Rs, Q, fr)` order.
The count is inferred from the number of triples:

```python
model = iddefix.EvolutionaryAlgorithm(
    frequency,
    impedance,
    parameterBounds=[(0, 200), (0.1, 100), (0.5e9, 1.5e9)],
    parameterEstimates=[100, 8, 1e9],
)
model.display_parameter_bounds()
```

## Baseline correction

For a linear time-domain baseline, call `model.remove_baseline()` before
`estimate_bounds()`. The slope is fitted to the last 20% of nonnegative time
samples; `fit_interval=(start, stop)` selects another interval in seconds.
Alternatively, use `model.estimate_bounds(remove_baseline=True)` to perform
both steps. A known slope can be passed to `remove_baseline(slope=a)`.

Impedance baseline correction requires `wake_length` in metres. Supply
`sigma` only when that impedance was Gaussian-deconvolved from a wake
potential; omit it for direct impedance or an FFT of a wake function.
Magnitude-only data lack the phase needed for this correction.

Correction clears existing fits and estimates. The removed slope is stored
as `model.baseline_slope`. See the
[linear-baseline model](theory.md#linear-wake-baseline) for its assumptions
and transform.

## Finite-wake correction

Pass `wake_length=L` [m] to EA when the input impedance comes from a truncated
wake. Bounds estimation applies an approximate finite-decay correction to
$R_s$ and enables Hann peak detection by default. Use
`model.estimate_bounds(use_Hann=False)` to disable that detection window.
The fitting data remain unwindowed.

See the [finite-wake correction](theory.md#finite-wake-correction) and
[Hann detection formula](theory.md#hann-peak-detection) for the underlying
approximations. A finite wake can still bias the estimated frequency and Q;
inspect the result before treating peak-derived values as a fit.

## Parameter estimation

The [theory guide](theory.md#peak-based-parameter-estimation) contains the
longitudinal and transverse peak formulas, crossing rules, and bound scaling.
It is a reference for how `estimate_bounds()` works; ordinary fitting starts
with the EA calls above.

## Editing peaks and fitted resonators

Numbers are 1-based, matching the displayed tables. Lists refer to the
numbering before removal; duplicates count once and at least one mode must
remain.

Before fitting, edit peaks through EA:

```python
model.add_peak(2e9, Q=10)
model.remove_peak(2)
```

These methods update the bounds and estimates and clear previous fits.
After fitting, `model.remove_resonator([1, 3])` instead preserves the fitted
values, uncertainties, and bounds of the remaining resonators. To append a
mode manually, provide its parameters and finite bounds for later fitting:

```python
model.add_resonator(
    Rs=100, Q=5, fr=2e9,
    parameter_bounds=[(0, 1000), (0.1, 100), (1.5e9, 2.5e9)],
)
```

A manually added mode detaches the peak estimator because its peak list no
longer describes the model. Existing fitted parameters remain available.

## Evaluating the fitted model

Use `get_impedance(frequency)`, `get_wake(time)`, or
`get_wake_potential(time, sigma=sigma)` to evaluate the fitted resonators on
your chosen grid. Frequency is in Hz, and time and `sigma` are in seconds.
See [input domains and units](#input-domains-and-units) for output units.

`get_impedance()` returns fully decayed impedance by default. Pass
`wake_length=model.wake_length` to use the finite wake length configured for
the fit. The getters prefer local minimization results when available. Pass
`use_minimization=False` to use the evolutionary results.

## Plotting fitted functions

Use `plot()` for the reference data and total model, or
`plot_resonator_components()` to include individual resonators. Both accept
`function="impedance"`, `"wake"`, or `"wake potential"`, independently of the
original fitting domain. Omit `function` to use that domain.

```python
fig, axes = model.plot()  # Use the fitting grid and reference data
fig, axes = model.plot_resonator_components(type="abs")
```

`type` selects `"real"`, `"imag"`, `"abs"`, or `"both"`. Impedance defaults to
magnitude for an absolute objective, including complex reference data;
otherwise it shows real and imaginary panels. Wake plots default to real
values. Changing the displayed part does not change the objective or fit.

Passing `x_data` evaluates the fitted model directly on that grid. It does
not resample or modify the reference data. Data are overlaid automatically
only when the function and grid match the fitting data. Pass `y_data`
explicitly to compare other data on the requested grid.

```python
frequency_plot = np.linspace(0.1e9, 3e9, 2001)
fig, axes = model.plot(frequency_plot, function="impedance", type="abs")
time_plot = np.linspace(-1e-9, 30e-9, 2001)
fig, axes = model.plot(time_plot, function="wake")
fig, axes = model.plot(time_plot, function="wake potential", sigma=1e-10)
```

Frequency is in Hz; time and Gaussian RMS duration `sigma` are in seconds.
Omitting `x_data` requires a stored grid in the selected domain. Impedance
uses the model's `wake_length` by default; an explicit value overrides it
for that plot. Gaussian potentials use the stored `sigma`, or 1e-10 s if
unset. Plotting leaves both stored settings unchanged.

Both methods return `(figure, axes)`, with a one-dimensional array of axes.
Use `show=False` to customize the figure before displaying it in a notebook:

```python
fig, axes = model.plot(type="abs", scale="loglog", show=False)
axes[0].set_title("Fitted impedance")
fig.tight_layout()
plt.show()
```

The existing `figsize`, `dpi`, `cmap`, line-style dictionaries, and additional
Matplotlib subplot arguments remain available. Individual magnitudes do not
necessarily sum to the magnitude of the total complex impedance.

## Transforming wakes and impedance with Neffint

Use these transforms when you have sampled data and want to work in the other
domain. They accept increasing, nonuniform input grids and evaluate on the
output grid you supply.

- **Impedance to wake:** use `compute_ineffint()` with frequency in Hz
- **Wake to impedance:** use `compute_neffint()` with time in seconds and a point-charge wake in V/C or V/C/m
- **Plane:** set `plane="transverse"` for transverse data. Both wrappers apply the plane convention internally

```python
# Reconstruct the transverse point-charge wake on a time grid [s]
time, wake = iddefix.compute_ineffint(
    frequency, impedance, times=time, plane="transverse", adaptative=False,
)

# Evaluate the wake's impedance on the requested frequency grid [Hz]
frequency, reconstructed = iddefix.compute_neffint(
    time, wake, frequencies=frequency, plane="transverse", adaptative=False,
)
```

Use `adaptative=False` to integrate the supplied samples directly. The default
`adaptative=True` refines the grid using interpolated data. Reconstructing in
both directions can give different results because the input bandwidth,
time window, and sampling are finite.

For the inverse transform, use **`fmax` and `rolloff`** to soften the upper
frequency edge. For example, `fmax=70e9, rolloff=30/70` tapers from 70 to
100 GHz. If the taper extends beyond the table, it applies the same cosine
weight to the last complex impedance value beyond the final sample. This assumes a continuation beyond the table, so check its effect on
the short-range wake. Use `enforce_causality=True` to set negative-time
samples to zero after inversion.

See [Neffint transforms in the theory guide](theory.md#neffint-transforms)
for conventions and numerical limits.

## Saving data and fitted parameters

Use **`save_txt()`** to evaluate a fitted function and save its arrays with
column units and metadata. Supply a new grid, or omit it to use the stored grid
for that function.

```python
# Export functions from the same fitted resonator model
model.save_txt("impedance.txt", frequency, function="impedance")
model.save_txt("wake.txt", time, function="wake")
model.save_txt("wake_potential.txt", time, function="wake_potential", sigma=50e-12)

# Use the simulated wake length for a finite-wake impedance export
model.save_txt(
    "finite_impedance.txt", frequency,
    function="impedance", wake_length=model.wake_length,
)
```

- **Function:** defaults to the fitting domain; `"wake function"` and `"wake potential"` are also accepted
- **Evaluation:** uses the public getters, including their caching of missing grids and wake arrays
- **Parameters:** prefer the locally refined fit; set `use_minimization=False` for the evolutionary result
- **Impedance:** fully decayed by default, following `get_impedance()`; pass a length in metres for finite-wake data
- **Potential:** `sigma` is in seconds; omitted values use the stored duration or 1e-10 s
- **Header:** one metadata line records the function, plane, and relevant settings, followed by the column labels. Use `header` to add a note on a separate line above the metadata

You can still export **supplied arrays** without fitted parameters. Column
labels describe their units. For supplied arrays, pass any relevant settings
explicitly.

```python
model.save_txt(
    "simulation.txt", frequency, impedance,
    x_name="Frequency [Hz]", y_name="Impedance [Ohm]",
    header="Source: cavity simulation",
)
frequency_loaded, impedance_loaded = model.read_txt("simulation.txt")
```

For **selected columns**, pass `usecols` and `as_dict=True`. Dictionary keys
follow the selected unit labels and column order. Missing or duplicate labels
use numeric keys so every column is retained. Tuple output requires at least
two selected columns. For external files, set `skiprows` to the number of
leading rows to skip; `skiprows=0` suffices when headers are `#` comments.

Use **`save_resonator_parameters()`** for the parameter table instead of sampled
data. It includes the plane's shunt-impedance units and available uncertainties,
using **17 significant digits** to preserve float64 values.

```python
model.save_resonator_parameters("resonators.md")
with open("resonators.md", encoding="utf-8") as file:
    model.load_resonator_parameters(file.read())
```

**Extensions:** existing suffixes such as `.txt`, `.dat`, and `.md` are preserved.
If no extension is supplied, both export methods add `.txt`.
The extension does not change the output format: `save_txt()` writes numerical
columns, while `save_resonator_parameters()` writes a pipe-separated table.
`read_txt()` loads numerical columns without restoring metadata to the model.
The parameter loader takes **file contents**, rather than a filename.

## Uncertainties

Uncertainty estimates are off by default. Enable them with
`compute_uncertainties=True`, or request them after fitting with
`model.get_uncertainties()`. See
[parameter uncertainty estimates](theory.md#parameter-uncertainty-estimates)
for the assumptions; these are local least-squares estimates, not a model
selection criterion.

## Direct SmartBounds API

Use the standalone estimator for interactive peak selection or separate
peak-analysis tools. Automatic bound estimation for an EA fit should normally
use `model.estimate_bounds()`.

In a notebook with the ipympl backend, create the interactive estimator, pick
peaks, finish with **Done**, and apply it to EA:

```python
%matplotlib ipympl
bounds = iddefix.SmartBoundDetermination(
    frequency, impedance, plane=model.plane, interactive=True,
)
await bounds.wait_for_selection()
model.apply_bounds(bounds)
```

Applying bounds updates the model count and starting estimates and clears
previous fits. If you edit a standalone estimator with `add_peak()` or
`remove_peak()`, apply it again afterward. For its complete settings, see
`SmartBoundDetermination` in the [API reference](iddefix.rst).

## Fitting with vector fitting

`PoleResidue` describes frequency-domain data as a sum of poles and residues
and fits them with vector fitting. It needs no bounds or starting estimates
and fits in milliseconds to a fraction of a second. Use it for a fast first
model of fully decayed data, for broadband spectra such as a resistive wall,
and for data that are not beam coupling impedances, such as the
permittivity of a material. For partially decayed wakes, fit the EA with
`wake_length` instead (see [limitations](#limitations-of-vector-fitting)).

This example fits the fully decayed cavity impedance:

```python
import numpy as np
import iddefix

# Load the impedance
data = np.loadtxt("examples/data/002_impedance_acceleratorCavity_fully_decayed.txt")
frequency = data[:, 0] * 1e9  # Convert GHz to Hz
impedance = data[:, 1] + 1j * data[:, 2]  # Ohm

# Fit poles and residues, adding poles until the error is below 1%
model = iddefix.PoleResidue(plane="longitudinal")
model.run_iterative_vector_fitting(
    frequency, impedance, max_poles=20, error_limit=0.01,
)

# Resonator equivalent of the complex pole pairs
parameters, mismatch = model.to_resonator_parameters()

# Evaluate the model
time = np.linspace(0, 50e-9, 1001)  # [s]
impedance_fit = model.get_impedance(frequency)
wake_function = model.get_wake(time)
```

The iterative fit tries 2, 4, 6, … poles and keeps the first model whose
error is below `error_limit`; here it stops at 6 poles, which are three
resonators. The error per number of poles is stored in `model.errors`. With a
known model order, use `model.run_vector_fitting(frequency, impedance, n_poles=6)`,
or pass your own starting poles in rad/s with `poles=`.

The fitted model is stored in `model.poles`, `model.residues`,
`model.direct_term`, and `model.proportional_term`. It can also be created
directly from known values, for example
`iddefix.PoleResidue(plane="transverse", poles=poles, residues=residues)`.
See the [pole-residue formalism](theory.md#pole-residue-formalism) for the
model and its relation to resonators, and the
[vector fitting theory](theory.md#fitting-pole-residue-models-with-vector-fitting)
for the algorithm.

### Planes and other data

- **Longitudinal and transverse**: set `plane` as for the EA. A transverse
  impedance is fitted as $Z_\perp/i$, so the poles describe the wake directly
- **Other data**: use `plane=None` for responses that are not beam coupling
  impedances. The
  model is then fitted to the data as they are, and the resonator conversion
  is not available
- **Polynomial terms**: `direct_term=True` and `proportional_term=True` add the
  terms $d$ and $e\thinspace s$, for example a broadband inductive impedance
  $i\omega L$ or the low-frequency part of modes above the band. In the wake
  they are delta functions, which `get_wake` and the resonator conversion
  leave out, and $e\thinspace s$ grows without limit outside the band, so both
  are off by default. Enable `direct_term` for a material's high-frequency
  permittivity $\varepsilon_\infty$

### Weights and starting poles

Without weights, the fit minimises the absolute error, which favours the
largest values. For data that span several orders of magnitude, use relative
weights:

```python
model.run_iterative_vector_fitting(
    frequency, impedance, max_poles=30, error_limit=0.01, spacing="log",
    weights=(1 / np.abs(impedance.real), 1 / np.abs(impedance.imag)),
)
```

- **One array** weights the real and imaginary parts alike, for example
  `1 / np.abs(impedance)`
- **A tuple** `(real_weights, imaginary_weights)` weights them separately.
  It always refers to the real and imaginary parts of the data you pass,
  also in the transverse plane
- **Spacing**: `spacing="log"` places the starting poles evenly on a
  logarithmic frequency axis, which suits broadband data over many decades.
  The default `"linear"` suits resonances spread over a linear band
- **Error measure**: the iterative fit uses the same weights for its error,
  so with relative weights `error_limit` is a relative error

### Resonator parameters

`to_resonator_parameters()` converts the stable complex pole pairs and returns
a flat `(Rs, Q, fr)` array, sorted by frequency, together with the residue
mismatch per resonator. The table uses the same layout as the EA. A
mismatch near zero means the pole pair is a resonator; a large mismatch means
the pair only approximates one. Real poles are not converted; the table
states how many were left out. Two real poles form an overdamped resonator
($Q<0.5$) only if their residues have the relation fixed by $R_s$, $Q$, and
$f_r$, which a free fit does not impose.

### Limitations of vector fitting

- **Partially decayed wakes**: a truncated wake has no poles, so vector
  fitting underestimates $R_s$ and $Q$ of modes that have not decayed. A Hann
  window does not help, because it turns every mode into three poles. Use the
  EA with `wake_length`
- **Noise**: more poles always reduce the error. An `error_limit` below the
  noise level adds poles that fit the noise
- **Outside the band**: vector fitting does not enforce passivity or other
  physical constraints. Evaluate the model over a wide band, for example
  $\operatorname{Re}Z_\parallel\geq0$, before using it in a time-domain solver
- **Several responses**: `PoleResidue` fits one response. To fit several
  responses with shared poles, call `iddefix.vectorFitting.vector_fit`
  directly

The notebooks [008](examples/008_vector_fitting_impedances.ipynb) and
[009](examples/009_vector_fitting_materials.ipynb) show these steps for
impedances, including a comparison with the EA, and for the permittivity of
water.
