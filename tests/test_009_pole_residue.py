"""Pole-residue model and vector fitting: exact recovery of rational models.

Resonator impedances are exactly rational, so vector fitting must recover
their poles and residues to round-off. The fitted residues must also
rebuild the analytical resonator wakes, which checks the plane convention.
"""

import numpy as np
import pytest

from iddefix import PoleResidue
from iddefix.resonatorFormulas import Impedances, Wakes
from iddefix.vectorFitting import (
    iterative_vector_fit,
    starting_poles,
    vector_fit,
)

FREQUENCIES = np.linspace(1e6, 2e9, 800)
TIMES = np.linspace(1e-11, 20e-9, 500)
RESONATORS = np.array([500, 30, 0.5e9, 1200, 80, 1.1e9, 300, 8, 1.7e9])
SECOND_RESONATORS = np.array([10, 30, 0.5e9, 50, 80, 1.1e9, 900, 8, 1.7e9])

IMPEDANCE = {
    "longitudinal": Impedances.n_Resonator_longitudinal_imp,
    "transverse": Impedances.n_Resonator_transverse_imp,
}
WAKE = {
    "longitudinal": Wakes.n_Resonator_longitudinal_wake,
    "transverse": Wakes.n_Resonator_transverse_wake,
}


def test_core_recovers_rational_model():
    poles = np.array([-3e8, -2e7 + 2.5e9j, -2e7 - 2.5e9j, -5e7 + 8e9j, -5e7 - 8e9j])
    residues = np.array([2e9, 3e9 + 1e9j, 3e9 - 1e9j, 5e9 - 2e9j, 5e9 + 2e9j])
    data = PoleResidue(None, poles, residues, direct_term=7.0).get_impedance(
        FREQUENCIES
    )

    fit = vector_fit(
        FREQUENCIES, data, starting_poles(FREQUENCIES, 5), direct_term=True
    )

    np.testing.assert_allclose(
        np.sort_complex(fit.poles), np.sort_complex(poles), rtol=1e-10
    )
    assert fit.direct_term == pytest.approx(7.0, rel=1e-9)
    assert fit.rms_errors[-1] < 1e-9
    assert len(fit.rms_errors) == 11


def test_core_conjugate_structure_and_stability():
    rng = np.random.default_rng(1)
    noise = rng.standard_normal((FREQUENCIES.size, 2)) @ [1, 1j]
    data = IMPEDANCE["longitudinal"](FREQUENCIES, RESONATORS) + 5 * noise
    start = starting_poles(FREQUENCIES, 10)
    start[1::2] *= -1  # unstable starting poles

    fit = vector_fit(FREQUENCIES, data, start, direct_term=True, proportional_term=True)

    assert np.all(fit.poles.real < 0)
    n_real = np.count_nonzero(fit.poles.imag == 0)
    pairs, residue_pairs = fit.poles[n_real:], fit.residues[n_real:]
    np.testing.assert_array_equal(pairs[1::2], pairs[0::2].conj())
    np.testing.assert_array_equal(residue_pairs[1::2], residue_pairs[0::2].conj())
    assert np.isrealobj(fit.direct_term) and np.isrealobj(fit.proportional_term)


def test_core_zero_iterations_keeps_poles():
    start = starting_poles(FREQUENCIES, 6)
    data = IMPEDANCE["longitudinal"](FREQUENCIES, RESONATORS)

    fit = vector_fit(FREQUENCIES, data, start, n_iterations=0)

    np.testing.assert_array_equal(fit.poles, start)
    assert len(fit.rms_errors) == 1


def test_core_several_responses_share_poles():
    data = np.column_stack(
        [
            IMPEDANCE["longitudinal"](FREQUENCIES, RESONATORS),
            IMPEDANCE["longitudinal"](FREQUENCIES, SECOND_RESONATORS),
        ]
    )

    fit = vector_fit(FREQUENCIES, data, starting_poles(FREQUENCIES, 6))

    assert fit.residues.shape == (2, 6)
    assert fit.fitted_response.shape == data.shape
    for residues, expected in zip(fit.residues, [RESONATORS, SECOND_RESONATORS]):
        model = PoleResidue(poles=fit.poles, residues=residues)
        parameters, _ = model.to_resonator_parameters(display=False)
        np.testing.assert_allclose(parameters, expected, rtol=1e-9)


def test_iterative_fit_stops_at_required_order():
    data = IMPEDANCE["longitudinal"](FREQUENCIES, RESONATORS)

    fit, errors = iterative_vector_fit(
        FREQUENCIES, data, max_poles=16, error_limit=1e-8
    )

    assert list(errors) == [2, 4, 6]
    assert fit.poles.size == 6


@pytest.mark.parametrize("plane", ["longitudinal", "transverse"])
def test_vector_fitting_recovers_resonators(plane):
    impedance = IMPEDANCE[plane](FREQUENCIES, RESONATORS)

    model = PoleResidue(plane=plane)
    model.run_vector_fitting(FREQUENCIES, impedance, n_poles=6, verbose=False)
    parameters, mismatch = model.to_resonator_parameters(display=False)

    assert model.poles.size == 6
    np.testing.assert_allclose(parameters, RESONATORS, rtol=1e-9)
    assert np.max(mismatch) < 1e-9
    np.testing.assert_allclose(model.get_impedance(FREQUENCIES), impedance, atol=1e-8)
    expected = WAKE[plane](TIMES, RESONATORS)
    np.testing.assert_allclose(
        model.get_wake(TIMES), expected, atol=1e-9 * np.max(np.abs(expected))
    )


@pytest.mark.parametrize("plane", ["longitudinal", "transverse"])
def test_wake_matches_resonator_wake_at_and_before_zero(plane):
    Rs, Q, fr = 1000.0, 20.0, 1e9
    omega_r = 2 * np.pi * fr
    alpha = omega_r / (2 * Q)
    omega_d = np.sqrt(omega_r**2 - alpha**2)
    pole = -alpha + 1j * omega_d
    if plane == "longitudinal":
        residue = Rs * alpha * (1 + 1j * alpha / omega_d)
    else:
        residue = -1j * Rs * alpha * omega_r / omega_d
    model = PoleResidue(
        plane=plane,
        poles=[pole, pole.conjugate()],
        residues=[residue, residue.conjugate()],
    )

    times = np.array([-1e-9, -1e-12, 0.0, 1e-12, 1e-10, 5e-9])
    expected = WAKE[plane](times, [Rs, Q, fr])
    np.testing.assert_allclose(
        model.get_wake(times), expected, atol=1e-12 * np.max(np.abs(expected))
    )
    assert np.all(model.get_wake(times[:2]) == 0)


def test_iterative_vector_fitting_and_display(capsys):
    impedance = IMPEDANCE["transverse"](FREQUENCIES, RESONATORS)

    model = PoleResidue(plane="transverse")
    model.run_iterative_vector_fitting(
        FREQUENCIES,
        impedance,
        max_poles=16,
        error_limit=1e-8,
        verbose=False,
    )
    model.to_resonator_parameters()

    assert model.poles.size == 6 and list(model.errors) == [2, 4, 6]
    assert "Residue mismatch" in capsys.readouterr().out
    with pytest.raises(ValueError, match="plane"):
        PoleResidue(plane="vertical")
    with pytest.raises(ValueError, match="plane"):
        PoleResidue(plane=None).to_resonator_parameters()
    with pytest.raises(ValueError, match="one response"):
        model.run_vector_fitting(
            FREQUENCIES,
            np.column_stack([impedance, impedance]),
            n_poles=6,
            verbose=False,
        )


def test_polynomial_terms_and_own_poles():
    direct, inductance = 50.0, 2e-8  # Z += 50 Ohm + j omega L
    impedance = (
        IMPEDANCE["longitudinal"](FREQUENCIES, RESONATORS)
        + direct
        + 2j * np.pi * FREQUENCIES * inductance
    )

    model = PoleResidue()
    model.run_vector_fitting(
        FREQUENCIES,
        impedance,
        n_poles=6,
        direct_term=True,
        proportional_term=True,
        verbose=False,
    )

    assert model.direct_term == pytest.approx(direct, rel=1e-8)
    assert model.proportional_term == pytest.approx(inductance, rel=1e-8)
    parameters, _ = model.to_resonator_parameters(display=False)
    np.testing.assert_allclose(parameters, RESONATORS, rtol=1e-8)

    poles = model.poles
    model.run_vector_fitting(
        FREQUENCIES, impedance, poles=poles, n_iterations=0, verbose=False
    )
    np.testing.assert_array_equal(model.poles, poles)
    with pytest.raises(ValueError, match="n_poles"):
        model.run_vector_fitting(FREQUENCIES, impedance)


def test_iterative_vector_fitting_with_weights():
    # Broadband data over six decades: relative weights must enter the fit
    # and the stopping criterion.
    frequencies = np.geomspace(1e3, 1e9, 400)
    poles = -2 * np.pi * np.geomspace(1e3, 1e9, 6)
    residues = -poles * np.geomspace(1, 1e-4, 6)
    data = PoleResidue(None, poles, residues).get_impedance(frequencies)

    model = PoleResidue(plane=None)
    model.run_iterative_vector_fitting(
        frequencies,
        data,
        max_poles=10,
        error_limit=1e-8,
        min_poles=1,
        pole_step=1,
        weights=1 / np.abs(data),
        spacing="log",
        verbose=False,
    )

    relative = np.abs(model.get_impedance(frequencies) / data - 1)
    assert model.poles.size == 6 and relative.max() < 1e-8
    assert model.errors[6] == pytest.approx(relative.max(), rel=1e-6)

    fit, errors = iterative_vector_fit(
        frequencies,
        np.column_stack([data, 2 * data]),
        max_poles=6,
        error_limit=1e-8,
        min_poles=6,
        weights=1 / np.abs(data),
        spacing="log",
    )
    assert errors[6] < 1e-8


def test_separate_weights_for_real_and_imaginary_parts():
    impedance = IMPEDANCE["transverse"](FREQUENCIES, RESONATORS)
    weights = (1 / np.abs(impedance.real) + 1, 1 / np.abs(impedance.imag) + 1)

    model = PoleResidue(plane="transverse")
    model.run_vector_fitting(
        FREQUENCIES, impedance, n_poles=6, weights=weights, verbose=False
    )
    parameters, _ = model.to_resonator_parameters(display=False)
    np.testing.assert_allclose(parameters, RESONATORS, rtol=1e-9)

    # Equal weights in a tuple are the same as one weight array.
    single = vector_fit(
        FREQUENCIES, impedance, starting_poles(FREQUENCIES, 6), weights=weights[0]
    )
    pair = vector_fit(
        FREQUENCIES,
        impedance,
        starting_poles(FREQUENCIES, 6),
        weights=(weights[0], weights[0]),
    )
    np.testing.assert_allclose(pair.poles, single.poles, rtol=1e-12)

    # weights=(w_real, w_imag) refer to Z also in the transverse plane:
    # with noise only in Re Z and almost no weight on it, the clean Im Z
    # alone determines the resonators.
    rng = np.random.default_rng(3)
    noisy = impedance + 0.05 * np.abs(impedance).max() * rng.standard_normal(
        FREQUENCIES.size
    )
    clean_imaginary = (np.full(FREQUENCIES.size, 1e-9), np.ones(FREQUENCIES.size))
    model.run_vector_fitting(
        FREQUENCIES, noisy, n_poles=6, weights=clean_imaginary, verbose=False
    )
    parameters, _ = model.to_resonator_parameters(display=False)
    np.testing.assert_allclose(parameters, RESONATORS, rtol=1e-6)
    with pytest.raises(ValueError, match="tuple of two"):
        vector_fit(
            FREQUENCIES, impedance, starting_poles(FREQUENCIES, 6), weights=(1, 1, 1)
        )
