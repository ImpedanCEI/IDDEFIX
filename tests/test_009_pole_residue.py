"""Pole-residue model and vector fitting: exact recovery of rational models.

Resonator impedances are exactly rational, so vector fitting must recover
their poles and residues to round-off. The fitted residues must also
rebuild the analytical resonator wakes, which checks the plane convention.
"""

import numpy as np
import pytest

import iddefix

FREQUENCIES = np.linspace(1e6, 2e9, 800)
TIMES = np.concatenate([[-1e-9, 0.0], np.linspace(1e-11, 20e-9, 500)])
RESONATORS = np.array([500, 30, 0.5e9, 1200, 80, 1.1e9, 300, 8, 1.7e9])

IMPEDANCE = {
    "longitudinal": iddefix.Impedances.n_Resonator_longitudinal_imp,
    "transverse": iddefix.Impedances.n_Resonator_transverse_imp,
}
WAKE = {
    "longitudinal": iddefix.Wakes.n_Resonator_longitudinal_wake,
    "transverse": iddefix.Wakes.n_Resonator_transverse_wake,
}


@pytest.mark.parametrize("plane", ["longitudinal", "transverse"])
def test_vector_fitting_recovers_resonators(plane):
    impedance = IMPEDANCE[plane](FREQUENCIES, RESONATORS)

    model = iddefix.PoleResidue(plane=plane)
    model.run_vector_fitting(FREQUENCIES, impedance, n_poles=6, verbose=False)
    parameters, mismatch = model.to_resonator_parameters(display=False)

    np.testing.assert_allclose(parameters, RESONATORS, rtol=1e-9)
    assert np.max(mismatch) < 1e-9
    np.testing.assert_allclose(model.get_impedance(FREQUENCIES), impedance, atol=1e-8)
    # Includes t < 0 (zero) and t = 0 (half value, like the resonator wakes)
    expected = WAKE[plane](TIMES, RESONATORS)
    np.testing.assert_allclose(
        model.get_wake(TIMES), expected, atol=1e-9 * np.max(np.abs(expected))
    )


def test_unstable_starting_poles_give_stable_real_model():
    rng = np.random.default_rng(1)
    noise = rng.standard_normal(FREQUENCIES.size) + 1j * rng.standard_normal(
        FREQUENCIES.size
    )
    impedance = IMPEDANCE["longitudinal"](FREQUENCIES, RESONATORS) + 5 * noise
    start = iddefix.vectorFitting.starting_poles(FREQUENCIES, 10)
    start[1::2] *= -1  # unstable starting poles

    model = iddefix.PoleResidue()
    model.run_vector_fitting(
        FREQUENCIES,
        impedance,
        poles=start,
        direct_term=True,
        proportional_term=True,
        verbose=False,
    )

    assert np.all(model.poles.real < 0)
    n_real = np.count_nonzero(model.poles.imag == 0)
    poles, residues = model.poles[n_real:], model.residues[n_real:]
    np.testing.assert_array_equal(poles[1::2], poles[0::2].conj())
    np.testing.assert_array_equal(residues[1::2], residues[0::2].conj())


def test_polynomial_terms_and_own_poles():
    direct, inductance = 50.0, 2e-8  # Z += 50 Ohm + j omega L
    impedance = (
        IMPEDANCE["longitudinal"](FREQUENCIES, RESONATORS)
        + direct
        + 2j * np.pi * FREQUENCIES * inductance
    )

    model = iddefix.PoleResidue()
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

    # Own poles without relocation are kept as they are
    poles = model.poles
    model.run_vector_fitting(
        FREQUENCIES, impedance, poles=poles, n_iterations=0, verbose=False
    )
    np.testing.assert_array_equal(model.poles, poles)
    assert len(model.rms_errors) == 1
    with pytest.raises(ValueError, match="n_poles"):
        model.run_vector_fitting(FREQUENCIES, impedance)


def test_iterative_vector_fitting_and_display(capsys):
    impedance = IMPEDANCE["transverse"](FREQUENCIES, RESONATORS)

    model = iddefix.PoleResidue(plane="transverse")
    model.run_iterative_vector_fitting(
        FREQUENCIES, impedance, max_poles=16, error_limit=1e-8, verbose=False
    )
    model.to_resonator_parameters()

    assert model.poles.size == 6 and list(model.errors) == [2, 4, 6]
    assert "Residue mismatch" in capsys.readouterr().out
    with pytest.raises(ValueError, match="plane"):
        iddefix.PoleResidue(plane="vertical")
    with pytest.raises(ValueError, match="plane"):
        iddefix.PoleResidue(plane=None).to_resonator_parameters()
    with pytest.raises(ValueError, match="one response"):
        model.run_vector_fitting(
            FREQUENCIES,
            np.column_stack([impedance, impedance]),
            n_poles=6,
            verbose=False,
        )


def test_relative_weights_for_broadband_data():
    # Six decades: relative weights must enter the fit and the stopping
    # criterion, otherwise the small high-frequency values are lost. With
    # five poles the weighted error is 0.14 and the unweighted one 0.09, so
    # the limit 0.12 is only passed with six poles if the weights are used.
    frequencies = np.geomspace(1e3, 1e9, 400)
    poles = -2 * np.pi * np.geomspace(1e3, 1e9, 6)
    residues = -poles * np.geomspace(1, 1e-4, 6)
    data = iddefix.PoleResidue(None, poles, residues).get_impedance(frequencies)

    model = iddefix.PoleResidue(plane=None)
    model.run_iterative_vector_fitting(
        frequencies,
        data,
        max_poles=10,
        error_limit=0.12,
        min_poles=1,
        pole_step=1,
        weights=1 / np.abs(data),
        spacing="log",
        verbose=False,
    )

    relative = np.abs(model.get_impedance(frequencies) / data - 1)
    assert model.poles.size == 6 and relative.max() < 1e-8
    assert model.errors[6] == pytest.approx(relative.max(), rel=1e-6)


def test_separate_weights_refer_to_the_impedance_in_the_transverse_plane():
    # The transverse fit uses Z/j, whose real part is Im Z. With noise only
    # in Re Z and almost no weight on it, the clean Im Z alone must
    # determine the resonators.
    impedance = IMPEDANCE["transverse"](FREQUENCIES, RESONATORS)
    rng = np.random.default_rng(3)
    noisy = impedance + 0.05 * np.abs(impedance).max() * rng.standard_normal(
        FREQUENCIES.size
    )
    weights = (np.full(FREQUENCIES.size, 1e-9), np.ones(FREQUENCIES.size))

    model = iddefix.PoleResidue(plane="transverse")
    model.run_vector_fitting(
        FREQUENCIES, noisy, n_poles=6, weights=weights, verbose=False
    )

    parameters, _ = model.to_resonator_parameters(display=False)
    np.testing.assert_allclose(parameters, RESONATORS, rtol=1e-6)
    with pytest.raises(ValueError, match="tuple of two"):
        model.run_vector_fitting(
            FREQUENCIES, impedance, n_poles=6, weights=(1, 1, 1), verbose=False
        )


def test_several_responses_share_poles():
    # PoleResidue holds one response; the public core function fits several.
    second = np.array([10, 30, 0.5e9, 50, 80, 1.1e9, 900, 8, 1.7e9])
    data = np.column_stack(
        [
            IMPEDANCE["longitudinal"](FREQUENCIES, RESONATORS),
            IMPEDANCE["longitudinal"](FREQUENCIES, second),
        ]
    )
    start = iddefix.vectorFitting.starting_poles(FREQUENCIES, 6)

    fit = iddefix.vectorFitting.vector_fit(FREQUENCIES, data, start)

    assert fit.residues.shape == (2, 6)
    assert fit.fitted_response.shape == data.shape
    for residues, expected in zip(fit.residues, [RESONATORS, second]):
        model = iddefix.PoleResidue(poles=fit.poles, residues=residues)
        parameters, _ = model.to_resonator_parameters(display=False)
        np.testing.assert_allclose(parameters, expected, rtol=1e-9)
