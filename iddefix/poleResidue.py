"""Pole-residue model of frequency-domain data."""

import numpy as np

from ._table import display_resonator_table
from .vectorFitting import iterative_vector_fit, starting_poles, vector_fit

PLANES = ("longitudinal", "transverse", None)


class PoleResidue:
    """Frequency-domain data as a sum of poles, with fitting methods.

    The model is

        F(f) = c * (d + e * s + sum_n r_n / (s - p_n)),    s = 2j * pi * f,

    the transform of the real time response
    ``h(t) = d delta(t) + e delta'(t) + sum_n r_n exp(p_n t)``. Complex
    poles and residues therefore come in conjugate pairs, and ``d``, ``e``
    are real. For beam coupling impedances, ``h`` is the wake; ``c = 1`` in
    the longitudinal and ``c = 1j`` in the transverse plane (convention of
    :mod:`iddefix.resonatorFormulas`). For other data, such as the
    permittivity of a material, use ``plane=None`` (``c = 1``).

    The model can be given directly or fitted with
    :meth:`run_vector_fitting` or :meth:`run_iterative_vector_fitting`.

    Parameters
    ----------
    plane : {"longitudinal", "transverse", None}
        Plane of a beam coupling impedance, or ``None`` for other data.
    poles : array_like
        Poles ``p_n`` [rad/s].
    residues : array_like
        Residues ``r_n``, one per pole [data unit / s].
    direct_term : float
        Constant term ``d`` [data unit].
    proportional_term : float
        Term ``e`` [data unit * s].

    Examples
    --------
    >>> model = PoleResidue(plane="longitudinal")
    >>> model.run_vector_fitting(frequency, impedance, n_poles=8)
    >>> model.get_impedance(frequency), model.get_wake(time)
    >>> parameters, mismatch = model.to_resonator_parameters()
    """

    def __init__(
        self,
        plane="longitudinal",
        poles=(),
        residues=(),
        direct_term=0.0,
        proportional_term=0.0,
    ):
        if plane not in PLANES:
            raise ValueError("plane must be 'longitudinal', 'transverse' or None.")
        self.plane = plane
        self.poles = np.asarray(poles, dtype=complex)
        self.residues = np.asarray(residues, dtype=complex)
        self.direct_term = float(direct_term)
        self.proportional_term = float(proportional_term)
        self.rms_errors = None
        self.errors = None

    @property
    def plane_factor(self):
        """``1j`` in the transverse plane, else ``1``."""
        return 1j if self.plane == "transverse" else 1.0

    def run_vector_fitting(
        self,
        frequency_data,
        data,
        n_poles=None,
        poles=None,
        n_iterations=10,
        direct_term=False,
        proportional_term=False,
        weights=None,
        spacing="linear",
        verbose=True,
    ):
        """Fit the model with a fixed number of poles.

        Parameters
        ----------
        frequency_data : array_like
            Frequencies [Hz].
        data : array_like
            Complex data, one value per frequency.
        n_poles : int, optional
            Number of generated starting poles.
        poles : array_like, optional
            Own starting poles [rad/s] instead of ``n_poles``.
        n_iterations : int
            Number of pole relocations.
        direct_term, proportional_term : bool
            Fit the terms ``d`` and ``e``, e.g. a broadband inductive
            impedance ``j omega L`` or the low-frequency part of modes above
            the band. Off by default: in the wake they are delta functions,
            which :meth:`get_wake` and the resonator conversion leave out,
            and ``e * s`` grows without limit outside the band. ``d`` is
            needed e.g. for the high-frequency permittivity of a material.
        weights : array_like or tuple of two array_like, optional
            Weight per frequency for the real and imaginary parts alike, or
            a tuple ``(real_weights, imaginary_weights)`` for Re and Im of
            ``data``. Relative weights fit relative errors, e.g.
            ``1 / abs(data)``, or ``(1 / abs(data.real), 1 / abs(data.imag))``
            when the real and imaginary parts differ much in size.
        spacing : {"linear", "log"}
            Spacing of the generated starting poles.
        verbose : bool
            Print the number of poles and the error.
        """
        if poles is None:
            if n_poles is None:
                raise ValueError("Give n_poles or poles.")
            poles = starting_poles(frequency_data, n_poles, spacing)
        fit = vector_fit(
            frequency_data,
            np.asarray(data) / self.plane_factor,
            poles,
            n_iterations=n_iterations,
            weights=self._fit_weights(weights),
            direct_term=direct_term,
            proportional_term=proportional_term,
        )
        self._store(fit, data, verbose)

    def run_iterative_vector_fitting(
        self,
        frequency_data,
        data,
        max_poles,
        error_limit,
        min_poles=2,
        pole_step=2,
        n_iterations=10,
        direct_term=False,
        proportional_term=False,
        weights=None,
        spacing="linear",
        verbose=True,
    ):
        """Add poles until ``max|W(fit - data)| / max|W(data)| < error_limit``.

        Keeps the first fit below the limit, else the one with the lowest
        error. The error per number of poles is stored in ``errors``.
        ``W(x) = w_r Re(x) + j w_i Im(x)`` applies the ``weights`` (default
        1), which enter the fit as well: with ``weights=1 / abs(data)`` the
        error is the largest relative error.
        Noise sets a lower limit of the error: a limit below it adds poles
        that fit the noise.

        Parameters
        ----------
        frequency_data, data : array_like
            As in :meth:`run_vector_fitting`.
        max_poles : int
            Largest number of poles to try.
        error_limit : float
            Required relative error.
        min_poles, pole_step : int
            First number of poles and increment.
        n_iterations, direct_term, proportional_term, weights, spacing
            As in :meth:`run_vector_fitting`.
        verbose : bool
            Print the error for each number of poles.
        """
        fit, self.errors = iterative_vector_fit(
            frequency_data,
            np.asarray(data) / self.plane_factor,
            max_poles,
            error_limit,
            min_poles=min_poles,
            pole_step=pole_step,
            spacing=spacing,
            weights=self._fit_weights(weights),
            verbose=verbose,
            n_iterations=n_iterations,
            direct_term=direct_term,
            proportional_term=proportional_term,
        )
        self._store(fit, data, verbose)

    def _fit_weights(self, weights):
        """Weights for the fitted data ``data / c``: in the transverse plane
        the real and imaginary parts swap roles."""
        if isinstance(weights, tuple) and self.plane == "transverse":
            return weights[::-1]
        return weights

    def _store(self, fit, data, verbose):
        if np.ndim(fit.residues) != 1:
            raise ValueError("data must be one response (1D).")
        self.poles, self.residues = fit.poles, fit.residues
        self.direct_term = float(fit.direct_term)
        self.proportional_term = float(fit.proportional_term)
        self.rms_errors = fit.rms_errors
        if verbose:
            rms = np.sqrt(np.mean(np.abs(data) ** 2))
            print(
                f"{self.poles.size} poles, relative rms error "
                f"{fit.rms_errors[-1] / rms:.2e}"
            )

    def get_impedance(self, frequency_data):
        """Model ``F`` at ``frequency_data`` [Hz]: the beam coupling
        impedance, or the fitted quantity for ``plane=None``."""
        s = 2j * np.pi * np.asarray(frequency_data, dtype=float)
        poles_sum = np.sum(self.residues / (s[..., None] - self.poles), axis=-1)
        return self.plane_factor * (
            self.direct_term + self.proportional_term * s + poles_sum
        )

    def get_wake(self, time_data):
        """Time response ``h`` at ``time_data`` [s], zero for ``t < 0``:
        the wake function for beam coupling impedances. At ``t = 0`` it
        takes half of the limit ``t -> 0+``, like the resonator wakes
        (fundamental theorem of beam loading). The delta functions of ``d``
        and ``e`` are not included."""
        t = np.asarray(time_data, dtype=float)
        wake = np.real(
            np.sum(
                self.residues * np.exp(np.maximum(t, 0)[..., None] * self.poles),
                axis=-1,
            )
        )
        return np.where(t > 0, wake, np.where(t == 0, 0.5 * wake, 0.0))

    def to_resonator_parameters(self, display=True, to_markdown=False):
        """Resonator equivalent of the stable complex pole pairs.

        ``p = -alpha + j omega_d`` gives ``fr = |p| / 2pi`` and
        ``Q = |p| / 2alpha``. ``Rs`` is the least-squares fit of the
        residue to that of a resonator with ``Rs = 1``. Real poles and
        ``d``, ``e`` are left out: two real poles form an overdamped
        resonator (Q < 0.5) only if their residues have the relation fixed
        by ``Rs``, ``Q`` and ``fr``, which a free fit does not impose. Only
        for beam coupling impedances (``plane`` not ``None``).

        Parameters
        ----------
        display : bool
            Print the parameter table.
        to_markdown : bool
            Print the table as Markdown.

        Returns
        -------
        parameters : ndarray
            Flat ``(Rs, Q, fr)`` per resonator, sorted by ``fr``.
        mismatch : ndarray
            ``|r - r_resonator| / |r|`` per resonator; near zero for a
            pure resonator.
        """
        if self.plane is None:
            raise ValueError(
                "Resonator parameters need plane 'longitudinal' or 'transverse'."
            )
        keep = (self.poles.imag > 0) & (self.poles.real < 0)
        poles, residues = self.poles[keep], self.residues[keep]
        alpha, omega_d, omega_r = -poles.real, poles.imag, np.abs(poles)
        if self.plane == "longitudinal":
            unit = alpha * (1 + 1j * alpha / omega_d)
        else:
            unit = -1j * alpha * omega_r / omega_d

        shunt_impedance = np.real(unit.conj() * residues) / np.abs(unit) ** 2
        mismatch = np.abs(residues - shunt_impedance * unit) / np.abs(residues)
        parameters = np.column_stack(
            [shunt_impedance, omega_r / (2 * alpha), omega_r / (2 * np.pi)]
        )
        order = np.argsort(parameters[:, 2])
        parameters, mismatch = parameters[order], mismatch[order]

        if display:
            display_resonator_table(
                [(f"{Rs:.6g}", f"{Q:.6g}", f"{fr:.3e}") for Rs, Q, fr in parameters],
                to_markdown=to_markdown,
            )
            print("Residue mismatch: " + ", ".join(f"{m:.1e}" for m in mismatch))
            if self.poles.size > 2 * len(parameters):
                print(
                    f"{self.poles.size - 2 * len(parameters)} real or unstable "
                    "poles are not shown."
                )
        return parameters.ravel(), mismatch
