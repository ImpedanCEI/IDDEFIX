"""Pole-residue model of an impedance."""

import numpy as np

from ._table import display_resonator_table
from .vectorFitting import iterative_vector_fit, starting_poles, vector_fit

PLANES = ("longitudinal", "transverse")


class PoleResidue:
    """Impedance as a sum of poles, with fitting methods.

    The model is

        Z(f) = c * (d + e * s + sum_n r_n / (s - p_n)),    s = 2j * pi * f,

    with ``c = 1`` in the longitudinal and ``c = 1j`` in the transverse
    plane (convention of :mod:`iddefix.resonatorFormulas`). The sum is then
    the transform of the real wake ``W(t) = sum_n r_n exp(p_n t)``, so
    complex poles and residues come in conjugate pairs. ``d`` and ``e``
    are real; in the wake they are the delta functions ``d delta(t)`` and
    ``e delta'(t)``.

    The model can be given directly or fitted with
    :meth:`run_vector_fitting` or :meth:`run_iterative_vector_fitting`.

    Parameters
    ----------
    plane : {"longitudinal", "transverse"}
        Plane of the impedance.
    poles : array_like
        Poles ``p_n`` [rad/s].
    residues : array_like
        Residues ``r_n`` [Ohm/s or Ohm/m/s], one per pole.
    direct_term : float
        Constant term ``d`` [Ohm or Ohm/m].
    proportional_term : float
        Term ``e`` [Ohm s or Ohm/m s].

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
            raise ValueError("plane must be 'longitudinal' or 'transverse'.")
        self.plane = plane
        self.poles = np.asarray(poles, dtype=complex)
        self.residues = np.asarray(residues, dtype=complex)
        self.direct_term = float(direct_term)
        self.proportional_term = float(proportional_term)
        self.rms_errors = None
        self.errors = None

    @property
    def plane_factor(self):
        """``1`` (longitudinal) or ``1j`` (transverse)."""
        return 1.0 if self.plane == "longitudinal" else 1j

    def run_vector_fitting(
        self,
        frequency_data,
        impedance_data,
        n_poles=None,
        poles=None,
        n_iterations=10,
        direct_term=True,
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
        impedance_data : array_like
            Complex impedance [Ohm or Ohm/m].
        n_poles : int, optional
            Number of generated starting poles.
        poles : array_like, optional
            Own starting poles [rad/s] instead of ``n_poles``.
        n_iterations : int
            Number of pole relocations.
        direct_term, proportional_term : bool
            Fit the terms ``d`` and ``e``.
        weights : array_like, optional
            Weight per frequency.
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
            np.asarray(impedance_data) / self.plane_factor,
            poles,
            n_iterations=n_iterations,
            weights=weights,
            direct_term=direct_term,
            proportional_term=proportional_term,
        )
        self._store(fit, impedance_data, verbose)

    def run_iterative_vector_fitting(
        self,
        frequency_data,
        impedance_data,
        max_poles,
        error_limit,
        min_poles=2,
        pole_step=2,
        n_iterations=10,
        direct_term=True,
        proportional_term=False,
        spacing="linear",
        verbose=True,
    ):
        """Add poles until ``max|fit - Z| / max|Z| < error_limit``.

        Keeps the first fit below the limit, else the one with the lowest
        error. The error per number of poles is stored in ``errors``.
        Noise sets a lower limit of the error: a limit below it adds poles
        that fit the noise.

        Parameters
        ----------
        frequency_data, impedance_data : array_like
            As in :meth:`run_vector_fitting`.
        max_poles : int
            Largest number of poles to try.
        error_limit : float
            Required relative error.
        min_poles, pole_step : int
            First number of poles and increment.
        n_iterations, direct_term, proportional_term, spacing
            As in :meth:`run_vector_fitting`.
        verbose : bool
            Print the error for each number of poles.
        """
        fit, self.errors = iterative_vector_fit(
            frequency_data,
            np.asarray(impedance_data) / self.plane_factor,
            max_poles,
            error_limit,
            min_poles=min_poles,
            pole_step=pole_step,
            spacing=spacing,
            verbose=verbose,
            n_iterations=n_iterations,
            direct_term=direct_term,
            proportional_term=proportional_term,
        )
        self._store(fit, impedance_data, verbose)

    def _store(self, fit, impedance_data, verbose):
        if np.ndim(fit.residues) != 1:
            raise ValueError("impedance_data must be one impedance (1D).")
        self.poles, self.residues = fit.poles, fit.residues
        self.direct_term = float(fit.direct_term)
        self.proportional_term = float(fit.proportional_term)
        self.rms_errors = fit.rms_errors
        if verbose:
            rms = np.sqrt(np.mean(np.abs(impedance_data) ** 2))
            print(
                f"{self.poles.size} poles, relative rms error "
                f"{fit.rms_errors[-1] / rms:.2e}"
            )

    def get_impedance(self, frequency_data):
        """Impedance [Ohm or Ohm/m] at ``frequency_data`` [Hz]."""
        s = 2j * np.pi * np.asarray(frequency_data, dtype=float)
        poles_sum = np.sum(self.residues / (s[..., None] - self.poles), axis=-1)
        return self.plane_factor * (
            self.direct_term + self.proportional_term * s + poles_sum
        )

    def get_wake(self, time_data):
        """Wake function [V/C or V/C/m] at ``time_data`` [s], zero for
        ``t < 0``. The delta functions of ``d`` and ``e`` are not included."""
        t = np.asarray(time_data, dtype=float)
        wake = np.real(
            np.sum(
                self.residues * np.exp(np.maximum(t, 0)[..., None] * self.poles),
                axis=-1,
            )
        )
        return np.where(t >= 0, wake, 0.0)

    def to_resonator_parameters(self, display=True, to_markdown=False):
        """Resonator equivalent of the stable complex pole pairs.

        ``p = -alpha + j omega_d`` gives ``fr = |p| / 2pi`` and
        ``Q = |p| / 2alpha``. ``Rs`` is the least-squares fit of the
        residue to that of a resonator with ``Rs = 1``. Real poles
        (including overdamped resonators, Q < 0.5) and ``d``, ``e`` have no
        resonator equivalent and are left out.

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
