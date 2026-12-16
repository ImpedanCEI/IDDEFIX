"""Frequency-domain vector fitting.

Relaxed vector fitting with the fast QR pole identification, written from

[1] B. Gustavsen and A. Semlyen, "Rational approximation of frequency
    domain responses by Vector Fitting", IEEE Trans. Power Delivery,
    vol. 14, no. 3, pp. 1052-1061, 1999.
[2] B. Gustavsen, "Improving the pole relocating properties of vector
    fitting", IEEE Trans. Power Delivery, vol. 21, no. 3, pp. 1587-1592,
    2006.
[3] D. Deschrijver, M. Mrozowski, T. Dhaene, and D. De Zutter,
    "Macromodeling of Multiport Systems Using a Fast Implementation of
    the Vector Fitting Method", IEEE Microwave and Wireless Components
    Letters, vol. 18, no. 6, pp. 383-385, 2008.

The functions are independent of the physics. All responses share one pole
set; response ``m`` is modelled as

    H_m(s) = d_m + e_m * s + sum_n r_mn / (s - p_n),    s = 2j * pi * f.

H_m is the transform of a real time signal, so complex poles and residues
come in conjugate pairs and d_m, e_m are real.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class VectorFitResult:
    """Fitted model. ``residues`` has shape ``(poles,)`` for one response
    and ``(responses, poles)`` for several; ``fitted_response`` has the
    shape of the input response. ``rms_errors[0]`` belongs to the starting
    poles, ``rms_errors[i]`` to relocation ``i``."""

    poles: np.ndarray
    residues: np.ndarray
    direct_term: float | np.ndarray
    proportional_term: float | np.ndarray
    fitted_response: np.ndarray
    rms_errors: list[float]


def vector_fit(
    frequencies,
    response,
    poles,
    n_iterations=10,
    weights=None,
    direct_term=False,
    proportional_term=False,
    enforce_stability=True,
):
    """Fit poles, residues and polynomial terms to frequency-domain data.

    Parameters
    ----------
    frequencies : array_like
        Sample frequencies [Hz].
    response : array_like
        Complex data, shape ``(frequencies,)`` or ``(frequencies, responses)``.
        Several responses share the poles and have their own residues and
        polynomial terms (see Notes).
    poles : array_like
        Starting poles [rad/s]. Only real poles and poles with a positive
        imaginary part are read; their conjugates are added automatically.
    n_iterations : int
        Number of pole relocations. ``0`` only fits residues.
    weights : array_like or tuple of two array_like, optional
        Non-negative weights, shape ``(frequencies,)`` or like ``response``,
        for the real and imaginary parts alike, or a tuple
        ``(real_weights, imaginary_weights)`` with one weight for each part.
    direct_term, proportional_term : bool
        Fit the constant term ``d`` and the term ``e * s`` (off by default).
    enforce_stability : bool
        Mirror poles with a positive real part into the left half-plane.

    Returns
    -------
    VectorFitResult

    Notes
    -----
    Several responses are supported because vector fitting is formulated
    for them (Gustavsen and Semlyen 1999, Deschrijver et al. 2008): the
    poles are the natural frequencies of the system and are the same in
    every response, only the residues differ. Fitting the responses
    together, for example the impedances of one structure at different beam
    or test positions, or the ports of a multiport, gives one consistent
    pole set. :class:`iddefix.PoleResidue` holds one response for now; for
    several, call this function directly.
    """
    s = 2j * np.pi * np.asarray(frequencies, dtype=float).ravel()
    data = np.asarray(response, dtype=complex)
    single_response = data.ndim == 1
    data = data.reshape(s.size, -1)
    weights = _weights(weights, data.shape)
    used = np.array([direct_term, proportional_term], dtype=bool)
    polynomial = np.column_stack([np.ones_like(s), s])[:, used]

    poles = _canonical(poles)
    rms_errors = []
    for iteration in range(n_iterations + 1):
        if iteration:
            poles = _relocate(s, data, weights, poles, polynomial)
            if enforce_stability:
                poles = np.where(poles.real > 0, -poles.conj(), poles)
            poles = _canonical(poles)
        residues, terms, fitted = _residues(s, data, weights, poles, polynomial)
        rms_errors.append(float(np.sqrt(np.mean(np.abs(fitted - data) ** 2))))

    all_terms = np.zeros((data.shape[1], 2))
    all_terms[:, used] = terms
    d, e = all_terms.T
    if single_response:
        residues, d, e, fitted = residues[0], d[0], e[0], fitted[:, 0]
    return VectorFitResult(poles, residues, d, e, fitted, rms_errors)


def starting_poles(frequencies, n_poles, spacing="linear", damping=0.01):
    """Weakly damped pairs ``beta * (-damping +/- 1j)`` at the centres of
    equal (``"linear"``) or equal-ratio (``"log"``) bins over the positive
    frequencies [1]. An odd count adds one real pole at the centre."""
    positive = np.asarray(frequencies, dtype=float)
    positive = positive[positive > 0]
    low, high = positive.min(), positive.max()

    def place(x):
        if spacing == "linear":
            return low + x * (high - low)
        if spacing == "log":
            return low * (high / low) ** x
        raise ValueError("spacing must be 'linear' or 'log'.")

    n_pairs = n_poles // 2
    beta = 2 * np.pi * place((np.arange(n_pairs) + 0.5) / max(n_pairs, 1))
    upper = beta * (-damping + 1j)
    real = [-2 * np.pi * place(0.5)] * (n_poles % 2)
    pairs = np.column_stack([upper, upper.conj()]).ravel()
    return np.concatenate([real, pairs])


def iterative_vector_fit(
    frequencies,
    response,
    max_poles,
    error_limit,
    min_poles=2,
    pole_step=2,
    spacing="linear",
    weights=None,
    verbose=False,
    **fit_options,
):
    """Add poles until the error ``max|W(fit - F)| / max|W(F)|`` is below
    ``error_limit``. ``W(x) = w_r Re(x) + j w_i Im(x)`` applies the fitting
    ``weights`` (default 1, see :func:`vector_fit`). ``fit_options`` go to
    :func:`vector_fit`.

    Returns
    -------
    best_fit, errors
        The first fit below the limit (else the one with the lowest error)
        and a dict ``{n_poles: error}``.
    """
    response = np.asarray(response, dtype=complex)
    real_weights, imaginary_weights = _weights(
        weights, response.reshape(len(frequencies), -1).shape
    )

    def weighted(values):
        values = values.reshape(real_weights.shape)
        return real_weights * values.real + 1j * imaginary_weights * values.imag

    scale = np.abs(weighted(response)).max()
    best_fit, best_error, errors = None, np.inf, {}
    for n_poles in range(min_poles, max_poles + 1, pole_step):
        poles = starting_poles(frequencies, n_poles, spacing)
        fit = vector_fit(frequencies, response, poles, weights=weights, **fit_options)
        deviation = weighted(fit.fitted_response - response)
        errors[n_poles] = float(np.max(np.abs(deviation)) / scale)
        if verbose:
            print(f"poles = {n_poles:3d} | error = {errors[n_poles]:.3e}")
        if errors[n_poles] < best_error:
            best_fit, best_error = fit, errors[n_poles]
        if best_error < error_limit:
            break
    return best_fit, errors


def _canonical(poles):
    """Real poles first, then pairs ``(p, conj(p))`` sorted by Im(p)."""
    poles = np.asarray(poles, dtype=complex).ravel()
    tolerance = 1e-12 * np.max(np.abs(poles))
    real = np.sort(poles[np.abs(poles.imag) <= tolerance].real)
    upper = poles[poles.imag > tolerance]
    upper = upper[np.argsort(upper.imag)]
    pairs = np.column_stack([upper, upper.conj()]).ravel()
    return np.concatenate([real, pairs])


def _basis(s, poles):
    """Partial fractions with real coefficients: a pair contributes
    ``1/(s-p) + 1/(s-p*)`` and ``j/(s-p) - j/(s-p*)``."""
    n_real = np.count_nonzero(poles.imag == 0)
    first = 1 / (s[:, None] - poles[n_real::2])
    second = 1 / (s[:, None] - poles[n_real + 1 :: 2])
    pairs = np.stack([first + second, 1j * (first - second)], axis=2)
    return np.hstack([1 / (s[:, None] - poles[:n_real]), pairs.reshape(s.size, -1)])


def _relocate(s, data, weights, poles, polynomial):
    """One relaxed pole relocation [2]: the new poles are the zeros of the
    weighting function sigma(s) = d~ + sum c~_n basis_n(s)."""
    basis = _basis(s, poles)
    numerator = np.column_stack([basis, polynomial])
    sigma = np.column_stack([basis, np.ones_like(s)])
    n_numerator = numerator.shape[1]

    # Fast QR [3]: eliminate each response's own unknowns and keep only
    # the equations for the shared sigma coefficients.
    rows = []
    for values, w_real, w_imag in zip(data.T, *(w.T for w in weights)):
        block = np.hstack([numerator, -values[:, None] * sigma])
        triangle = np.linalg.qr(_real(block, w_real, w_imag), mode="r")
        rows.append(triangle[n_numerator:, n_numerator:])

    # Relaxation: Re(sum_k sigma(s_k)) = number of samples.
    scale = np.linalg.norm(_real(data, *weights)) / s.size
    rows.append(scale * np.real(np.sum(sigma, axis=0))[None, :])
    matrix = np.vstack(rows)
    rhs = np.zeros(matrix.shape[0])
    rhs[-1] = scale * s.size

    solution = _lstsq(matrix, rhs)
    coefficients, sigma_direct = solution[:-1], solution[-1]
    if abs(sigma_direct) < 1e-8:
        sigma_direct = np.copysign(1e-8, sigma_direct)

    # Zeros of sigma = eigenvalues of A - b c~ / d~ (real state space).
    n_real = np.count_nonzero(poles.imag == 0)
    state = np.diag(poles.real)
    b = np.ones(poles.size)
    for k in range(n_real, poles.size, 2):
        state[k, k + 1], state[k + 1, k] = poles[k].imag, -poles[k].imag
        b[k], b[k + 1] = 2, 0
    return np.linalg.eigvals(state - np.outer(b, coefficients) / sigma_direct)


def _residues(s, data, weights, poles, polynomial):
    """Least-squares residues and polynomial terms for fixed poles."""
    basis = _basis(s, poles)
    matrix = np.column_stack([basis, polynomial])
    solutions = np.array(
        [
            _lstsq(_real(matrix, w_real, w_imag), _real(values, w_real, w_imag))
            for values, w_real, w_imag in zip(data.T, *(w.T for w in weights))
        ]
    )
    c, terms = solutions[:, : poles.size], solutions[:, poles.size :]

    n_real = np.count_nonzero(poles.imag == 0)
    residues = c.astype(complex)
    residues[:, n_real::2] = c[:, n_real::2] + 1j * c[:, n_real + 1 :: 2]
    residues[:, n_real + 1 :: 2] = residues[:, n_real::2].conj()
    return residues, terms, matrix @ solutions.T


def _weights(weights, shape):
    """Real and imaginary weights, each broadcast to ``shape``."""
    if weights is None:
        weights = np.ones(shape[0])
    pair = weights if isinstance(weights, tuple) else (weights, weights)
    if len(pair) != 2:
        raise ValueError("weights must be an array or a tuple of two arrays.")
    return tuple(
        np.broadcast_to(np.asarray(w, dtype=float).reshape(shape[0], -1), shape)
        for w in pair
    )


def _real(values, real_weights, imaginary_weights):
    """Split complex equations into weighted real and imaginary parts."""
    if values.ndim == 2 and real_weights.ndim == 1:
        real_weights, imaginary_weights = (
            real_weights[:, None],
            imaginary_weights[:, None],
        )
    return np.concatenate([real_weights * values.real, imaginary_weights * values.imag])


def _lstsq(matrix, rhs):
    """Least squares with unit column norms (basis entries ~1/omega)."""
    norms = np.linalg.norm(matrix, axis=0)
    norms[norms == 0] = 1
    return np.linalg.lstsq(matrix / norms, rhs, rcond=None)[0] / norms
