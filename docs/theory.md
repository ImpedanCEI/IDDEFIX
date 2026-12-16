Theory
===

```{contents}
:depth: 3
```

## Longitudinal Resonator formalism


The longitudinal impedance of a purely resonant structure can be modeled by an equivalent
parallel RLC (Resistor, Inductor, Capacitor) resonator circuit.

### Impedance resonator formula

The longitudinal shunt impedance $R_s$ and impedance $Z_\parallel$ are measured
in ohms. Both the fully decayed and finite formulas support $Q>0$. For a fully
decayed wake, the single-resonator impedance is

$$
Z_{\parallel}(\omega)=
\frac{R_s}{1+iQ\left(\frac{\omega}{\omega_r}-\frac{\omega_r}{\omega}\right)}.
$$

For a wake truncated after the length $L$, define

$$
B=\frac{\omega_r}{2Q}, \qquad
C=\omega_r\sqrt{1-\frac{1}{4Q^2}}, \qquad
T=\frac{L}{c}, \qquad
p=B+i\omega.
$$

#### Underdamped $Q\geq0.5$

For $Q\geq0.5$, its finite Fourier transform is

$$
Z_{\parallel,T}(\omega)=
\frac{R_s\omega_r}{Q}
\frac{i\omega+e^{-pT}\left[-i\omega\cos(CT)
+\left(C^2+Bp\right)\frac{\sin(CT)}{C}\right]}
{C^2+p^2}.
$$

#### Critically damped $Q=0.5$

At $Q=0.5$, $C=0$ and the finite ratio is evaluated using

$$
\lim_{C\to0}\frac{\sin(CT)}{C}=T.
$$

#### Overdamped $Q<0.5$

For the overdamped branch, $0<Q<0.5$, define

$$
D=\omega_r\sqrt{\frac{1}{4Q^2}-1}.
$$

The finite transform is then

$$
Z_{\parallel,T}(\omega)=
\frac{R_s\omega_r}{Q}
\frac{i\omega+e^{-pT}\left[-i\omega\cosh(DT)
+\left(-D^2+Bp\right)\frac{\sinh(DT)}{D}\right]}
{p^2-D^2}.
$$

This follows from the substitutions
$$
C^2=-D^2, \quad \cos(CT)=\cosh(DT), \quad \sin(CT)/C=\sinh(DT)/D
$$

The implementation combines the hyperbolic terms with $e^{-BT}$ through the
positive decay rates $B-D$ and $B+D$ to avoid numerical overflow.

For multiple resonators, the contributions add linearly:

$$
\bar Z_{\parallel}(\omega)=
\sum^{N}_{n=1}Z_{\parallel}(\omega,R_{s,n},Q_n,\omega_{r,n}).
$$

Both found in the `Impedances` class as the functions `Resonator_longitudinal_imp` and `n_Resonator_longitudinal_imp`.

The three parameters are the shunt impedance $R_s$, quality factor $Q$, and
resonant frequency $f_r=\omega_r/(2\pi)$.

Equivalently, the wake function can be described by these three parameters.

### Wake function resonator formula

The longitudinal wake function supports all $Q>0$ through underdamped,
critically damped, and overdamped branches. The expression below shows the
underdamped branch, $Q>0.5$.

#### Single:

$$
w_{\parallel}(t)=R_s\frac{\omega_r}{Q}e^{-Bt}
\left[\cos(Ct)-\frac{B}{C}\sin(Ct)\right].
$$

#### Multiple:

$$
\bar w_{\parallel}(t)=
\sum^{N}_{n=1}w_{\parallel}(t,R_{s,n},Q_n,\omega_{r,n}).
$$

Both found in the `Wakes` class as the functions `Resonator_longitudinal_wake` and `n_Resonator_longitudinal_wake`.

### Wake potential resonator formula

The wake potential is the point wake convolved with a Gaussian bunch of RMS
duration $\sigma$. Unlike the causal point wake, it can be nonzero for $t<0$.

#### Underdamped $Q>0.5$

The point-wake oscillation can be written as $e^{-Bt}e^{iCt}=e^{-at}$
with $a=B-iC$. For the normalized Gaussian profile
$\lambda_\sigma(t)=e^{-t^2/(2\sigma^2)}/(\sqrt{2\pi}\sigma)$,
completing the square gives

$$
K_\sigma(a,t)=\int_0^\infty e^{-as}\lambda_\sigma(t-s)\,ds
=\frac{1}{2}e^{a^2\sigma^2/2-at}
\operatorname{erfc}\left(\frac{a\sigma^2-t}{\sqrt{2}\sigma}\right).
$$

For $a=B-iC$, factor out the real decay and Gaussian envelope. The remaining
complex factor is

$$
\mathcal{A}_\sigma(t)=e^{i(Ct-BC\sigma^2)}
\operatorname{erfc}\left(
-\frac{t-B\sigma^2+iC\sigma^2}{\sqrt{2}\sigma}
\right).
$$

Hence

$$
2K_\sigma(B-iC,t)=e^{(B^2-C^2)\sigma^2/2-Bt}
\mathcal{A}_\sigma(t).
$$

The transverse sine is the imaginary part of $e^{iCt}$. Longitudinally, the
real part of $(1+iB/C)e^{iCt}$ gives $\cos(Ct)-(B/C)\sin(Ct)$. Thus the same
auxiliary factor supplies both wake-potential formulas.

The longitudinal wake potential is

$$
W_{\parallel}(t)=
R_sB\,e^{(B^2-C^2)\sigma^2/2-Bt}
\left[
\operatorname{Re}\mathcal{A}_\sigma(t)
-\frac{B}{C}\operatorname{Im}\mathcal{A}_\sigma(t)
\right].
$$

#### Critically damped $Q=0.5$

At $Q=0.5$, the same decay parameter becomes real:
$a=B-iC=\omega_r$. In the overdamped branch, the two real decay rates are
$a=B-D$ and $a=B+D$. For a real rate $a>0$, define the Gaussian
convolutions of $e^{-as}$ and its first-moment $s e^{-as}$ as:

$$
I_\sigma(a,t)=\int_0^\infty e^{-as}\lambda_\sigma(t-s)\,ds
=\frac{1}{2}
e^{a^2\sigma^2/2-at}
\operatorname{erfc}\left(\frac{a\sigma^2-t}{\sqrt{2}\sigma}\right),
$$

$$
J_\sigma(a,t)=\int_0^\infty s e^{-as}\lambda_\sigma(t-s)\,ds
=-\frac{\partial I_\sigma(a,t)}{\partial a}
=(t-a\sigma^2)I_\sigma(a,t)
+\frac{\sigma}{\sqrt{2\pi}}e^{-t^2/(2\sigma^2)}.
$$

At $Q=0.5$, $B=\omega_r$ and the longitudinal potential is

$$
W_\parallel(t)=2R_s\omega_r
\left[I_\sigma(\omega_r,t)-\omega_rJ_\sigma(\omega_r,t)\right].
$$

#### Overdamped $0<Q<0.5$

The two decay rates $B-D$ and $B+D$ give

$$
W_\parallel(t)=\frac{R_s\omega_r}{2Q}
\left[
\left(1-\frac{B}{D}\right)I_\sigma(B-D,t)
+\left(1+\frac{B}{D}\right)I_\sigma(B+D,t)
\right].
$$

For multiple resonators, the contributions add linearly:

$$
\bar W_{\parallel}(t)=
\sum^{N}_{n=1}W_{\parallel}(t,R_{s,n},Q_n,\omega_{r,n},\sigma).
$$

For numerical stability, the code evaluates the real-rate convolutions using
$\operatorname{erfcx}(z)=e^{z^2}\operatorname{erfc}(z)$ when $z\geq0$.
It computes the slow overdamped rate as
$B-D=\omega_r^2/(B+D)$ to avoid subtracting nearly equal values.
For the complex kernel, the implementation uses the Faddeeva function
$w(iz)=e^{z^2}\operatorname{erfc}(z)$ and selects its stable branch.

All three branches are implemented by `Resonator_longitudinal_wake_potential`
and `n_Resonator_longitudinal_wake_potential`.

## Transverse Resonator formalism

The transverse shunt impedance $R_s$ and impedance $Z_\perp$ are measured in
ohms per metre. Both the fully decayed and finite formulas support $Q>0$. For
a fully decayed wake, the single-resonator impedance is

$$
Z_\perp(\omega)=
\frac{\omega_r}{\omega}
\frac{R_s}{1+iQ\left(\frac{\omega}{\omega_r}-\frac{\omega_r}{\omega}\right)}.
$$

Using the definitions of $B$, $C$, $T$, and $p$ above, the finite transverse
impedance for $Q\geq0.5$ is

$$
Z_{\perp,T}(\omega)=
\frac{iR_s\omega_r^2}{Q\left(C^2+p^2\right)}
\left[
1-e^{-pT}\left(\cos(CT)+p\frac{\sin(CT)}{C}\right)
\right].
$$

At $Q=0.5$, the same limit $\sin(CT)/C\to T$ keeps this expression finite.
For $0<Q<0.5$, the transverse expression becomes

$$
Z_{\perp,T}(\omega)=
\frac{iR_s\omega_r^2}{Q\left(p^2-D^2\right)}
\left[
1-e^{-pT}\left(\cosh(DT)+p\frac{\sinh(DT)}{D}\right)
\right].
$$

It is also evaluated using the stable decay-rate form. For multiple resonators,

$$
\bar Z_\perp(\omega)=
\sum^{N}_{n=1}Z_\perp(\omega,R_{s,n},Q_n,\omega_{r,n}).
$$

These formulas are implemented by `Resonator_transverse_imp` and
`n_Resonator_transverse_imp`.

### Behavior around zero frequency

The apparent singularities in the fully decayed formulas are removable. With
$x=\omega/\omega_r$ and the Fourier convention used here, their low-frequency
behavior is

$$
Z_\parallel(\omega)=\frac{iR_s}{Q}x+R_s\mathcal{O}(x^2),
\qquad
Z_\perp(\omega)=\frac{iR_s}{Q}+\frac{R_s}{Q^2}x+R_s\mathcal{O}(x^2).
$$

Consequently, their analytical DC values are

$$
Z_\parallel(0)=0,
\qquad
Z_\perp(0)=\frac{iR_s}{Q}.
$$

Truncating a wake at time $T$ changes its area. The finite longitudinal DC
value is the truncation boundary term

$$
Z_{\parallel,T}(0)=\frac{R_s\omega_r}{Q}
\begin{cases}
e^{-BT}\dfrac{\sin(CT)}{C}, & Q>0.5, \\
Te^{-BT}, & Q=0.5, \\
e^{-BT}\dfrac{\sinh(DT)}{D}, & 0<Q<0.5.
\end{cases}
$$

It is generally nonzero and real, but converges to zero as $T\to\infty$. The
finite transverse DC value is generally nonzero and imaginary,

$$
Z_{\perp,T}(0)=i\int_0^T W_\perp(t)\,dt,
$$

and converges to $iR_s/Q$ as $T\to\infty$. At $T=0$, both finite transforms
vanish. The nonzero finite longitudinal value and the associated impedance
ripples are both consequences of the abrupt wake truncation.

### Wake function resonator formula

The transverse wake function supports all $Q>0$ through underdamped,
critically damped, and overdamped branches. For the underdamped range $Q>0.5$,
the single-resonator expression is

$$
w_\perp(t)=
R_s\frac{\omega_r^2}{QC}e^{-Bt}\sin(Ct).
$$

For multiple resonators,

$$
\bar w_\perp(t)=
\sum^{N}_{n=1}w_\perp(t,R_{s,n},Q_n,\omega_{r,n}).
$$

These formulas are implemented by `Resonator_transverse_wake` and
`n_Resonator_transverse_wake`.

### Wake potential resonator formula

The transverse wake potential uses the same Gaussian bunch profile and the
same $I_\sigma$ and $J_\sigma$ defined for the longitudinal potential.

#### Underdamped $Q>0.5$

Using $\mathcal{A}_\sigma(t)$ defined above,

$$
W_\perp(t)=
R_s\frac{\omega_rB}{C}
e^{(B^2-C^2)\sigma^2/2-Bt}
\operatorname{Im}\mathcal{A}_\sigma(t).
$$

#### Critically damped $Q=0.5$

$$
W_\perp(t)=2R_s\omega_r^2J_\sigma(\omega_r,t).
$$

#### Overdamped $0<Q<0.5$

$$
W_\perp(t)=\frac{R_s\omega_r^2}{2QD}
\left[I_\sigma(B-D,t)-I_\sigma(B+D,t)\right].
$$

For multiple resonators,

$$
\bar W_\perp(t)=
\sum^{N}_{n=1}W_\perp(t,R_{s,n},Q_n,\omega_{r,n},\sigma).
$$

All three branches are implemented by `Resonator_transverse_wake_potential`
and `n_Resonator_transverse_wake_potential`.

## Relations between wake, wake potential, and impedance

Let $u$ denote either the longitudinal plane $\parallel$ or the transverse
plane $\perp$, and define

$$
\kappa_\parallel=1, \qquad \kappa_\perp=i.
$$

### Wake and impedance

With $\omega=2\pi f$, the IDDEFIX convention relates impedance and wake through

$$
Z_u(\omega)=
\kappa_u\mathcal{F}\!\left\{w_u\right\}(\omega)=
\kappa_u\int_{-\infty}^{\infty}w_u(t)e^{-i\omega t}\,dt.
$$

#### Numerical FFT

The Fourier transform is evaluated numerically by `compute_fft`. For evenly
spaced samples $t_n=t_0+n\Delta t$, it computes

$$
Z^{\mathrm{FFT}}(f_k)=
\Delta s\,e^{-2\pi i f_k t_0}
\sum_{n=0}^{N-1}x_n e^{-2\pi i f_k n\Delta t},
\qquad \Delta s=c\Delta t.
$$

The factor $\Delta s$ normalizes NumPy's unnormalized FFT as an integral over
distance. Therefore, when $x_n$ contains a wake sampled as a function of time,
pass $x_n=w_u(t_n)/c$ to approximate the time integral above. The phase factor
$e^{-2\pi i f_k t_0}$ restores the physical origin of the samples because
`numpy.fft.fft` treats the first array element as if it occurred at $t=0$.

### Neffint transforms

[Neffint](https://github.com/neffint/neffint) uses Filon-type Fourier integration
on nonuniform grids. See the [upstream Neffint documentation](https://neffint.readthedocs.io/en/latest/)
for its integration and interpolation methods.

IDDEFIX wraps the integrator in two directions:

- **`compute_neffint()`** integrates the sampled point-charge wake and returns complex impedance. Pass the wake in V/C or V/C/m directly
- **`compute_ineffint()`** integrates the supplied nonnegative-frequency impedance and returns a real point-charge wake. It uses conjugate symmetry to account for negative frequencies

With the plane factor $\kappa_u$ defined above, the inverse over a band
$[f_{\min},f_{\max}]$ is

$$
w_u(t)=2\operatorname{Re}
\int_{f_{\min}}^{f_{\max}}
\frac{Z_u(f)}{\kappa_u}e^{2\pi i f t}\,df.
$$

Both wrappers apply the plane factors internally. The inverse assumes the
spectrum supplied to it is the spectrum to integrate. A sharp band edge can
produce ringing, especially near a wake discontinuity. A finite input wake
window likewise affects forward impedance. Adaptive refinement works from
interpolated samples, so its accuracy still depends on the original data.

**Frequency taper.** For the inverse transform, a positive rolloff $r$ leaves
the spectrum unchanged through $f_0$ (the `fmax` argument) and multiplies it above that point
by the cosine weight

$$
\frac{1}{2}\left[1+\cos\left(\pi\frac{f-f_0}{f_1-f_0}\right)\right],
\qquad f_1=f_0(1+r).
$$

The integral ends at $f_1$. Beyond the last tabulated frequency, the taper
applies the same cosine weight to the last complex impedance value.
Tapering can reduce ringing and change the reconstructed short-range wake.
Causality enforcement clips the negative-time result after integration.

### Finite wakes

Since point-charge wakes are causal, a wake truncated at $T$ gives

$$
Z_{u,T}(\omega)=
\kappa_u\int_0^T w_u(t)e^{-i\omega t}\,dt.
$$

### Wake potential and convolution

For either plane, the wake potential is the convolution of the wake function
with the normalized Gaussian bunch profile

$$
\lambda_\sigma(t)=
\frac{1}{\sqrt{2\pi}\sigma}
e^{-t^2/(2\sigma^2)},
$$

so that

$$
W_u(t)=
\left(w_u*\lambda_\sigma\right)(t)=
\int_{-\infty}^{\infty}
w_u(t-\tau)\lambda_\sigma(\tau)\,d\tau.
$$

This convolution is implemented by `compute_convolution`. The convolution
theorem gives

$$
\mathcal{F}\!\left\{W_u\right\}(\omega)=
\frac{Z_u(\omega)}{\kappa_u}
\mathcal{F}\!\left\{\lambda_\sigma\right\}(\omega).
$$

### Impedance from wake-potential deconvolution

Consequently, deconvolution of a wake potential recovers the impedance through

$$
Z_u(\omega)=
\kappa_u
\frac{\mathcal{F}\!\left\{W_u\right\}(\omega)}
{\mathcal{F}\!\left\{\lambda_\sigma\right\}(\omega)}.
$$

Because `compute_deconvolution` builds a Gaussian profile containing a `1/c`
factor, pass `W_u / c` to recover the normalization above; multiply the
transverse result by $i$.

### Sign and coordinate conventions

```{important}
**Conventions when exchanging wake data**

IDDEFIX uses $t>0$ behind the source, lowercase $w$ for the point-charge
wake function, and uppercase $W$ for the bunch wake potential. Its
longitudinal wake is positive for energy loss, while a positive transverse
wake gives a positive kick for a positive source offset. Check all three
conventions before importing data:

- **Xsuite/Xwakes:** the resonator signs and the time-domain convention agree
  with IDDEFIX. Xwakes also provides the beam coordinate $\zeta$, for which
  $t=-\zeta/(\beta c)$; trailing particles therefore have $\zeta<0$.
- **PyHEADTAIL:** trailing particles have $\Delta t<0$. With
  $t=-\Delta t$, the conversion is
  $w_\parallel^{\mathrm{IDDEFIX}}(t)=w_\parallel^{\mathrm{PyHEADTAIL}}(-t)$
  and
  $w_\perp^{\mathrm{IDDEFIX}}(t)=-w_\perp^{\mathrm{PyHEADTAIL}}(-t)$.
- **CST:** exported wake data are bunch wake potentials $W$, so they must be
  deconvolved to recover a point-charge impedance. Check the sign and the
  transverse offset normalization recorded by the selected CST result before
  importing it.
- **Wakis:** wake data are also bunch wake potentials. Wakis uses $s>0$
  behind the source and
  $Z_\parallel=-\widetilde W_\parallel/(v\widetilde\lambda)$,
  whereas IDDEFIX uses the positive longitudinal transform. Therefore,
  negate a Wakis longitudinal wake potential before using the IDDEFIX
  deconvolution convention. Both use the factor $i$ for the transverse
  impedance. Wakis `Zx` and `Zy` describe the simulated source offset in
  ohms; divide a dipolar result by that offset before fitting it in IDDEFIX
  as an impedance in ohms per metre. The same normalization is required for
  an offset-dependent CST transverse result.

See the [Xwakes wakefield definitions](https://xsuite.readthedocs.io/en/doc-theme/xwakes.html#wakefield-definitions),
[PyHEADTAIL wake implementations](https://github.com/PyCOMPLETE/PyHEADTAIL/blob/539408fceaf250cea5f4c838bcce5035ba19ed80/PyHEADTAIL/impedances/wakes.py),
[CST Wakefield Solver example](https://indico.cern.ch/event/1466612/contributions/6449147/attachments/3090656/5474622/CST%20tutorial%20SPS%20wire%20scanners.pdf),
and the [Wakis physics guide](https://wakis.readthedocs.io/physicsguide.html#from-wake-to-impedance)
for the native definitions.
```

## Pole-residue formalism

A resonator is one particular rational function of frequency. The
pole-residue model is the general form: any linear, causal response with a
finite number of modes can be written as a sum of poles. IDDEFIX uses it in
`PoleResidue`, both for beam coupling impedances and for other
frequency-domain data, such as the permittivity of a material.

### Pole-residue model

With $s=i\omega$, a response $F$ is modelled as

$$
F(s)=d+e\thinspace s+\sum_{n=1}^{N}\frac{r_n}{s-p_n}.
$$

For a beam coupling impedance in plane $u$, the model describes the transform
of the wake,

$$
Z_u(\omega)=\kappa_u F(i\omega),
$$

with $\kappa_\parallel=1$ and $\kappa_\perp=i$ as in the
[relations above](#wake-and-impedance). A transverse impedance is therefore
fitted as $Z_\perp/i$. For data that are not beam coupling impedances
(`plane=None`), $F$ is the response itself.

- **Poles** $p_n=-B_n+iC_n$ [rad/s] are the natural frequencies of the
  system. $B_n$ is the damping rate and $C_n$ the angular frequency of the
  oscillation. The poles are a property of the structure and are the same in
  every response of it.
- **Residues** $r_n$ [data unit/s] are the complex amplitudes with which each
  pole appears in one particular response.
- **Polynomial terms**: the constant $d$ and the proportional term $e$ describe
  what the poles in the band do not, for example modes above the band, which
  appear at low frequency as a constant and a term proportional to $s$. In a
  longitudinal impedance, $d$ is resistive and $e\thinspace s=i\omega e$ is the
  broadband inductive impedance $i\omega L$. In the transverse plane, where
  $Z_\perp/i$ is fitted, $d$ gives the constant $Z_\perp=i d$ and $e$ the real
  term $-\omega e$. In the wake they are a delta function and its derivative
  (see below), and $e\thinspace s$ grows without limit outside the band, so
  they are off by default.

Because $F$ is the transform of a real time response $h(t)$ (see
[below](#wake-function-from-poles-and-residues)), $F(-i\omega)=F(i\omega)^*$.
Complex poles and their residues therefore come in conjugate pairs
$(p_n,r_n)$, $(p_n^*,r_n^*)$, real poles have real residues, and $d$, $e$ are
real. A stable model has all poles in the left half-plane, $\operatorname{Re}p_n<0$.

### Wake function from poles and residues

With the Fourier convention of IDDEFIX, a causal exponential transforms as

$$
\int_0^\infty r\thinspace e^{pt}e^{-i\omega t}\thinspace dt=\frac{r}{s-p},
\qquad \operatorname{Re}p<0.
$$

The time response of the model is therefore

$$
h(t)=d\thinspace\delta(t)+e\thinspace\delta'(t)+\sum_{n=1}^{N}r_n e^{p_n t},
\qquad t\geq0,
$$

and $h(t)=0$ for $t<0$. For an impedance, $h=w_u$ is the wake function. A
conjugate pair adds the damped oscillation

$$
r e^{pt}+r^*e^{p^*t}=2|r|\thinspace e^{-Bt}\cos\left(Ct+\arg r\right),
$$

and a real pole the pure exponential decay $r e^{pt}$. The polynomial terms
become a delta function and its derivative at $t=0$. `PoleResidue.get_wake`
evaluates the sum over the poles without the delta functions. At $t=0$ it
takes half of the limit $t\to0^+$, like the resonator wake formulas
(fundamental theorem of beam loading).

For a Gaussian bunch of RMS duration $\sigma$ (see the
[wake potential](#wake-potential-and-convolution)), each pole convolves to

$$
\left(r e^{pt}\Theta(t)\right)*\lambda_\sigma=
\frac{r}{2}\thinspace e^{pt+p^2\sigma^2/2}\thinspace
\operatorname{erfc}\left(-\frac{t+p\sigma^2}{\sqrt{2}\thinspace\sigma}\right),
$$

where $\Theta$ is the step function. This reproduces the resonator wake
potentials above.

### Connection to resonators

An underdamped resonator ($Q>0.5$) is one conjugate pole pair. With $B$ and $C$
as [defined above](#impedance-resonator-formula),

$$
p=-B+iC,
\qquad
r_\parallel=R_sB\left(1+i\frac{B}{C}\right),
\qquad
r_\perp=-iR_s\frac{B\thinspace\omega_r}{C}.
$$

Inserting these into the pole-residue model gives exactly the fully decayed
impedance and wake formulas of both planes. Conversely, a stable complex pole
gives

$$
f_r=\frac{|p|}{2\pi},
\qquad
Q=\frac{|p|}{2B},
\qquad B=-\operatorname{Re}p.
$$

An overdamped resonator ($Q<0.5$) is a pair of real poles $p_\pm=-B\pm D$,
with $D$ as defined above and residues

$$
r_{\parallel,\pm}=\pm R_s\frac{\omega_r}{2QD}\thinspace p_\pm,
\qquad
r_{\perp,\pm}=\pm R_s\frac{\omega_r^2}{2QD}.
$$

The pole-residue model is more general than a sum of resonators. A
resonator has three parameters $(R_s,Q,f_r)$, a complex pole pair four (real
and imaginary parts of $p$ and $r$), and a real pole two. In a resonator,
the phase of the residue is fixed by $Q$, and the two real poles of an
overdamped resonator have residues fixed by $R_s$, $Q$, and $f_r$. A free fit
does not impose these relations. Therefore:

- **Complex pairs** are converted by `to_resonator_parameters()`. $R_s$ is the
  least-squares projection of $r$ onto the resonator residue with $R_s=1$,
  and the *residue mismatch* $|r-r_{\mathrm{res}}|/|r|$ measures how far the
  pair is from a resonator. It is near zero for a resonator.
- **Real poles** have no resonator equivalent and are left out, as are $d$
  and $e$.
- **Model size**: $N$ resonators correspond to $2N$ poles.

### Finite wakes and missing poles

A wake truncated after $T=L/c$ (see [finite wakes](#finite-wakes)) transforms
pole by pole as

$$
Z_{u,T}(\omega)=\kappa_u\sum_{n}r_n\thinspace
\frac{1-e^{-(s-p_n)T}}{s-p_n}.
$$

With the resonator residues above, this gives the partially decayed resonator
impedances of both planes. The numerator vanishes at $s=p_n$, so a finite wake
has **no poles**. A pole-residue model fitted to such data approximates the
truncated response, not the modes of the structure. At resonance, the peak of
a truncated mode is reduced to about $R_s(1-e^{-BT})$, and when $BT\lesssim1$
its width is set by the record length $T$ rather than by $Q$. In this regime
the data mainly determine $f_r$ and $R_s/Q$.

The [Hann window](#hann-peak-detection) does not restore the poles. Because
$w(t)=\frac12+\frac14e^{i\pi t/T}+\frac14e^{-i\pi t/T}$ for $0\leq t\leq T$,
it turns every mode $r e^{pt}$ into three, at $p$ and $p\pm i\pi/T$, which
gives the windowed impedance $\frac12Z(f)+\frac14Z(f-f_H)+\frac14Z(f+f_H)$.
For a truncated wake these three terms are truncated as well, so the data
again have no poles. Since the window removes the jump at $T$, they are
approximately three poles per mode.

### Other frequency-domain responses

The same model describes material properties. For a permittivity,

$$
\varepsilon(s)=\varepsilon_\infty+\sum_n\frac{r_n}{s-p_n},
$$

where the constant term $d=\varepsilon_\infty$ is the high-frequency limit. A
real pole is a Debye relaxation,

$$
\frac{\Delta\varepsilon}{1+s\tau}
\quad\text{with}\quad
p=-\frac{1}{\tau},\qquad r=\frac{\Delta\varepsilon}{\tau},
$$

and a complex pair is a Lorentz-type term. Time-domain field solvers use the
poles and residues directly, for example as auxiliary differential equations
or recursive convolutions. A permeability $\mu(\omega)$ is treated in the same
way.

### Physical properties

Some properties of a physical response are built into the model, others are
not:

- **Real time signal**: guaranteed by the conjugate pairs
- **Causality and decay**: guaranteed for stable poles, $\operatorname{Re}p_n<0$
- **Passivity**, for example $\operatorname{Re}Z_\parallel(\omega)\geq0$ or
  $\operatorname{Im}\varepsilon(\omega)\leq0$ in this sign convention (a
  positive loss $\varepsilon''$ for $\varepsilon=\varepsilon'-i\varepsilon''$),
  at all frequencies: not guaranteed
- **Low-frequency limit**, such as $Z_\parallel(0)=d-\sum_n r_n/p_n=0$: not
  guaranteed

A fitted model can therefore be accurate inside the band and still violate
passivity outside it. A time-domain solver excites all frequencies up to its
time-step limit, so these properties should be checked over a wide band.

## Peak-based parameter estimation

SmartBounds estimates the shunt impedance $R_s$, quality factor $Q$, and resonant frequency $f_r$ from peaks in an impedance trace. The peak-and-crossing formulas below apply to one isolated, fully decayed resonator. For overlapping resonators or a varying background, use them as starting estimates with sufficiently wide bounds. A known finite wake length also permits an $R_s$ correction.

### Longitudinal impedance

The longitudinal estimates use the [resonator impedance formula](#impedance-resonator-formula).

SmartBounds can use either $\Re(Z_\parallel)$ or $|Z_\parallel|$.

#### Using $\Re(Z_\parallel)$

Let the selected peak be $(f_{\mathrm{peak}},A_{\mathrm{peak}})$, where

$$
A_{\mathrm{peak}}=
\Re\left(Z_\parallel(f_{\mathrm{peak}})\right).
$$

Let $f_{\mathrm{crossing}}$ be the frequency where $\Re(Z_\parallel)$
reaches half of the peak amplitude:

$$
\Re\left(Z_\parallel(f_{\mathrm{crossing}})\right)
=\frac{A_{\mathrm{peak}}}{2}.
$$

The resonator estimates are

$$
R_s=A_{\mathrm{peak}},
$$

$$
f_r=f_{\mathrm{peak}},
$$

$$
Q=
\frac{f_{\mathrm{crossing}}f_{\mathrm{peak}}}
{|f_{\mathrm{crossing}}^2-f_{\mathrm{peak}}^2|}.
$$

#### Using $|Z_\parallel|$

Let the selected peak be $(f_{\mathrm{peak}},A_{\mathrm{peak}})$, where

$$
A_{\mathrm{peak}}=|Z_\parallel(f_{\mathrm{peak}})|.
$$

Let $f_{\mathrm{crossing}}$ be the frequency where $|Z_\parallel|$ reaches
the half-power level:

$$
|Z_\parallel(f_{\mathrm{crossing}})|
=\frac{A_{\mathrm{peak}}}{\sqrt{2}}.
$$

The resonator estimates are

$$
|R_s|=A_{\mathrm{peak}},
$$

$$
f_r=f_{\mathrm{peak}},
$$

$$
Q=
\frac{f_{\mathrm{crossing}}f_{\mathrm{peak}}}
{|f_{\mathrm{crossing}}^2-f_{\mathrm{peak}}^2|}.
$$

The sign of $R_s$ cannot be determined from $|Z_\parallel|$ alone.

### Transverse impedance

The transverse estimates use the [resonator impedance formula](#transverse-resonator-formalism).

The factor $f_r/f$ shifts the maximum of $\Re(Z_\perp)$ away from $f_r$ and
changes its amplitude. Therefore, the longitudinal relations
$f_r=f_{\mathrm{peak}}$ and $R_s=A_{\mathrm{peak}}$ do not apply.

#### Using $\Re(Z_\perp)$

Let the selected peak be $(f_{\mathrm{peak}},A_{\mathrm{peak}})$, where

$$
A_{\mathrm{peak}}=
\Re\left(Z_\perp(f_{\mathrm{peak}})\right).
$$

Let $f_{\mathrm{crossing}}$ be the frequency where $\Re(Z_\perp)$ reaches
half of the peak amplitude:

$$
\Re\left(Z_\perp(f_{\mathrm{crossing}})\right)
=\frac{A_{\mathrm{peak}}}{2}.
$$

The dimensionless peak-location factor is defined as

$$
\eta_{\mathrm{peak}}=
\left(\frac{f_{\mathrm{peak}}}{f_r}\right)^2.
$$

It describes where the observed peak lies relative to the resonant frequency;
it is not the frequency shift itself. Its square root is the frequency ratio

$$
\sqrt{\eta_{\mathrm{peak}}}=
\frac{f_{\mathrm{peak}}}{f_r},
$$

so the fractional downward shift of the transverse peak is

$$
\frac{f_r-f_{\mathrm{peak}}}{f_r}
=1-\sqrt{\eta_{\mathrm{peak}}}.
$$

Thus, $\eta_{\mathrm{peak}}=1$ means that the peak is not shifted, while a
smaller value means that it lies further below $f_r$. For the transverse real
part, $0<\eta_{\mathrm{peak}}<1$, and it approaches $1$ in the high-$Q$ limit.

Because $f_r$ is initially unknown, SmartBounds determines
$\eta_{\mathrm{peak}}$ from the measured peak and crossing frequencies:

$$
\eta_{\mathrm{peak}}=
\sqrt{
\frac{
4\dfrac{f_{\mathrm{crossing}}}{f_{\mathrm{peak}}}
-\left(\dfrac{f_{\mathrm{crossing}}}{f_{\mathrm{peak}}}\right)^2-1
}{
\left(\dfrac{f_{\mathrm{crossing}}}{f_{\mathrm{peak}}}\right)^4
-3\left(\dfrac{f_{\mathrm{crossing}}}{f_{\mathrm{peak}}}\right)^2
+4\dfrac{f_{\mathrm{crossing}}}{f_{\mathrm{peak}}}
}
}.
$$

The transverse resonator estimates are then

$$
R_s=
A_{\mathrm{peak}}
\frac{
2\sqrt{\eta_{\mathrm{peak}}}(1+\eta_{\mathrm{peak}})
}{
1+3\eta_{\mathrm{peak}}
},
$$

$$
Q=
\sqrt{
\frac{
\eta_{\mathrm{peak}}
}{
(1-\eta_{\mathrm{peak}})(1+3\eta_{\mathrm{peak}})
}
},
$$

$$
f_r=
\frac{f_{\mathrm{peak}}}{\sqrt{\eta_{\mathrm{peak}}}}.
$$

If a $Q$ estimate is supplied when adding a peak, SmartBounds skips the
crossing calculation. For transverse real impedance, it instead obtains the
peak-location factor directly from that $Q$:

$$
\eta_{\mathrm{peak}}=
\frac{2Q^2-1+\sqrt{16Q^4-4Q^2+1}}{6Q^2}.
$$

It then uses the same $R_s$ and $f_r$ relations above. A peak with neither a
crossing nor a supplied $Q$ uses the fallback $Q=1$ without a transverse
peak-shift correction.

#### Why $|Z_\perp|$ is not recommended

The absolute transverse impedance does not provide a reliable general-purpose
peak estimate. For

$$
Q\leq\frac{1}{\sqrt{2}},
$$

$|Z_\perp|$ is largest at zero frequency and decreases with frequency. It has
no nonzero peak from which $R_s$, $Q$, and $f_r$ can all be determined.

Use $\Re(Z_\perp)$ for transverse SmartBounds estimation; bounds from $|Z_\perp|$ may be inconclusive.

### Finite-wake correction

When the input impedance comes from a wake truncated after length $L$,
SmartBounds first estimates $R_s$, $Q$, and $f_r$ with the fully decayed rules
above. It then corrects $R_s$ using the fraction of the wake envelope
accumulated over $T=L/c$, where $c$ is the speed of light and
$\omega_r=2\pi f_r$.
The effective decay rate is

$$
B_{\mathrm{eff}}=
\begin{cases}
\dfrac{\omega_r}{2Q}, & Q\geq 0.5,\\[8pt]
\dfrac{\omega_r}{2Q}-\omega_r\sqrt{\dfrac{1}{4Q^2}-1},
& 0<Q<0.5.
\end{cases}
$$

For $Q<0.5$, $B_{\mathrm{eff}}$ is the slower of the two overdamped decay
rates. With $R_{s,\infty}$ denoting the initial fully decayed estimate, the
finite-wake estimate is

$$
R_{s,T}=\frac{R_{s,\infty}}{1-\exp(-B_{\mathrm{eff}}T)}.
$$

This envelope-based factor is an approximation to the peak-height correction:
oscillatory boundary terms can also affect the finite-wake impedance peak.
The correction applies to longitudinal $\Re(Z)$ or $|Z|$ and transverse
$\Re(Z)$; it is not applied to transverse $|Z|$. The estimates of $Q$ and
$f_r$ are not corrected for the finite wake, even though a short wake may
change the peak position and width.

### Hann peak detection

For a wake of length $L$, a one-sided Hann taper suppresses truncation ripples in peak detection. `model.estimate_bounds()` enables it by default when `wake_length` is supplied. For $0\leq t\leq T$, the descending half Hann $w(t)=\frac{1}{2}[1+\cos(\pi t/T)]$ starts at 1 with zero slope and ends at 0, preserving the prompt wake while damping the end of the record. It weights the midpoint by 0.5. With $T=L/c$ and $f_H=c/(2L)$, the windowed impedance is

$$
Z_H(f)=\frac{1}{2}Z(f)+\frac{1}{4}Z(f-f_H)+\frac{1}{4}Z(f+f_H).
$$

The three terms follow directly from the Fourier shift property. Relative to the previous full Hann, the shift is halved (from $c/L$ to $c/(2L)$) and the side weights change from $-1/4$ to $+1/4$. The shifted complex impedance is interpolated before taking its real part or magnitude. For real-part input, interpolating the real part gives the same detection trace.

Negative frequencies follow the symmetry of a real wake: $Z_\parallel(-f)=Z_\parallel(f)^*$ and $Z_\perp(-f)=-Z_\perp(f)^*$. This extends the Hann trace to DC when the supplied grid starts at zero.

For data starting above DC, Hann detection uses the continuous interval $f_{\min}+f_H\leq f\leq f_{\max}-f_H$. For data starting at DC, symmetry extends this interval down to zero.

With Hann enabled, `impedance_type="real"` finds peaks in $\Re(Z_H)$; `"absolute"` uses $|Z_H|$ when the complex impedance is available. Magnitude-only input lacks the phase needed for Hann windowing, so peak detection uses the original magnitude. Peak heights and widths always come from the unwindowed trace.

A smoother detection trace can merge neighboring resonances, so inspect the detected peaks before fitting. This change does not imply a smaller fitting error or change the prominence and parameter-bound defaults.

### Linear wake baseline

A linear wake baseline $w_{\mathrm{base}}(t)=at$ over $0\leq t\leq T$ contributes a low-frequency background. Its longitudinal impedance per unit slope is

$$
K_\parallel(f)=\int_0^T t\,e^{-2\pi i f t}\,dt
=\begin{cases}
\dfrac{\left[e^{-i\omega T}(1+i\omega T)-1\right]}{\omega^2},
& f\ne 0,\\[8pt]
\dfrac{T^2}{2}, & f=0,
\end{cases}
\qquad \omega=2\pi f.
$$

The slope uses the same wake units per second in both domains: EA transforms $w/c$, cancelling the $c$ in the FFT's spatial-step normalization.

For transverse impedance, $K_\perp(f)=iK_\parallel(f)$. If the ramp is in a Gaussian wake potential that was deconvolved, pass the RMS bunch length `sigma` in seconds; the kernel becomes $K_\sigma(f)=K(f)/\exp[-(2\pi f\sigma)^2/2]$. Omit `sigma` when the ramp belongs to the underlying wake before bunch convolution.

Baseline correction subtracts $aK(f)$ from $Z(f)$, where $K$ is the kernel selected by `sigma`. With `remove_baseline=True`, the real slope $a$ is fitted by least squares; for complex impedance,

$$
\hat a=\frac{\Re\left[\sum_f K(f)^* Z(f)\right]}{\sum_f |K(f)|^2}.
$$

For baseline removal in EA, see the [workflow guide](usersguide.md#baseline-correction).
EA corrects its fitting data; a standalone SmartBounds correction changes only
its peak-analysis trace. The linear-ramp model must be distinguishable from
the physical impedance.

### Constructing fitting bounds

After estimating $R_s$, $Q$, and $f_r$, SmartBounds constructs the parameter
bounds in the order

$$
[(R_{s,\min},R_{s,\max}),
 (Q_{\min},Q_{\max}),
 (f_{r,\min},f_{r,\max})].
$$

The `Rs_bounds` and `Q_bounds` settings provide multiplicative factors,
both defaulting to `[0.1, 10]`. The frequency bounds
instead use a characteristic half-width calculated from the central estimates:

$$
\Delta f_{\mathrm{estimate}}
= \frac{f_{r,\mathrm{estimate}}}{2Q_{\mathrm{estimate}}}.
$$

For a fully decayed longitudinal resonator, $f_r/Q$ is the full width at half
maximum, so $\Delta f_{\mathrm{estimate}}$ is half of that full width. For a
transverse resonator, SmartBounds first corrects the peak shift to estimate
$f_r$ and $Q$; $\Delta f_{\mathrm{estimate}}$ is then used as a characteristic
frequency scale rather than as an exact transverse half-width.

The two entries in `fres_bounds` are dimensionless factors that multiply this
scale independently:

$$
f_{r,\min} = \max\left(\varepsilon, f_{r,\mathrm{estimate}} +
\mathrm{fres\_bounds}_{\min}\Delta f_{\mathrm{estimate}}\right),
$$

$$
f_{r,\max} = f_{r,\mathrm{estimate}} +
\mathrm{fres\_bounds}_{\max}\Delta f_{\mathrm{estimate}}.
$$

Thus, the bounds are centered on the estimated resonant frequency, which is
not necessarily the detected peak frequency for a transverse resonator. The
default `fres_bounds=[-1, 1]` spans one characteristic half-width on either
side. For example, `fres_bounds=[-2, 3]` spans two characteristic half-widths
below and three above.

For $f_{r,\mathrm{estimate}}=1\,\mathrm{GHz}$, the default bounds are
$[0.75,1.25]\,\mathrm{GHz}$ when $Q_{\mathrm{estimate}}=2$, but only
$[0.95,1.05]\,\mathrm{GHz}$ when $Q_{\mathrm{estimate}}=10$. Broad, low-$Q$
resonators therefore receive wider frequency intervals automatically. The
lower bound is kept positive with machine epsilon $\varepsilon$, but the
interval is not clipped to the frequency range of the input data.

## Fitting Resonators with Differential Evolution

Differential Evolution (DE) is a metaheuristic optimization method in the field of evolutionary algorithms inspired by the principles of natural selection and evolution.

DE algorithms operate by evolving a population of candidate solutions over several generations. The key steps and workings of the algorithm are:


**Population Initialization**
The algorithm begins by initializing a population of $N$ individuals (candidate solutions) randomly within the bounds of the search space. Each individual is represented as a vector of decision variables:

$$
        \textbf{x}_i = [x_{i,1},x_{i,2},...,x_{i,D}], \qquad i=1,2,...,N
$$

where $D$ is the dimensionality of the problem. Each variable $x_{i,j}$ is to be initialized by some stochastic process like a uniform distribution or by some sampling that tries to maximize coverage of the available parameter space. `SciPy` uses Latin Hypercube sampling to maximize coverage and avoid clustering. In either case, boundary constraints of the variable are needed:

$$
        x_{j}^{min} \leq x_{j}\leq x_{j}^{max}
$$

**Mutation**
Mutation generates a **mutant vector** $\mathbf{v}_i$ for each individual $\mathbf{x}_i$ in the population. IDDEFIX defaults to the $DE/rand/1$ strategy with binomial crossover (`strategy="rand1bin"` in SciPy). Pass `strategy` to `run_differential_evolution()` to select another SciPy strategy. This strategy combines randomly selected individuals:

$$
        \mathbf{v}_i=\mathbf{x}_{r1}+F(\mathbf{x}_{r2}-\mathbf{x}_{r3}),
$$

where $\mathbf{F}$ is the **mutation constant**, also known as the differential weight and integers $r1, r2, r3$, are chosen randomly from the interval $[1, N]$. The parameter $F$ is typically specified as a range (min,max), enabling the use of dithering. Dithering introduces random variation to the mutation constant on a generation-by-generation basis, following a uniform distribution. This technique can significantly accelerate convergence by balancing exploration and exploitation. While increasing the mutation constant expands the search radius, it may also slow down the convergence process.

**Crossover**

Crossover combines the mutant vector $\mathbf{v}_i$ with the current solution $\mathbf{x}_i$ to create a **trial vector** $\mathbf{u}_i$. The crossover is introduced so as to increase the diversity of the perturbed parameter vectors. For each dimension $j$:

$$
        \mathbf{u}_{i,j} = \begin{cases}
            v_{i,j} & \text{if } r_j \leq \text{CR} \text{ or } j = j_{\text{rand}}, \\
            x_{i,j} & \text{otherwise},
            \end{cases}
$$

where $r_j$ is a random variable between 0 and 1. $\text{CR}$ is the Crossover Probability, also bounded to be between 0 and 1. Finally the $j_{r}$ assigns a random dimension, to ensure at least one dimension comes from the mutant vector, preventing $\mathbf{u}_i = \mathbf{x}_i$

**Selection**

Finally, the trial vector $\mathbf{u}_i$ competes with the current individual $\mathbf{x}_i$ for survival into the next generation. The one with the better fitness value is selected:

$$
        \mathbf{x}_i^{new} = \begin{cases}
            \mathbf{u}_{i} & \text{if } f(\mathbf{u}_{i}) \leq f(\mathbf{x}_{i})  \\
            \mathbf{x}_{i} & \text{otherwise}.
            \end{cases}
$$

$\mathbf{f(\cdot)}$ is the **objective function** to be minimized.

**Stopping criteria**
    The algorithm iterates through mutation, crossover, and selection until a predefined stopping criterion is met, such as:

* A maximum number of generations or function evaluations
* Convergence tolerance (e.g., minimal change in the best solution across generations)
* Achieving a target fitness value

## Fitting Resonators with CMA-ES

The Covariance Matrix Adaptation Evolution Strategy (CMA-ES) is a stochastic,
derivative-free optimizer for continuous, nonlinear problems. Instead of
mutating individual parameter vectors independently, it learns a multivariate
normal search distribution from the best candidates in each generation. This
allows the search to adapt to correlations between resonator parameters such
as $R_s$, $Q$, and $f_r$.

For generation $g$, candidate parameter vectors are sampled as

$$
\mathbf{x}^{(g)}_k=
\mathbf{m}^{(g)}+\sigma^{(g)}
\mathcal{N}\!\left(\mathbf{0},\mathbf{C}^{(g)}\right),
\qquad k=1,\ldots,\lambda,
$$

where $\mathbf{m}^{(g)}$ is the distribution mean, $\sigma^{(g)}$ is the
global step size, $\mathbf{C}^{(g)}$ is the covariance matrix, and $\lambda$
is the population size. After evaluating the objective function, CMA-ES uses a
weighted combination of the best $\mu$ candidates to update the mean:

$$
\mathbf{m}^{(g+1)}=
\sum_{k=1}^{\mu}a_k\mathbf{x}^{(g)}_{k:\lambda},
\qquad
\sum_{k=1}^{\mu}a_k=1,
$$

where $\mathbf{x}^{(g)}_{k:\lambda}$ denotes the candidate with rank $k$ and
$a_k>0$ are recombination weights. The covariance matrix expands along
successful search directions and contracts along unsuccessful ones, while the
step-size update controls the overall search radius.

### IDDEFIX implementation

IDDEFIX runs the [pymoo CMA-ES implementation](https://pymoo.org/algorithms/soo/cmaes.html)
through `EvolutionaryAlgorithm.run_cmaes`. The fitted vector contains the
triplet $(R_s,Q,f_r)$ for each resonator. The initial mean uses an explicit
`x0`, otherwise the model's `parameterEstimates`, and falls back to the midpoint
of each parameter bound when neither is supplied. Pymoo normalizes bounded variables by default, so
`sigma` normally describes the initial search width in the normalized search
space rather than in ohms, hertz, or physical $Q$ units.

The main arguments are:

- `sigma`: initial global standard deviation.
- `popsize`: number $\lambda$ of candidates sampled per generation.
- `maxiter`: optional per-run iteration limit; `None` (the default) removes this
  limit.
- `tol`: parameter convergence tolerance, mapped to CMA-ES `tolx`; default
  `1e-4`. An explicit `tolx` overrides it. This is not a target fitting error.
- `verbose`: select pymoo output or the IDDEFIX progress bar.

Additional keyword arguments are passed to pymoo's `CMAES` constructor. Useful
options include `tolfun`, `tolx`, `maxfevals`, `restarts`,
`restart_from_best`, `incpopsize`, `bipop`, and `seed`. IDDEFIX defaults to
zero restarts and seed 42; supplied keywords override these defaults.

```{important}
With `maxiter=None`, CMA-ES uses its own stopping criteria, including `tolfun`
and `tolx`, and the progress display shows elapsed iterations without a
percentage. Other criteria such as stagnation can also stop the run. A finite
`maxiter` limits iterations per run; enabled restarts create additional runs
whose generations are included in `res.algorithm.n_gen`. Use `maxfevals` for a
direct limit on objective-function evaluations.
```

The optimized parameters are stored in `evolutionParameters`. As with a DE
fit, `run_minimization_algorithm` can subsequently refine this solution with a
local minimizer.

## Fitting Pole-Residue Models with Vector Fitting

Vector fitting (VF) fits the [pole-residue model](#pole-residue-formalism)
to frequency-domain data. The model is nonlinear in the poles but linear in
the residues and polynomial terms. VF uses this: it alternates two linear
least-squares problems instead of searching all parameters at once. IDDEFIX
implements relaxed vector fitting (B. Gustavsen and A. Semlyen, IEEE Trans.
Power Delivery 14, 1999; B. Gustavsen, IEEE Trans. Power Delivery 21, 2006)
with the fast QR form of D. Deschrijver et al. (IEEE Microwave and Wireless
Components Letters 18, 2008).
No bounds or starting estimates are needed, and a fit takes milliseconds to a
fraction of a second.

**Starting poles**
The fit starts from weakly damped pairs

$$
p_k=\beta_k\left(-a\pm i\right),\qquad a=0.01,
$$

where $\beta_k/(2\pi)$ are the centres of equal (`spacing="linear"`) or
equal-ratio (`spacing="log"`) frequency bins over the positive frequencies.
An odd number of poles adds one real pole at the centre of the band. Own
starting poles can be supplied instead.

**Residue identification**
For fixed poles, the model is linear in the residues and polynomial terms.
For a complex pair, IDDEFIX uses the real basis

$$
\frac{1}{s-p}+\frac{1}{s-p^*},
\qquad
\frac{i}{s-p}-\frac{i}{s-p^*},
$$

with real coefficients $c'$ and $c''$, so that $r=c'+ic''$ and the conjugate
pair is kept by construction. The complex equations at the $K$ sample
frequencies $s_k$ are split into real and imaginary parts and solved by least
squares.

**Pole relocation**
To move the poles, VF introduces a weighting function with the same poles,

$$
\sigma(s)=\tilde d+\sum_{n}\frac{\tilde r_n}{s-p_n},
$$

and fits

$$
\sigma(s_k)F(s_k)\approx d+e\thinspace s_k+\sum_{n}\frac{c_n}{s_k-p_n}.
$$

Both sides are linear in the unknowns. The right side divided by $\sigma(s)$
is a model of $F$ whose poles are the **zeros of $\sigma$**, because the
common poles cancel. The new poles are computed as the eigenvalues of
$\mathbf{A}-\mathbf{b}\tilde{\mathbf{c}}^{\mathsf{T}}/\tilde d$, where
$\mathbf{A}$ holds the current poles in real block-diagonal form,
$\mathbf{b}$ is the corresponding input vector, and $\tilde{\mathbf{c}}$ holds
the coefficients of $\sigma$ in the real basis.

In relaxed VF, $\tilde d$ is a free unknown. To exclude the trivial solution
$\sigma=0$, one extra equation fixes the mean of $\sigma$ over the samples,

$$
\operatorname{Re}\sum_{k=1}^{K}\sigma(s_k)=K.
$$

The fast QR form factorises the equations of each response separately and
keeps only the rows that belong to the coefficients of $\sigma$. A pole with
$\operatorname{Re}p>0$ is mirrored to $-p^*$ to keep the model stable.

**Iteration**
One iteration is a pole relocation followed by a residue identification with
the new poles. The first residue identification uses the starting poles, so
`rms_errors[0]` belongs to the starting poles and `rms_errors[i]` to
iteration $i$. When the poles approach those of the data, $\sigma(s)$
approaches 1 and the poles stop moving. With `n_iterations=0`, the poles are
kept and only the residues are fitted.

**Weights**
With weights $w_r$ and $w_i$ per frequency, the least-squares problems
minimise

$$
\sum_k w_{r,k}^2\left[\operatorname{Re}\left(F_{\mathrm{fit}}-F\right)_k\right]^2
+w_{i,k}^2\left[\operatorname{Im}\left(F_{\mathrm{fit}}-F\right)_k\right]^2.
$$

Equal weights give the absolute error. Relative weights such as $1/|F|$, or
$w_r=1/|\operatorname{Re}F|$ and $w_i=1/|\operatorname{Im}F|$, fit relative
errors over data that span several orders of magnitude. Because a transverse
impedance is fitted as $Z_\perp/i$, `PoleResidue` swaps $w_r$ and $w_i$ in that
plane, so they still refer to $\operatorname{Re}Z_\perp$ and
$\operatorname{Im}Z_\perp$. Each column of the least-squares matrices is
scaled to unit norm, because the basis functions scale with $1/\omega$.

**Model order**
`run_iterative_vector_fitting()` fits $N=N_{\min},N_{\min}+\Delta N,\ldots$
poles and stops at the first model whose error

$$
\frac{\max_k\left|W\left(F_{\mathrm{fit}}-F\right)_k\right|}
{\max_k\left|W(F)_k\right|},
\qquad
W(x)=w_r\operatorname{Re}x+i\thinspace w_i\operatorname{Im}x,
$$

is below `error_limit`. If no model reaches it, the one with the lowest error
is kept. Noise sets a lower limit on this error; a limit below the noise adds
poles that fit the noise.

**Limitations**

- The fitted model is only constrained inside the band. Check its
  [physical properties](#physical-properties) outside it.
- For [finite wakes](#finite-wakes-and-missing-poles) the data have no poles. VF then
  underestimates $R_s$ and $Q$ of modes that have not decayed. A fit
  with the finite-wake resonator formula, such as the EA with `wake_length`,
  is the better choice here.
- A free pole-residue model contains real poles and complex pairs that are
  not resonators. Its conversion to resonators is exact only when the
  [residue mismatch](#connection-to-resonators) is small.

## Parameter uncertainty estimates

After fitting, IDDEFIX can estimate the uncertainty of each resonator
parameter. This is a local covariance estimate around the fitted parameter
vector $\hat{\theta}=(R_{s,1},Q_1,f_{r,1},\ldots)$. It describes how much
the parameters could vary while remaining consistent with the residuals and
the model's local response. It does not repeat the optimization or explore the
full range of possible fits.

### Residual Jacobian

Let $r_i(\theta)$ be the difference between a measured value and the model
prediction. IDDEFIX estimates the Jacobian $J$ numerically using three-point
finite differences:

$$
J_{ij}=\frac{\partial r_i}{\partial \theta_j}.
$$

For real measurements, the residual vector contains the real residuals. When
the input contains nonzero imaginary parts, the real and imaginary residuals
are stacked into one real-valued vector. Derivative probes are restricted to
the bounds supplied to the uncertainty calculation. By default,
`get_uncertainties()` uses physical bounds for the derivatives: $R_s$ is
unbounded, while $Q>0$ and $f_r>0$.

### Covariance and reported uncertainties

Under a local linear approximation, the unscaled covariance is the
pseudoinverse of $J^\mathsf{T}J$. IDDEFIX scales it by the residual variance
estimated from the fit:

$$
\widehat{\mathrm{Cov}}(\hat{\theta}) \approx
\frac{\sum_{i=1}^{M} r_i^2}{M-N} (J^\mathsf{T}J)^{+},
$$

where $M$ is the number of real residual values and $N$ is the number of
parameters. The degrees of freedom $M-N$ must be positive for this estimate to
be meaningful. The residual variance is inferred from the fit; the calculation
does not accept per-measurement uncertainties or weights. Consequently, model
mismatch and systematic errors also affect the estimated scale.

The pseudoinverse is computed using an SVD. Singular directions below the
numerical precision threshold are discarded. If the Jacobian is rank
deficient, this does not make the corresponding parameter combinations
identifiable; the reported marginal errors may fail to capture uncertainty in
those directions. The reported uncertainty for parameter $\theta_j$ is

$$
\sigma_{\theta_j}=\sqrt{\widehat{\mathrm{Cov}}(\hat{\theta})_{jj}}.
$$

It is an approximate one-standard-deviation error in the same units as that
parameter. In the table it is shown as `value ± uncertainty`. The table shows
only the diagonal errors; correlations between fitted parameters are not
displayed. Under a well-behaved, approximately Gaussian local fit, a value plus
or minus one such error is often treated as an approximate 68% interval. This
interpretation is unreliable for strongly nonlinear fits, poorly identifiable
parameters, or parameters near bounds, where the local symmetric covariance
approximation does not describe the constrained parameter region well.

By default, fitting methods do not calculate these uncertainties. Set `compute_uncertainties=True` when constructing the model to calculate them automatically after fitting, or call `model.get_uncertainties()` later. The table's large-error warning applies only when uncertainties are available; it uses the relative error $|\sigma_{\theta}/\theta|$ and defaults to a threshold of 0.20. This ratio is not useful for parameters at or near zero.

`get_impedance_uncertainty()` uses the parameter errors to produce a separate
pointwise sensitivity envelope for the real impedance. It varies selected
parameters over their uncertainty ranges, subject to configured multiplicative
limits. The envelope is a sensitivity scenario; it is not a confidence
interval for the impedance.
