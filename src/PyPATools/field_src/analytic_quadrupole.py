"""
analytic_quadrupole.py - Analytic 3D quadrupole fields with fringe fields, electrostatic and magnetic

A straight quadrupole whose strength varies along its axis, G(z) = G0 g(z) (g -> 1 in the body, -> 0 outside), has
in a charge- and current-free region a scalar potential that is a power series in r about the axis (Wollnik,
"Optics of Charged Particles", 1987, ch. on quadrupole fringing fields; the generalized-gradient form of Venturini &
Dragt, NIM A 427 (1999) 387). Keeping the 2-theta harmonic only (the pure quadrupole family),

    U(x, y, z) = sum_{l=0..L} k_l g^(2l)(z) Re[c* w^2 rho^l],     w = x + i y,  rho = x^2 + y^2,
    k_l = (-1)^l 2 / (4^l l! (l + 2)!) = 1, -1/12, 1/384, -1/23040, ...

with c* = exp(-2 i theta_p) for poles (electrodes) at azimuth theta_p. Each term is chosen so that Laplace's
equation holds order by order in r; truncating at l = L leaves the residual laplace(U) = k_L g^(2L+2) Re[c* w^2 rho^L],
of order r^(2L+2) g^(2L+2). Written out for an unrotated quad (theta_p = 0),

    U = g (x^2 - y^2) - (g''/12)(x^4 - y^4) + (g''''/384)(x^2 + y^2)^2 (x^2 - y^2) - ...

The two kinds share this series and differ only in amplitude, sign and pole angle:

    electric:  phi = (gE/2) U(theta_p = alpha),         E = -grad phi           gE = 2 kappa V0 / r0^2  [V/m^2]
    magnetic:  B = (G0/2) grad U(theta_p = alpha + 45 deg),  potential psi = -(G0/2) U  [T m],  B = -grad psi

so that for alpha = 0 the body field is E = gE (-x, y, 0) and B = G0 (y, x, 0), and the magnetic transverse field
carries the familiar fringe terms Bx = G y - (G''/12)(3x^2 y + y^3), By = G x - (G''/12)(x^3 + 3 x y^2),
Bz = G' x y - (G'''/12) x y (x^2 + y^2). Both fields are gradients, so curl = 0 exactly; div = 0 holds to the
order kept (see maxwell_residuals). The integral of any transverse component along z is exactly the body
quadrupole times L_eff = integral g dz, at every r, because every higher term carries a total z-derivative.

Conventions (frame-agnostic; metres, V/m, tesla; components (x, y, z); float64):

* alpha [deg] is an ACTIVE rotation of the quad about +z through its axis (counter-clockwise seen from +z): the
  convention of spyral_inflector's rotate_quads / rotate_source_z. The rotated quad is exactly
  cos(2 alpha) * normal + sin(2 alpha) * skew, with skew = the same quad turned by +45 deg (normal_form/skew_form).
* Electric: electrodes at +V0 on the +-x axis and -V0 on the +-y axis (hyperbolic poles x^2 - y^2 = r0^2), the
  layout of spyral_inflector's D<4i>..D<4i+3>; V0 > 0 focuses a positive ion in x and defocuses in y, whichever
  way it travels. kappa (gradient_factor) is the ratio of the real body gradient to the ideal 2 V0 / r0^2.
* Magnetic: poles on the 45 deg diagonals, 45 deg from the electrostatic electrodes for the same focusing planes;
  G0 > 0 (By = G0 x) has N poles at 135 and 315 deg, S poles at 45 and 225 deg, and focuses a positive ion moving
  along +z in x. Moving along -z, the same magnet defocuses x: in a frame mirrored z -> -z (B a pseudovector:
  (Bx, By, Bz)(x, y, z) -> (-Bx, -By, Bz)(x, y, -z)) the same magnet has G0 -> -G0 and z_c -> -z_c, while an
  electrostatic quad keeps V0 (E a true vector: (Ex, Ey, Ez) -> (Ex, Ey, -Ez)).

Longitudinal profiles (FringeProfile): EngeProfile (two Enge edges, Enge 1964/1967, E(s) = 1/(1 + exp(a1 + a2 s +
... + an s^(n-1))), s = distance outside the edge in units of the full aperture D = 2 r0 as in COSY INFINITY),
parameterized by the effective length L_eff = integral g dz (exact, also for overlapping fringes) and the centre
z_c; TabulatedProfile (a measured / computed on-axis profile, Gaussian-smoothed with analytic derivatives);
HardEdgeProfile (the hard-edge limit, a pure 2D quadrupole of length L inside, nothing outside). EngeProfile.fit
fits Enge coefficients to a profile; extract_quadrupole_profile extracts g(z) from a 3D field (e.g. a BEM map).

All profile derivatives are exact: the Enge edges are evaluated as truncated Taylor series (differential-algebra
style), so g^(k) comes out to machine precision at any order, without finite differences.

References: H. A. Enge, Rev. Sci. Instrum. 35 (1964) 278, and "Deflecting magnets", in Focusing of Charged
Particles, vol. 2, A. Septier (ed.), Academic Press (1967) 203; H. Wollnik, Optics of Charged Particles, Academic
Press (1987); M. Venturini and A. J. Dragt, NIM A 427 (1999) 387; R. Baartman, "Intrinsic third order aberrations
in electrostatic and magnetic quadrupoles", Proc. PAC 1997, 1415 (arXiv:1508.00058); K. Makino, M. Berz,
C. Johnstone, ICAP 2012 (COSY default quadrupole Enge set, from the SLAC PEP quadrupole).

Documentation, validation numbers and the comparison with the HCHC-1.5 BEM bases: documents/analytic_quadrupoles.md.

Part of: PyPATools module (2026-10-15)
"""

import json
import math
import os
import warnings
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import constants as _const
from scipy.integrate import quad, trapezoid
from scipy.optimize import brentq, least_squares
from scipy.special import expit, ndtr

from ..field import CompositeField, Field, FieldBase

CLIGHT = _const.speed_of_light

__all__ = [
    "AnalyticQuadrupole", "ElectrostaticQuadrupole", "MagneticQuadrupole",
    "FringeProfile", "EngeProfile", "TabulatedProfile", "HardEdgeProfile", "profile_from_dict",
    "ENGE_PRESETS", "DEFAULT_ENGE", "quadrupoles_from_spec", "quadrupole_system", "extract_quadrupole_profile",
    "maxwell_residuals", "beam_rigidity", "paraxial_matrix", "thick_lens_matrix", "drift_matrix",
    "fringe_corrected_matrix",
]

# ============================================================================
# Truncated Taylor series ("jets"): row k holds f^(k)/k!, one column per point
# ============================================================================


def _jet_mul(a, b):
    out = np.zeros(np.broadcast_shapes(a.shape, b.shape))
    for k in range(out.shape[0]):
        for j in range(k + 1):
            out[k] += a[j] * b[k - j]
    return out


def _jet_exp(u):
    """exp of a jet: e' = u' e  ->  e_k = (1/k) sum_j j u_j e_(k-j)."""
    e = np.empty_like(u)
    e[0] = np.exp(u[0])
    for k in range(1, u.shape[0]):
        acc = np.zeros_like(u[0])
        for j in range(1, k + 1):
            acc += j * u[j] * e[k - j]
        e[k] = acc / k
    return e


def _jet_recip(d):
    """1 / d of a jet (d_0 != 0)."""
    r = np.empty_like(d)
    r[0] = 1.0 / d[0]
    for k in range(1, d.shape[0]):
        acc = np.zeros_like(d[0])
        for j in range(1, k + 1):
            acc += d[j] * r[k - j]
        r[k] = -acc * r[0]
    return r


def _logistic_jet(u):
    """Jet of 1 / (1 + exp(u)) from the jet of u, without overflow (exp(-u) where u > 0)."""
    out = np.empty_like(u)
    pos = u[0] > 0.0
    if np.any(pos):
        h = _jet_exp(-u[:, pos])
        d = h.copy()
        d[0] += 1.0
        out[:, pos] = _jet_mul(h, _jet_recip(d))
    neg = ~pos
    if np.any(neg):
        e = _jet_exp(u[:, neg])
        e[0] += 1.0
        out[:, neg] = _jet_recip(e)
    return out


def _poly_taylor(coeffs, s0, K):
    """(K+1, N): P^(k)(s0) / k! for P(s) = sum_i coeffs[i] s^i (Horner on the binomial-weighted coefficients)."""
    a = np.asarray(coeffs, dtype=float)
    s0 = np.asarray(s0, dtype=float)
    deg = len(a) - 1
    out = np.zeros((K + 1,) + s0.shape)
    for k in range(min(K, deg) + 1):
        acc = np.zeros_like(s0)
        for i in range(deg, k - 1, -1):
            acc = acc * s0 + a[i] * math.comb(i, k)
        out[k] = acc
    return out


_FACT = np.array([math.factorial(k) for k in range(24)], dtype=float)

# ============================================================================
# Enge coefficient sets
# ============================================================================
# P(s) = a1 + a2 s + ... + a6 s^5, s = distance OUTSIDE the edge in units of the full aperture D = 2 r0 (COSY
# convention, "scale='diameter'"). The edge origin need not be the effective field boundary: EngeProfile computes
# where the EFB of a set lies and places the edges so that integral g dz = L_eff exactly.

ENGE_PRESETS: Dict[str, dict] = {
    "cosy_quad": {
        "coeffs": (0.296471, 4.533219, -2.270982, 1.068627, -0.036391, 0.022261),
        "ref": "COSY INFINITY default multipole fringe field (SLAC PEP quadrupole); Makino, Berz & Johnstone, "
               "ICAP 2012; also the default for electrostatic quadrupoles in COSY / GIOS",
    },
    "s800_q2_entrance": {
        "coeffs": (0.0965371, 6.63297, -2.718, 10.9447, 1.64033, 0.0),
        "ref": "S800 spectrograph quadrupole Q II, entrance (Makino, Berz & Johnstone, ICAP 2012)",
    },
    "s800_q2_exit": {
        "coeffs": (0.235452, 6.60424, -3.42864, 4.38392, -0.573524, 0.0),
        "ref": "S800 spectrograph quadrupole Q II, exit (Makino, Berz & Johnstone, ICAP 2012)",
    },
    "lhc_hgq_lead": {
        "coeffs": (-0.939436, 3.824163, 3.882214, 1.776737, 0.296383, 0.013670),
        "ref": "LHC high-gradient quadrupole, lead end (Makino, Berz & Johnstone, ICAP 2012)",
    },
    # Fitted (this work, 2026-10-15) to the BEM field of the HCHC-1.5 doublet's first quad: hyperbolic electrodes,
    # r0 = 18 mm, outer radius 40 mm, 55 mm long, grounded plates 5 mm thick, 5 mm from the pole ends, holes of
    # radius 17.5 mm (~ r0); body factor kappa = 0.993. Symmetric fit, EFB-referenced (analytic_quadrupole_vs_bem.py
    # in examples/). The two edges alone: open side (-0.007, 8.313, 0.159, 0.073), shared-plate side
    # (-0.024, 8.255, 0.585, 1.989).
    "hchc_equad": {
        "coeffs": (-0.015, 8.269, 0.352, 1.172),
        "ref": "fitted to a BEM solve of a plate-terminated hyperbolic electrostatic quad (HCHC-1.5, gap 0.28 r0)",
    },
}

# Default per type. Magnetic: COSY's quadrupole set (literature). Electric: COSY and GIOS apply the same set to
# electrostatic quads, but against BEM solves of plate-terminated electrostatic quads its fringe is ~2x too long
# (a2 = 4.5 vs 7.5-9 per D) and the field error 4-20x larger than with the fitted 'hchc_equad', so that is the
# electric default; pass enge='cosy_quad' for the literature set (quads without close grounded plates).
DEFAULT_ENGE = {"magnetic": "cosy_quad", "electric": "hchc_equad"}

_ENGE_THRESH = 40.0     # |P| beyond which an edge is clamped to exactly 0 or 1 (exp(-40) = 4e-18)


def _enge_coeffs(c):
    if isinstance(c, str):
        if c not in ENGE_PRESETS:
            raise ValueError(f"unknown Enge preset {c!r}; known: {sorted(ENGE_PRESETS)}")
        c = ENGE_PRESETS[c]["coeffs"]
    a = np.atleast_1d(np.asarray(c, dtype=float))
    if a.ndim != 1 or len(a) < 2:
        raise ValueError("Enge coefficients need at least (a1, a2)")
    return a


def _enge_length(scale, r0):
    if isinstance(scale, str):
        if r0 is None:
            raise ValueError("the Enge length unit needs r0 (bore radius) for scale='diameter' or 'radius'")
        if scale == "diameter":
            return 2.0 * float(r0)
        if scale == "radius":
            return float(r0)
        raise ValueError(f"scale must be 'diameter', 'radius' or a length in m, got {scale!r}")
    d = float(scale)
    if d <= 0.0:
        raise ValueError("the Enge length unit must be positive")
    return d


def _enge_clamps(coeffs, thresh=_ENGE_THRESH, s_max=40.0, ds=1e-3, turn=12.0):
    """(s_lo, s_hi): inside s_lo the edge is exactly 1, outside s_hi exactly 0. Each is the first point from s = 0
    where |P| reaches `thresh` or where P turns back after passing +-`turn` (a fitted polynomial's far-field
    turn-over, which would otherwise bring the field back; the cut there is below exp(-12) = 6e-6)."""
    a = np.asarray(coeffs, dtype=float)
    p0 = a[0]
    if abs(p0) >= thresh:
        raise ValueError(f"Enge polynomial has P(0) = {p0:g}: the edge is not near s = 0")
    s = np.arange(0.0, s_max + ds, ds)
    out = []
    for direction in (+1.0, -1.0):
        p = direction * np.polynomial.polynomial.polyval(direction * s, a)   # rises outward for a proper edge
        stop = np.nonzero(p >= thresh)[0]
        i = stop[0] if stop.size else len(s) - 1
        back = np.nonzero((np.diff(p[:i + 1]) < 0.0) & (p[1:i + 1] >= turn))[0]
        if back.size:
            i = back[0]
        elif not stop.size:
            raise ValueError(f"Enge coefficients {a.tolist()} do not give a fringe: P never passes "
                             f"{'+' if direction > 0 else '-'}{turn:g} on the {'outer' if direction > 0 else 'inner'} "
                             f"side of the edge within {s_max:g} aperture units")
        out.append(direction * s[i])
    return float(out[1]), float(out[0])


def _edge_penalty(a, s_in=4.0, s_out=6.0, slope=0.2, level=15.0):
    """Soft constraints for EngeProfile.fit: P rising (P' >= slope) over [-s_in, s_out] aperture units and past
    -+level at the ends, so that a polynomial fitted to a finite z range cannot turn over just beyond the data."""
    s = np.linspace(-s_in, s_out, 41)
    dp = np.polynomial.polynomial.polyval(s, np.polynomial.polynomial.polyder(a))
    return np.concatenate([np.minimum(dp - slope, 0.0),
                           [min(np.polynomial.polynomial.polyval(s_out, a) - level, 0.0),
                            min(-level - np.polynomial.polynomial.polyval(-s_in, a), 0.0)]])


def _enge_value(coeffs, s, s_lo, s_hi):
    e = expit(-np.polynomial.polynomial.polyval(s, coeffs))
    return np.where(s < s_lo, 1.0, np.where(s > s_hi, 0.0, e))


def _enge_efb_offset(coeffs, s_lo, s_hi):
    """Effective field boundary of one edge, in aperture units from its origin: the s_b with
    integral (E - step(s_b - s)) ds = 0, i.e. s_b = integral_0^inf E ds - integral_-inf^0 (1 - E) ds."""
    a = np.asarray(coeffs, dtype=float)

    def edge(s):
        return float(expit(-np.polynomial.polynomial.polyval(s, a)))
    outside = quad(edge, 0.0, max(s_hi, 0.0), limit=200, epsabs=1e-15, epsrel=1e-13)[0]
    inside = quad(lambda s: 1.0 - edge(s), min(s_lo, 0.0), 0.0, limit=200, epsabs=1e-15, epsrel=1e-13)[0]
    return float(outside - inside)


def _enge_edge_jet(s0, dsdz, coeffs, K, s_lo, s_hi):
    """Jet in z (rows f^(k)/k!) of one Enge edge evaluated at s0 = s(z), with s linear in z (ds/dz = dsdz)."""
    u = _poly_taylor(coeffs, s0, K) * (dsdz ** np.arange(K + 1))[:, None]
    e = _logistic_jet(u)
    inside = s0 < s_lo
    if np.any(inside):
        e[:, inside] = 0.0
        e[0, inside] = 1.0
    outside = s0 > s_hi
    if np.any(outside):
        e[:, outside] = 0.0
    return e


def _shift_poly(coeffs, s_b):
    """Coefficients of P(t + s_b): the same edge with its origin moved to s = s_b."""
    return _poly_taylor(coeffs, np.array([s_b]), len(coeffs) - 1)[:, 0]


# ============================================================================
# Longitudinal profiles
# ============================================================================


class FringeProfile:
    """
    Longitudinal profile g(z) of a quadrupole's strength (g -> 1 in the body, -> 0 far outside).

    ``derivs(z, n)`` returns g and its first n derivatives, shape (n + 1,) + z.shape, in m^-k. ``L_eff`` is the
    integral of g dz [m], ``z_c`` the centre [m].
    """
    kind = "profile"
    L_eff: float = 0.0
    z_c: float = 0.0

    def derivs(self, z, n: int = 0) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, z) -> np.ndarray:
        return self.derivs(z, 0)[0]

    def support(self) -> Tuple[float, float]:
        """(z_lo, z_hi) outside which g is (numerically) zero."""
        raise NotImplementedError

    def integral(self, n: int = 200001) -> float:
        za, zb = self.support()
        z = np.linspace(za, zb, n)
        return float(trapezoid(self(z), z))

    def z_range(self, tol: float = 1e-6, n: int = 20001) -> Tuple[float, float]:
        """The z interval where |g| exceeds tol * max|g| (default sampling extent)."""
        za, zb = self.support()
        z = np.linspace(za, zb, n)
        g = np.abs(self(z))
        keep = np.nonzero(g > tol * g.max())[0]
        if keep.size == 0:
            return za, zb
        return float(z[max(keep[0] - 1, 0)]), float(z[min(keep[-1] + 1, n - 1)])

    def edge_moments(self, z_split: Optional[float] = None, n: int = 200001) -> dict:
        """
        Hard-edge equivalent and fringe integrals of each edge.

        The profile is split at z_split (default z_c); each half's effective field boundary (EFB) is where a step
        holds the same area, and I1 = integral (g - h)(z - z_EFB) dz, I2 = integral (g - h)(z - z_EFB)^2 dz with h
        the hard-edge step of that half. These enter the first-order fringe matrix of fringe_corrected_matrix.
        """
        za, zb = self.support()
        zs = self.z_c if z_split is None else float(z_split)
        out = {}
        for side, (a, b) in (("in", (za, zs)), ("out", (zs, zb))):
            z = np.linspace(a, b, n)
            g = self(z)
            area = float(trapezoid(g, z))
            z_efb = zs - area if side == "in" else zs + area
            # put a node on the EFB so the step is integrated exactly
            z = np.unique(np.concatenate([z, [z_efb]]))
            g = self(z)
            h = (z > z_efb) if side == "in" else (z < z_efb)
            d = g - np.where(z == z_efb, 0.5, h.astype(float))
            u = z - z_efb
            out["z_efb_" + side] = z_efb
            out["I1_" + side] = float(trapezoid(d * u, z))
            out["I2_" + side] = float(trapezoid(d * u * u, z))
        out["L_eff"] = out["z_efb_out"] - out["z_efb_in"]
        return out

    def shifted(self, dz: float) -> "FringeProfile":
        raise NotImplementedError

    def to_dict(self) -> dict:
        raise NotImplementedError


class EngeProfile(FringeProfile):
    """
    Two Enge edges, g(z) = E_in(s_in) * E_out(s_out) ('product', default) or E_in + E_out - 1 ('sum'), with
    E(s) = 1 / (1 + exp(a1 + a2 s + ... + an s^(n-1))) and s the distance outside each edge in units of D.

    Parameters
    ----------
    L_eff : float
        Effective length [m], integral g dz. Exact: the edge separation is solved for it, so it also holds when the
        fringes overlap (quads about as long as their bore).
    z_c : float
        Centre [m], midway between the two effective field boundaries.
    r0 : float
        Bore (pole-tip) radius [m]; sets D through ``scale``.
    coeffs, coeffs_exit : str or sequence
        Enge coefficients (a1, a2, ...) of the entrance and the exit edge, or the name of a preset in ENGE_PRESETS.
        coeffs_exit defaults to coeffs (a symmetric quad).
    scale : 'diameter' (D = 2 r0, COSY), 'radius' (D = r0) or a length [m].
    combine : 'product' or 'sum'.
    """
    kind = "enge"

    def __init__(self, L_eff: float, z_c: float = 0.0, r0: Optional[float] = None,
                 coeffs: Union[str, Sequence[float]] = "cosy_quad", coeffs_exit=None,
                 scale: Union[str, float] = "diameter", combine: str = "product"):
        self.L_eff = float(L_eff)
        if not self.L_eff > 0.0:
            raise ValueError("L_eff must be positive")
        self.z_c = float(z_c)
        self.r0 = None if r0 is None else float(r0)
        self.scale = scale
        self.D = _enge_length(scale, r0)
        if combine not in ("product", "sum"):
            raise ValueError("combine must be 'product' or 'sum'")
        self.combine = combine
        self._coeffs_spec = coeffs if isinstance(coeffs, str) else [float(c) for c in np.atleast_1d(coeffs)]
        self._coeffs_exit_spec = (None if coeffs_exit is None else
                                  coeffs_exit if isinstance(coeffs_exit, str) else
                                  [float(c) for c in np.atleast_1d(coeffs_exit)])
        self.coeffs = _enge_coeffs(coeffs)
        self.coeffs_exit = self.coeffs.copy() if coeffs_exit is None else _enge_coeffs(coeffs_exit)
        self._clamp_in = _enge_clamps(self.coeffs)
        self._clamp_out = _enge_clamps(self.coeffs_exit)
        self._sb_in = _enge_efb_offset(self.coeffs, *self._clamp_in)
        self._sb_out = _enge_efb_offset(self.coeffs_exit, *self._clamp_out)
        self.l_edges = self._solve_separation()
        self._z1, self._z2 = self._edge_origins(self.l_edges)

    # -- geometry of the two edges
    def _edge_origins(self, sep):
        """Enge origins (s = 0) of the entrance and exit edge for EFBs at z_c -+ sep/2."""
        return (self.z_c - 0.5 * sep + self._sb_in * self.D,
                self.z_c + 0.5 * sep - self._sb_out * self.D)

    def _jet(self, z, n, z1, z2):
        jin = _enge_edge_jet((z1 - z) / self.D, -1.0 / self.D, self.coeffs, n, *self._clamp_in)
        jout = _enge_edge_jet((z - z2) / self.D, 1.0 / self.D, self.coeffs_exit, n, *self._clamp_out)
        if self.combine == "product":
            return _jet_mul(jin, jout)
        jet = jin + jout
        jet[0] -= 1.0
        return jet

    def _span(self, z1, z2):
        return z1 - self._clamp_in[1] * self.D, z2 + self._clamp_out[1] * self.D

    def _integral_for(self, sep):
        z1, z2 = self._edge_origins(sep)
        za, zb = self._span(z1, z2)
        if zb <= za:
            return 0.0
        n = int(min(400001, max(4001, 400.0 * (zb - za) / self.D)))
        z = np.linspace(za, zb, n)
        return float(trapezoid(self._jet(z, 0, z1, z2)[0], z))

    def _solve_separation(self):
        if self.combine == "sum":
            return self.L_eff
        target = self.L_eff

        def f(sep):
            return self._integral_for(sep) - target
        f0 = f(target)
        if abs(f0) <= 1e-12 * target:
            return target
        width = ((self._clamp_in[1] - self._clamp_in[0]) + (self._clamp_out[1] - self._clamp_out[0])) * self.D
        lo, hi = target, target
        for _ in range(60):
            if f0 < 0.0:
                hi += width
                if f(hi) > 0.0:
                    break
            else:
                lo -= width
                if f(lo) < 0.0:
                    break
        return float(brentq(f, lo, hi, xtol=1e-15, rtol=1e-13, maxiter=200))

    @property
    def z_efb(self) -> Tuple[float, float]:
        """Per-edge effective field boundaries (z_c -+ l/2; for overlapping fringes l > L_eff)."""
        return self.z_c - 0.5 * self.l_edges, self.z_c + 0.5 * self.l_edges

    def efb_coeffs(self) -> Tuple[np.ndarray, np.ndarray]:
        """Entrance and exit coefficients re-expressed with s measured from each edge's EFB (as conventionally
        tabulated; equal to the given coefficients when those were already EFB-referenced)."""
        return _shift_poly(self.coeffs, self._sb_in), _shift_poly(self.coeffs_exit, self._sb_out)

    # -- FringeProfile API
    def derivs(self, z, n: int = 0) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        jet = self._jet(z.ravel(), int(n), self._z1, self._z2)
        return (jet * _FACT[:n + 1, None]).reshape((n + 1,) + z.shape)

    def support(self):
        return self._span(self._z1, self._z2)

    def integral(self, n: int = 0) -> float:
        return self._integral_for(self.l_edges)

    def shifted(self, dz: float) -> "EngeProfile":
        return EngeProfile(self.L_eff, self.z_c + dz, self.r0, self._coeffs_spec, self._coeffs_exit_spec,
                           self.scale, self.combine)

    def with_length(self, L_eff: float) -> "EngeProfile":
        return EngeProfile(L_eff, self.z_c, self.r0, self._coeffs_spec, self._coeffs_exit_spec,
                           self.scale, self.combine)

    def to_dict(self) -> dict:
        d = {"type": "enge", "L_eff": self.L_eff, "z_c": self.z_c, "r0": self.r0, "coeffs": self._coeffs_spec,
             "scale": self.scale, "combine": self.combine}
        if self._coeffs_exit_spec is not None:
            d["coeffs_exit"] = self._coeffs_exit_spec
        return d

    def __repr__(self):
        c = self._coeffs_spec if isinstance(self._coeffs_spec, str) else np.round(self.coeffs, 5).tolist()
        return (f"EngeProfile(L_eff={self.L_eff:.6g} m, z_c={self.z_c:.6g} m, D={self.D:.4g} m, coeffs={c}"
                + ("" if self._coeffs_exit_spec is None else ", asymmetric") + f", {self.combine})")

    # -- fitting
    @classmethod
    def fit(cls, z, g, r0: float, *, n_coeffs: int = 4, symmetric: bool = False, fit_amplitude: bool = True,
            scale: Union[str, float] = "diameter", combine: str = "product", weights=None,
            init: Union[str, Sequence[float]] = "cosy_quad") -> Tuple["EngeProfile", dict]:
        """
        Fit Enge edges to a tabulated profile g(z) (any normalization; the body sign may be negative).

        n_coeffs coefficients per edge (a1..an); symmetric=True ties the exit edge to the entrance one. With
        fit_amplitude the model is A * g_Enge(z), A being the body level of the data (for a gradient divided by the
        ideal value: the body-gradient factor kappa). Returns (profile, info): the profile is normalized (g -> 1 in
        the body, L_eff = integral g dz of the fitted shape) with EFB-referenced coefficients; info holds
        'amplitude', 'rms', 'max_abs' (residuals relative to the peak of the data), the coefficient arrays,
        'z_efb' and 'L_eff_data' = integral of the data / A.
        """
        z = np.asarray(z, dtype=float).ravel()
        g = np.asarray(g, dtype=float).ravel()
        order = np.argsort(z)
        z, g = z[order], g[order]
        sign = 1.0 if g[np.argmax(np.abs(g))] >= 0.0 else -1.0
        gs = sign * g
        peak = float(gs.max())
        D = _enge_length(scale, r0)
        above = np.nonzero(gs >= 0.5 * peak)[0]
        z_ref_in, z_ref_out = float(z[above[0]]), float(z[above[-1]])
        if z_ref_out <= z_ref_in:
            z_ref_out = z_ref_in + 1e-6
        a0 = np.zeros(n_coeffs)
        init_c = _enge_coeffs(init)
        a0[:min(n_coeffs, len(init_c))] = init_c[:n_coeffs]
        a0[0] = 0.0
        w = np.ones_like(z) if weights is None else np.asarray(weights, dtype=float)[order]

        def model(p):
            amp = p[0] if fit_amplitude else 1.0
            ain = p[1:1 + n_coeffs]
            aout = ain if symmetric else p[1 + n_coeffs:1 + 2 * n_coeffs]
            ein = expit(-np.polynomial.polynomial.polyval((z_ref_in - z) / D, ain))
            eout = expit(-np.polynomial.polynomial.polyval((z - z_ref_out) / D, aout))
            shape = ein * eout if combine == "product" else ein + eout - 1.0
            return amp * shape

        def residual(p):
            ain = p[1:1 + n_coeffs]
            aout = ain if symmetric else p[1 + n_coeffs:1 + 2 * n_coeffs]
            return np.concatenate([(model(p) - gs) * w / peak,
                                   _edge_penalty(ain), [] if symmetric else _edge_penalty(aout)])

        p0 = np.concatenate([[peak], a0] + ([] if symmetric else [a0]))
        res = least_squares(residual, p0, method="trf", x_scale="jac", max_nfev=20000)
        p = res.x
        amp = float(p[0]) if fit_amplitude else 1.0
        ain = p[1:1 + n_coeffs]
        aout = ain if symmetric else p[1 + n_coeffs:1 + 2 * n_coeffs]
        resid = model(p) - gs
        # re-reference both edges to their own EFB, then rebuild as a normalized profile
        cl_in, cl_out = _enge_clamps(ain), _enge_clamps(aout)
        sb_in, sb_out = _enge_efb_offset(ain, *cl_in), _enge_efb_offset(aout, *cl_out)
        c_in, c_out = _shift_poly(ain, sb_in), _shift_poly(aout, sb_out)
        z_efb_in, z_efb_out = z_ref_in - sb_in * D, z_ref_out + sb_out * D
        tmp = cls(1.0, 0.0, r0, c_in, None if symmetric else c_out, scale, combine)
        L_eff = tmp._integral_for(z_efb_out - z_efb_in)
        prof = cls(L_eff, 0.5 * (z_efb_in + z_efb_out), r0, c_in, None if symmetric else c_out, scale, combine)
        info = {"amplitude": sign * amp, "rms": float(np.sqrt(np.mean(resid ** 2)) / peak),
                "max_abs": float(np.max(np.abs(resid)) / peak), "coeffs_in": c_in, "coeffs_out": c_out,
                "z_efb": (z_efb_in, z_efb_out), "L_eff_data": float(trapezoid(gs, z) / amp),
                "success": bool(res.success), "message": res.message}
        return prof, info


class TabulatedProfile(FringeProfile):
    """
    A tabulated on-axis profile (from OPERA / COMSOL / a BEM map), smoothed by a Gaussian of width sigma so that
    every derivative exists and is analytic: g_s = g_lin * N(0, sigma), with g_lin the piecewise-linear interpolant
    (continued as a constant beyond the table). g_s'' = sum_i kappa_i K(z - z_i) with kappa_i the slope changes at
    the nodes, so all derivatives are sums of Gaussian derivatives (Hermite functions).

    sigma defaults to the median node spacing. The smoothing preserves integral g dz (for a table that ends at
    zero) and widens the fringe by sigma in quadrature. normalize='peak' divides by the extreme value.
    """
    kind = "tabulated"

    def __init__(self, z, g, sigma: Optional[float] = None, normalize: Optional[Union[str, float]] = None):
        z = np.asarray(z, dtype=float).ravel()
        g = np.asarray(g, dtype=float).ravel()
        if z.shape != g.shape or len(z) < 3:
            raise ValueError("TabulatedProfile needs matching z and g arrays of at least 3 points")
        order = np.argsort(z)
        z, g = z[order], g[order]
        if np.any(np.diff(z) <= 0.0):
            raise ValueError("TabulatedProfile: z values must be distinct")
        if normalize == "peak":
            g = g / g[np.argmax(np.abs(g))]
        elif normalize is not None:
            g = g / float(normalize)
        self.z_tab, self.g_tab = z, g
        self.sigma = float(np.median(np.diff(z)) if sigma is None else sigma)
        if not self.sigma > 0.0:
            raise ValueError("sigma must be positive")
        m = np.concatenate([[0.0], np.diff(g) / np.diff(z), [0.0]])
        self._kappa = np.diff(m)
        self.L_eff = float(trapezoid(g, z))
        self.z_c = float(trapezoid(g * z, z) / self.L_eff) if self.L_eff != 0.0 else float(np.mean(z))
        if max(abs(g[0]), abs(g[-1])) > 1e-3 * np.max(np.abs(g)):
            warnings.warn("TabulatedProfile: the table does not end near zero; g is continued as a constant")

    def derivs(self, z, n: int = 0) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        zz = z.ravel()
        out = np.empty((n + 1, zz.size))
        s = self.sigma
        kap = self._kappa
        step = max(1, 4_000_000 // len(kap))
        for i0 in range(0, zz.size, step):
            u = (zz[i0:i0 + step, None] - self.z_tab[None, :]) / s
            phi = np.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)
            out[0, i0:i0 + step] = self.g_tab[0] + s * ((u * ndtr(u) + phi) @ kap)
            if n >= 1:
                out[1, i0:i0 + step] = ndtr(u) @ kap
            if n >= 2:
                he_prev, he = np.ones_like(u), u                     # He_0, He_1
                for m in range(2, n + 1):
                    j = m - 2                                        # K^(j) = (-1)^j He_j(u) phi(u) / s^(j+1)
                    hj = he_prev if j == 0 else he
                    out[m, i0:i0 + step] = ((-1.0) ** j / s ** (j + 1)) * ((hj * phi) @ kap)
                    if j >= 1:
                        he_prev, he = he, u * he - j * he_prev
        return out.reshape((n + 1,) + z.shape)

    def support(self):
        return float(self.z_tab[0] - 6.0 * self.sigma), float(self.z_tab[-1] + 6.0 * self.sigma)

    def integral(self, n: int = 0) -> float:
        return self.L_eff

    def shifted(self, dz: float) -> "TabulatedProfile":
        return TabulatedProfile(self.z_tab + dz, self.g_tab, self.sigma)

    def to_dict(self) -> dict:
        return {"type": "tabulated", "z": self.z_tab.tolist(), "g": self.g_tab.tolist(), "sigma": self.sigma}

    def __repr__(self):
        return (f"TabulatedProfile({len(self.z_tab)} nodes, z {self.z_tab[0]:.4g}..{self.z_tab[-1]:.4g} m, "
                f"sigma={self.sigma:.3g} m, L_eff={self.L_eff:.6g} m)")


class HardEdgeProfile(FringeProfile):
    """The hard-edge limit: g = 1 for |z - z_c| < L/2, 0 outside (1/2 on the edges); the derivatives (delta
    functions at the edges) are dropped, so the field is a pure 2D quadrupole inside and nothing outside --
    Maxwell's equations fail at the edges, as in any hard-edge model."""
    kind = "hard_edge"

    def __init__(self, L_eff: float, z_c: float = 0.0):
        self.L_eff = float(L_eff)
        self.z_c = float(z_c)

    def derivs(self, z, n: int = 0) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        d = np.abs(z - self.z_c) - 0.5 * self.L_eff
        out = np.zeros((n + 1,) + z.shape)
        out[0] = np.where(d < 0.0, 1.0, np.where(d == 0.0, 0.5, 0.0))
        return out

    def support(self):
        return self.z_c - 0.5 * self.L_eff, self.z_c + 0.5 * self.L_eff

    def integral(self, n: int = 0) -> float:
        return self.L_eff

    def shifted(self, dz: float) -> "HardEdgeProfile":
        return HardEdgeProfile(self.L_eff, self.z_c + dz)

    def to_dict(self) -> dict:
        return {"type": "hard_edge", "L_eff": self.L_eff, "z_c": self.z_c}

    def __repr__(self):
        return f"HardEdgeProfile(L_eff={self.L_eff:.6g} m, z_c={self.z_c:.6g} m)"


def profile_from_dict(d: dict, r0: Optional[float] = None) -> FringeProfile:
    """Rebuild a profile from to_dict() output (or a hand-written spec; 'file' = two-column z [m], g text file)."""
    d = dict(d)
    kind = d.pop("type", "enge")
    if kind == "enge":
        return EngeProfile(d.pop("L_eff"), d.pop("z_c", 0.0), d.pop("r0", r0), d.pop("coeffs", "cosy_quad"),
                           d.pop("coeffs_exit", None), d.pop("scale", "diameter"), d.pop("combine", "product"))
    if kind == "tabulated":
        if "file" in d:
            tab = np.loadtxt(d.pop("file"), ndmin=2)
            z, g = tab[:, 0], tab[:, 1]
        else:
            z, g = d.pop("z"), d.pop("g")
        return TabulatedProfile(z, g, d.pop("sigma", None), d.pop("normalize", None))
    if kind == "hard_edge":
        return HardEdgeProfile(d.pop("L_eff"), d.pop("z_c", 0.0))
    raise ValueError(f"unknown profile type {kind!r}")


# ============================================================================
# The quadrupole series
# ============================================================================

_MAX_ORDER = 8
_KL = [(-1) ** n * 2.0 / (4 ** n * math.factorial(n) * math.factorial(n + 2)) for n in range(_MAX_ORDER + 1)]


def _quad_series(xl, yl, gd, cstar, L, hessian=False):
    """
    U = sum_{j<=L} k_j g^(2j) Re[c* Z_j], Z_j = w^2 rho^j, with its gradient (Ux, Uy, Uz) and, if asked, the
    Hessian (N, 3, 3). gd holds g, g', g'', ... (2L+2 rows for the gradient, 2L+3 for the Hessian).
    """
    w = xl + 1j * yl
    w2 = w * w
    rho = xl * xl + yl * yl
    npts = xl.shape[0]
    U = np.zeros(npts)
    Ux = np.zeros(npts)
    Uy = np.zeros(npts)
    Uz = np.zeros(npts)
    if hessian:
        H = np.zeros((npts, 3, 3))
    r_pow = [np.ones(npts)]                                   # rho^0, rho^1, ...
    for _ in range(L):
        r_pow.append(r_pow[-1] * rho)
    for j in range(L + 1):
        k = _KL[j]
        g0, g1 = gd[2 * j], gd[2 * j + 1]
        rl = r_pow[j]
        Z = w2 * rl
        Zx = (j + 2) * w * rl
        Zy = 1j * (j + 2) * w * rl
        if j >= 1:
            t = j * w * w2 * r_pow[j - 1]
            Zx = Zx + t
            Zy = Zy - 1j * t
        cZ = (cstar * Z).real
        U += k * g0 * cZ
        Ux += k * g0 * (cstar * Zx).real
        Uy += k * g0 * (cstar * Zy).real
        Uz += k * g1 * cZ
        if hessian:
            g2 = gd[2 * j + 2]
            Zww = (j + 2) * (j + 1) * rl + 0j
            Zwwb = (j + 2) * j * w2 * r_pow[j - 1] if j >= 1 else 0.0
            Zwbwb = j * (j - 1) * w2 * w2 * r_pow[j - 2] if j >= 2 else 0.0
            H[:, 0, 0] += k * g0 * (cstar * (Zww + 2.0 * Zwwb + Zwbwb)).real
            H[:, 1, 1] += k * g0 * (cstar * (-Zww + 2.0 * Zwwb - Zwbwb)).real
            H[:, 0, 1] += k * g0 * (cstar * 1j * (Zww - Zwbwb)).real
            H[:, 0, 2] += k * g1 * (cstar * Zx).real
            H[:, 1, 2] += k * g1 * (cstar * Zy).real
            H[:, 2, 2] += k * g2 * cZ
    if hessian:
        H[:, 1, 0] = H[:, 0, 1]
        H[:, 2, 0] = H[:, 0, 2]
        H[:, 2, 1] = H[:, 1, 2]
        return U, (Ux, Uy, Uz), H
    return U, (Ux, Uy, Uz)


def _normalize_kind(kind):
    k = str(kind).strip().lower()
    if k in ("electric", "electrostatic", "e"):
        return "electric"
    if k in ("magnetic", "magnetostatic", "m", "b"):
        return "magnetic"
    raise ValueError(f"kind must be 'electric' or 'magnetic', got {kind!r}")


def beam_rigidity(mass_mev: float, ekin_mev: float, charge_state: float = 1.0) -> Tuple[float, float]:
    """(B rho [T m], v [m/s]) of an ion of rest energy mass_mev and kinetic energy ekin_mev [MeV]."""
    pc = math.sqrt(ekin_mev * (ekin_mev + 2.0 * mass_mev))           # MeV
    return pc * 1e6 / (CLIGHT * charge_state), CLIGHT * pc / (mass_mev + ekin_mev)


# ============================================================================
# The analytic quadrupole
# ============================================================================

_STRENGTH_KEYS = ("V0", "G0", "B_tip", "body_gradient")


class AnalyticQuadrupole(FieldBase):
    """
    Analytic 3D field of an electrostatic or magnetic quadrupole with fringe fields (see the module docstring for
    the series, the sign and pole conventions and the references).

    Parameters
    ----------
    kind : 'electric' or 'magnetic'
    r0 : float
        Bore (pole-tip) radius [m].
    profile : FringeProfile or dict, optional
        Longitudinal profile g(z). If omitted, an EngeProfile is built from L_eff, z_c, enge, enge_exit, scale and
        combine (enge defaults to DEFAULT_ENGE[kind]).
    V0 : float
        Electric: pole voltage [V] (electrodes at +V0 on +-x, -V0 on +-y); body gradient 2 kappa V0 / r0^2.
    G0, B_tip : float
        Magnetic: body gradient [T/m] (By = G0 x) or pole-tip field [T] (G0 = kappa B_tip / r0).
    body_gradient : float
        Either kind: the body gradient directly, in V/m^2 or T/m (E = gE (-x, y), B = G0 (y, x) for alpha = 0).
    gradient_factor : float
        kappa, real body gradient / ideal value (used with V0 or B_tip; ~0.99 for the HCHC electrostatic quads).
    alpha_deg : float
        Active rotation about +z [deg] (alpha = 45 deg: skew quad).
    offset : (dx, dy)
        Transverse position of the quad axis [m].
    order : int
        L, the number of z-derivative pairs kept: the transverse field carries g ... g^(2L), the axial one
        g' ... g^(2L+1); div residual O(r^(2L+2) g^(2L+2)). Default 2.
    r_max : float, optional
        Radius about the axis beyond which field and potential are returned as zero (the series is only meaningful
        inside the bore; zero mirrors the gridded maps' fill value outside their domain). Default: no cut.
    label : str, optional
    """

    def __init__(self, kind: str, *, r0: float, profile: Optional[Union[FringeProfile, dict]] = None,
                 L_eff: Optional[float] = None, z_c: Optional[float] = None, enge=None, enge_exit=None,
                 scale: Union[str, float] = "diameter", combine: str = "product",
                 V0: Optional[float] = None, G0: Optional[float] = None, B_tip: Optional[float] = None,
                 body_gradient: Optional[float] = None, gradient_factor: float = 1.0,
                 alpha_deg: float = 0.0, offset: Sequence[float] = (0.0, 0.0), order: int = 2,
                 r_max: Optional[float] = None, label: Optional[str] = None):
        self.kind = _normalize_kind(kind)
        self.r0 = float(r0)
        if not self.r0 > 0.0:
            raise ValueError("r0 must be positive")
        self.gradient_factor = float(gradient_factor)

        # -- longitudinal profile
        if profile is not None:
            if L_eff is not None or z_c is not None or enge is not None or enge_exit is not None:
                raise ValueError("give either profile= or L_eff/z_c/enge, not both")
            self.profile = profile_from_dict(profile, r0=self.r0) if isinstance(profile, dict) else profile
        else:
            if L_eff is None:
                raise ValueError("an AnalyticQuadrupole needs a profile or an effective length L_eff")
            self.profile = EngeProfile(L_eff, 0.0 if z_c is None else z_c, self.r0,
                                       DEFAULT_ENGE[self.kind] if enge is None else enge, enge_exit, scale, combine)
        if not isinstance(self.profile, FringeProfile):
            raise TypeError("profile must be a FringeProfile")

        # -- strength
        given = {k: v for k, v in (("V0", V0), ("G0", G0), ("B_tip", B_tip), ("body_gradient", body_gradient))
                 if v is not None}
        if len(given) != 1:
            raise ValueError(f"give exactly one strength ({', '.join(_STRENGTH_KEYS)}), got {sorted(given)}")
        (key, value), = given.items()
        value = float(value)
        if self.kind == "electric" and key in ("G0", "B_tip"):
            raise ValueError(f"{key} is a magnetic strength; an electric quad takes V0 or body_gradient")
        if self.kind == "magnetic" and key == "V0":
            raise ValueError("V0 is an electric strength; a magnetic quad takes G0, B_tip or body_gradient")
        self._strength = (key, value)
        if key == "V0":
            self.body_gradient = 2.0 * self.gradient_factor * value / self.r0 ** 2
        elif key == "B_tip":
            self.body_gradient = self.gradient_factor * value / self.r0
        else:
            self.body_gradient = value

        # -- placement and model
        self.alpha_deg = float(alpha_deg)
        self.offset = (float(offset[0]), float(offset[1]))
        self.order = int(order)
        if not 0 <= self.order <= _MAX_ORDER:
            raise ValueError(f"order must be 0..{_MAX_ORDER}")
        self.r_max = None if r_max is None else float(r_max)
        self.label = label or "{} quadrupole".format("Electrostatic" if self.kind == "electric" else "Magnetic")

    # ------------------------------------------------------------------ descriptors
    @property
    def field_type(self) -> str:
        """'electric' or 'magnetic' (the Field metadata convention)."""
        return self.kind

    @property
    def units(self) -> str:
        return "V/m" if self.kind == "electric" else "T"

    @property
    def potential_units(self) -> str:
        return "V" if self.kind == "electric" else "T m"

    @property
    def V0(self) -> Optional[float]:
        """Electric: equivalent pole voltage [V] (body_gradient r0^2 / (2 kappa))."""
        if self.kind != "electric":
            return None
        return self.body_gradient * self.r0 ** 2 / (2.0 * self.gradient_factor)

    @property
    def G0(self) -> Optional[float]:
        """Magnetic: body gradient [T/m]."""
        return self.body_gradient if self.kind == "magnetic" else None

    @property
    def L_eff(self) -> float:
        return self.profile.L_eff

    @property
    def z_c(self) -> float:
        return self.profile.z_c

    @property
    def integrated_gradient(self) -> float:
        """body_gradient * L_eff: V/m (electric) or T (magnetic)."""
        return self.body_gradient * self.profile.L_eff

    @property
    def pole_angle_deg(self) -> float:
        """Azimuth of the positive pole: the +V0 electrode (electric) or a S pole for G0 > 0 (magnetic)."""
        return self.alpha_deg + (45.0 if self.kind == "magnetic" else 0.0)

    def _cstar(self):
        return np.exp(-2j * np.radians(self.pole_angle_deg))

    def gradient_on_axis(self, z) -> np.ndarray:
        """Local gradient body_gradient * g(z) [V/m^2 or T/m]."""
        return self.body_gradient * self.profile(z)

    def focusing_strength(self, mass_mev: float, ekin_mev: float, charge_state: float = 1.0) -> float:
        """Body k [1/m^2] for an ion (paraxial x'' = -k g(z) x in the quad's own x plane; y sees -k):
        G0 / (B rho) magnetic, gE / (B rho v) electric. For a magnetic quad this assumes motion along +z."""
        brho, v = beam_rigidity(mass_mev, ekin_mev, charge_state)
        return self.body_gradient / brho if self.kind == "magnetic" else self.body_gradient / (brho * v)

    # ------------------------------------------------------------------ evaluation
    def _prepare(self, pts):
        pts = np.asarray(pts, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"Points must have shape (M, 3), got {pts.shape}")
        xl = pts[:, 0] - self.offset[0]
        yl = pts[:, 1] - self.offset[1]
        mask = None
        if self.r_max is not None:
            mask = xl * xl + yl * yl <= self.r_max ** 2
        return pts, xl, yl, mask

    def _profile_derivs(self, z, n):
        """g ... g^(n) at z; a grid's repeated z values are evaluated once."""
        if z.size > 4096:
            zu, inv = np.unique(z, return_inverse=True)
            if zu.size < z.size // 4:
                return self.profile.derivs(zu, n)[:, inv.ravel()]
        return self.profile.derivs(z, n)

    def _series(self, pts, n_extra, hessian=False):
        pts, xl, yl, mask = self._prepare(pts)
        if mask is not None and not np.all(mask):
            sel = np.nonzero(mask)[0]
            pts, xl, yl = pts[sel], xl[sel], yl[sel]
        else:
            sel = None
        gd = self._profile_derivs(pts[:, 2], 2 * self.order + n_extra)
        return sel, _quad_series(xl, yl, gd, self._cstar(), self.order, hessian=hessian)

    def __call__(self, pts: np.ndarray) -> np.ndarray:
        """Field at points (M, 3) -> (M, 3): E [V/m] (electric) or B [T] (magnetic)."""
        n = 1 if np.asarray(pts).ndim == 1 else len(pts)
        sel, (_, (Ux, Uy, Uz)) = self._series(pts, 1)
        amp = 0.5 * self.body_gradient * (-1.0 if self.kind == "electric" else 1.0)
        f = amp * np.column_stack([Ux, Uy, Uz])
        if sel is None:
            return f
        out = np.zeros((n, 3))
        out[sel] = f
        return out

    def potential(self, pts: np.ndarray) -> np.ndarray:
        """Scalar potential (M,), field = -grad(potential): phi [V] (electric) or psi [T m] (magnetic)."""
        n = 1 if np.asarray(pts).ndim == 1 else len(pts)
        sel, (U, _) = self._series(pts, 1)
        amp = 0.5 * self.body_gradient * (1.0 if self.kind == "electric" else -1.0)
        if sel is None:
            return amp * U
        out = np.zeros(n)
        out[sel] = amp * U
        return out

    def gradient(self, pts: np.ndarray) -> np.ndarray:
        """Analytic Jacobian (M, 3, 3), grad[i, j, k] = dF_j / dx_k (symmetric: the field is a gradient)."""
        n = 1 if np.asarray(pts).ndim == 1 else len(pts)
        sel, (_, _, H) = self._series(pts, 2, hessian=True)
        amp = 0.5 * self.body_gradient * (-1.0 if self.kind == "electric" else 1.0)
        if sel is None:
            return amp * H
        out = np.zeros((n, 3, 3))
        out[sel] = amp * H
        return out

    # ------------------------------------------------------------------ copies, rotations, bases
    def _init_kwargs(self) -> dict:
        kw = {"r0": self.r0, "profile": self.profile, "gradient_factor": self.gradient_factor,
              "alpha_deg": self.alpha_deg, "offset": self.offset, "order": self.order, "r_max": self.r_max,
              "label": self.label}
        kw[self._strength[0]] = self._strength[1]
        return kw

    def copy(self, **changes) -> "AnalyticQuadrupole":
        """A copy with some constructor parameters changed (a new strength replaces the old one; L_eff / z_c /
        enge build a new Enge profile)."""
        kw = self._init_kwargs()
        if any(k in changes for k in _STRENGTH_KEYS):
            for k in _STRENGTH_KEYS:
                kw.pop(k, None)
        if any(k in changes for k in ("L_eff", "z_c", "enge", "enge_exit", "scale", "combine")):
            kw.pop("profile")
            if isinstance(self.profile, EngeProfile):
                p = self.profile
                kw.update(L_eff=p.L_eff, z_c=p.z_c, enge=p._coeffs_spec, enge_exit=p._coeffs_exit_spec,
                          scale=p.scale, combine=p.combine)
        kw.update(changes)
        if type(self) is AnalyticQuadrupole:
            return AnalyticQuadrupole(self.kind, **kw)
        return type(self)(**kw)

    def rotated(self, dalpha_deg: float) -> "AnalyticQuadrupole":
        return self.copy(alpha_deg=self.alpha_deg + float(dalpha_deg))

    def shifted(self, dz: float = 0.0, dx: float = 0.0, dy: float = 0.0) -> "AnalyticQuadrupole":
        return self.copy(profile=self.profile.shifted(dz), offset=(self.offset[0] + dx, self.offset[1] + dy))

    def normal_form(self, unit: float = 1.0) -> "AnalyticQuadrupole":
        """This quad at unit strength (in its own strength parameter: 1 V, 1 T/m, ...), same angle."""
        return self.copy(**{self._strength[0]: unit})

    def skew_form(self, unit: float = 1.0) -> "AnalyticQuadrupole":
        """This quad at unit strength, turned by +45 deg: Q(alpha0 + a) = s (cos 2a N + sin 2a S)."""
        return self.copy(**{self._strength[0]: unit}, alpha_deg=self.alpha_deg + 45.0)

    @staticmethod
    def superpose(normal: FieldBase, skew: FieldBase, alpha_deg: float, scale: float = 1.0) -> CompositeField:
        """scale * (cos 2a * normal + sin 2a * skew): the normal form turned by alpha_deg (exact here, since the
        series holds the 2-theta harmonic only; for a BEM basis it is exact for that harmonic only)."""
        a = np.radians(alpha_deg)
        return CompositeField([normal, skew], [scale * np.cos(2 * a), scale * np.sin(2 * a)])

    # ------------------------------------------------------------------ grid sampling
    def default_bounds(self, r_extent: Optional[float] = None, tol: float = 1e-5):
        """((x0 - R, x0 + R), (y0 - R, y0 + R), z range where g > tol), R = r_extent or r_max or r0."""
        R = float(r_extent or self.r_max or self.r0)
        z0, z1 = self.profile.z_range(tol)
        return ((self.offset[0] - R, self.offset[0] + R), (self.offset[1] - R, self.offset[1] + R), (z0, z1))

    def to_field(self, like=None, *, x=None, y=None, z=None, bounds=None, spacing=None,
                 include_potential: Optional[bool] = None, label: Optional[str] = None, chunk: int = 131072,
                 **field_kwargs) -> Field:
        """
        Sample onto a regular grid -> gridded Field (see FieldBase.to_field for the grid options). Without any
        grid argument the grid is default_bounds() at spacing r0 / 8 (or `spacing`). The potential is sampled too
        for an electric quad unless include_potential=False. Metadata: field_type, units, the quad's to_dict().
        """
        if like is None and x is None and y is None and z is None:
            bounds = self.default_bounds() if bounds is None else bounds
            spacing = self.r0 / 8.0 if spacing is None else spacing
        if include_potential is None:
            include_potential = self.kind == "electric"
        if self.r_max is None:
            from ..field import _sampling_axes
            ax = _sampling_axes(like, x, y, z, bounds, spacing)
            reach = max(abs(ax[0][0] - self.offset[0]), abs(ax[0][-1] - self.offset[0]),
                        abs(ax[1][0] - self.offset[1]), abs(ax[1][-1] - self.offset[1]))   # half-width of the box
            if reach > 1.25 * self.r0:
                warnings.warn(f"sampling {self.label} out to r = {1e3 * reach:.0f} mm (r0 = {1e3 * self.r0:.0f} mm) "
                              f"without r_max: the series is meaningless inside the electrodes and grows like "
                              f"r^{2 * self.order + 1} there; give the quad r_max (e.g. r0 + one grid cell)")
        field = super().to_field(like, x=x, y=y, z=z, bounds=bounds, spacing=spacing,
                                 include_potential=include_potential, label=label or self.label, chunk=chunk,
                                 **field_kwargs)
        field._metadata["units"] = {"length": "m", "field": self.units,
                                    "potential": self.potential_units if include_potential else None}
        return field

    # ------------------------------------------------------------------ serialization
    def to_dict(self) -> dict:
        d = {"kind": self.kind, "r0": self.r0, self._strength[0]: self._strength[1],
             "gradient_factor": self.gradient_factor, "alpha_deg": self.alpha_deg, "offset": list(self.offset),
             "order": self.order, "r_max": self.r_max, "label": self.label, "profile": self.profile.to_dict()}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "AnalyticQuadrupole":
        d = dict(d)
        if "kind" not in d:
            raise ValueError("a quadrupole spec needs 'kind' ('electric' or 'magnetic')")
        kind = _normalize_kind(d.pop("kind"))
        name = d.pop("name", None)
        if name and "label" not in d:
            d["label"] = name
        klass = {"electric": ElectrostaticQuadrupole, "magnetic": MagneticQuadrupole}[kind]
        if cls is not AnalyticQuadrupole and not issubclass(klass, cls):
            raise ValueError(f"{cls.__name__}.from_dict got a {kind} quad")
        return klass(**d)

    def __repr__(self):
        if not hasattr(self, "order"):                   # a constructor that failed part-way
            return f"<{type(self).__name__} (incomplete)>"
        k, v = self._strength
        return (f"{type(self).__name__}({k}={v:.6g}, r0={self.r0:.4g} m, alpha={self.alpha_deg:.4g} deg, "
                f"offset=({self.offset[0]:.4g}, {self.offset[1]:.4g}) m, order={self.order}, {self.profile!r})")

    __str__ = __repr__


class ElectrostaticQuadrupole(AnalyticQuadrupole):
    """AnalyticQuadrupole('electric', ...): give V0 [V] (pole voltage) or body_gradient [V/m^2]."""

    def __init__(self, V0: Optional[float] = None, **kwargs):
        kwargs.pop("kind", None)
        super().__init__("electric", V0=V0, **kwargs)


class MagneticQuadrupole(AnalyticQuadrupole):
    """AnalyticQuadrupole('magnetic', ...): give G0 [T/m], B_tip [T] or body_gradient [T/m]."""

    def __init__(self, G0: Optional[float] = None, **kwargs):
        kwargs.pop("kind", None)
        super().__init__("magnetic", G0=G0, **kwargs)


# ============================================================================
# Quadrupole systems from a JSON-like spec
# ============================================================================


def _load_spec(spec):
    if isinstance(spec, (dict, list)):
        return spec
    spec = str(spec)
    if os.path.exists(spec):
        with open(spec) as fh:
            return json.load(fh)
    return json.loads(spec)


def quadrupoles_from_spec(spec) -> List[AnalyticQuadrupole]:
    """
    Quadrupoles from a spec: a dict / JSON string / JSON file path of the form

        {"defaults": {"kind": "electric", "r0": 0.018, "order": 2, "enge": "cosy_quad"},
         "quads": [{"name": "q1", "z_c": -0.234, "L_eff": 0.058, "V0": 6250, "alpha_deg": -71.2}, ...]}

    (or just the list of quads). Each quad takes the AnalyticQuadrupole keyword arguments (kind, r0, V0 / G0 /
    B_tip / body_gradient, gradient_factor, alpha_deg, offset, order, r_max, and either L_eff, z_c, enge,
    enge_exit, scale, combine or a "profile" dict -- see profile_from_dict); "name" becomes the label.
    """
    spec = _load_spec(spec)
    defaults, quads = ({}, spec) if isinstance(spec, list) else (dict(spec.get("defaults", {})), spec["quads"])
    out = []
    for i, q in enumerate(quads):
        d = dict(defaults)
        if "profile" in q:
            for k in ("L_eff", "z_c", "enge", "enge_exit", "scale", "combine"):
                d.pop(k, None)
        d.update(q)
        name = d.pop("name", None)
        d.setdefault("label", name or "q{}".format(i + 1))
        kind = _normalize_kind(d.pop("kind"))
        out.append(AnalyticQuadrupole(kind, **d))
    return out


def quadrupole_system(spec) -> FieldBase:
    """The superposition of quadrupoles_from_spec(spec): one CompositeField (or the quad itself if only one)."""
    quads = quadrupoles_from_spec(spec)
    if len(quads) == 1:
        return quads[0]
    return CompositeField(quads, [1.0] * len(quads))


# ============================================================================
# Diagnostics: multipole extraction, Maxwell residuals, paraxial optics
# ============================================================================


def _harmonic_columns(x, y, harmonics, quad_terms, sign):
    """Design columns (stacked [Fx; Fy]) of F = sign * grad U for the potential terms of the transverse fit, and
    their degrees in (x, y). The quadrupole family gets quad_terms radial terms Re/Im[w^2 rho^j], j < quad_terms."""
    w = x + 1j * y
    rho = x * x + y * y
    cols, names, degree = [], [], []

    def add(gx, gy, name, d):
        cols.append(sign * np.concatenate([gx, gy]))
        names.append(name)
        degree.append(d)
    for m in harmonics:
        if m == 0:
            add(x, y, "axial", 2)                                   # U = (x^2 + y^2) / 2
        elif m == 2:
            for j in range(max(int(quad_terms), 1)):                # U = Re / Im [w^2 rho^j]
                zx = (j + 2) * w * rho ** j + (j * w ** 3 * rho ** (j - 1) if j else 0.0)
                zy = 1j * ((j + 2) * w * rho ** j - (j * w ** 3 * rho ** (j - 1) if j else 0.0))
                suffix = "" if j == 0 else "r{}".format(2 * j)
                add(zx.real, zy.real, "n2" + suffix, 2 + 2 * j)
                add(zx.imag, zy.imag, "s2" + suffix, 2 + 2 * j)
        else:
            dw = m * w ** (m - 1)                                   # d/dx Re w^m = Re(m w^(m-1)), d/dy = -Im(...)
            add(dw.real, -dw.imag, f"n{m}", m)                      # U = Re w^m
            add(dw.imag, dw.real, f"s{m}", m)                       # U = Im w^m
    return np.column_stack(cols), names, degree


def extract_quadrupole_profile(field, kind: str = "electric", *, r_fit: float, z=None, center=(0.0, 0.0),
                               alpha_deg: Optional[float] = None, harmonics=(0, 1, 2, 3, 4, 6),
                               quad_terms: int = 3, n_ring: int = 24) -> dict:
    """
    The quadrupole content of a 3D field along z, by a least-squares fit of the transverse components in each
    z-plane to F = -grad(phi) (electric) or F = grad(Phi) (magnetic), phi / Phi a sum of 2D multipoles: m = 0 (the
    axially symmetric r^2 term), m = 1 (uniform field), m = 2 with quad_terms radial terms r^2, r^4, r^6 (the fringe
    corrections -g''/12 r^4 and g/384 r^6 of the series; leaving them out biases g in a steep fringe), 3, 4, 6.

    A gridded Field (with ``grid`` / ``grid_values``) is fitted on its own nodes within r_fit of ``center``, plane
    by plane (no interpolation; z = the grid planes); any other FieldBase is sampled on rings at the given z.

    Returns a dict of arrays over z: 'z'; 'gradient' (the normal quadrupole gradient in the quad's own frame at
    alpha_deg, in V/m^2 or T/m -- for an electric quad at V0 this is kappa(z) 2 V0 / r0^2 g(z)); 'skew_gradient'
    (the 45 deg component, which a rotation error or a twisted field shows up in); 'angle_deg' (the field's own
    quad angle, same convention as AnalyticQuadrupole.alpha_deg); 'dipole' (2, nz) [V/m or T]; 'axial' (the m = 0
    coefficient: F = c (x, y)); 'coeffs' (name -> array); 'rms_residual'; 'n_points'. alpha_deg defaults to the
    gradient-weighted mean angle.
    """
    kind = _normalize_kind(kind)
    sign = -1.0 if kind == "electric" else 1.0
    pole_offset = 0.0 if kind == "electric" else 45.0
    x0, y0 = float(center[0]), float(center[1])
    grid = getattr(field, "grid", None)
    values = getattr(field, "grid_values", None)
    if grid is not None and values is not None and z is None and np.asarray(values["x"]).ndim == 3:
        gx, gy, gz = (np.asarray(grid[k], dtype=float) for k in "xyz")
        X, Y = np.meshgrid(gx - x0, gy - y0, indexing="ij")
        sel = X ** 2 + Y ** 2 <= r_fit ** 2 * (1 + 1e-12)
        xs, ys = X[sel], Y[sel]
        scale = getattr(field, "scaling", 1.0)
        fx = scale * np.asarray(values["x"], dtype=float)[sel, :]          # (n_pts, nz)
        fy = scale * np.asarray(values["y"], dtype=float)[sel, :]
        zs = gz
        rhs = np.concatenate([fx, fy], axis=0)
    else:
        if z is None:
            raise ValueError("z is needed for a field without a 3D grid")
        zs = np.atleast_1d(np.asarray(z, dtype=float))
        radii = r_fit * np.array([1.0 / 3.0, 2.0 / 3.0, 1.0])
        th = 2 * np.pi * np.arange(n_ring) / n_ring
        R, T = np.meshgrid(radii, th, indexing="ij")
        xs, ys = (R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()
        xs, ys = np.concatenate([[0.0], xs]), np.concatenate([[0.0], ys])
        pts = np.column_stack([np.repeat(xs + x0, len(zs)), np.repeat(ys + y0, len(zs)), np.tile(zs, len(xs))])
        f = np.asarray(field(pts), dtype=float).reshape(len(xs), len(zs), 3)
        rhs = np.concatenate([f[:, :, 0], f[:, :, 1]], axis=0)
    u, v = xs / r_fit, ys / r_fit                                            # conditioning: fit in units of r_fit
    A, names, degrees = _harmonic_columns(u, v, harmonics, quad_terms, sign)
    coef, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    resid = rhs - A @ coef
    # back to SI: a potential term of degree d fitted through grad_u in u = x / r_fit has c_SI = c / r_fit^(d - 1)
    out_coef = {nm: coef[i] / r_fit ** (d - 1) for i, (nm, d) in enumerate(zip(names, degrees))}
    cn, cs = out_coef["n2"], out_coef["s2"]                              # potential = cn (x^2 - y^2) + cs 2xy + ...
    angle = 0.5 * np.degrees(np.arctan2(cs, cn)) - pole_offset
    angle = (angle + 90.0) % 180.0 - 90.0
    amp = np.hypot(cn, cs)
    if alpha_deg is None:
        wts = amp ** 2
        ang = np.radians(2.0 * (angle + pole_offset))
        alpha_deg = 0.5 * np.degrees(np.arctan2((wts * np.sin(ang)).sum(), (wts * np.cos(ang)).sum())) - pole_offset
    tp = np.radians(alpha_deg + pole_offset)
    normal = 2.0 * (cn * np.cos(2 * tp) + cs * np.sin(2 * tp))
    skew = 2.0 * (-cn * np.sin(2 * tp) + cs * np.cos(2 * tp))
    dip = None
    if "n1" in out_coef:
        dip = sign * np.vstack([out_coef["n1"], out_coef["s1"]])            # F = sign * grad(c x + d y)
    return {"z": zs, "gradient": normal, "skew_gradient": skew, "angle_deg": angle, "alpha_deg": float(alpha_deg),
            "dipole": dip, "axial": sign * out_coef.get("axial", np.zeros_like(zs)), "coeffs": out_coef,
            "rms_residual": np.sqrt(np.mean(resid ** 2, axis=0)), "n_points": int(len(xs))}


def maxwell_residuals(field: FieldBase, pts: np.ndarray, h: Optional[float] = None) -> dict:
    """
    div and curl of a field at points (M, 3): from field.gradient (the analytic Jacobian of an AnalyticQuadrupole)
    or, if h is given or no Jacobian exists, from central differences with step h [m].
    Returns {'div': (M,), 'curl': (M, 3), 'jacobian': (M, 3, 3)} in field units per metre.
    """
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    J = None
    if h is None:
        try:
            J = field.gradient(pts)
        except NotImplementedError:
            h = 1e-5
    if J is None:
        J = np.empty((len(pts), 3, 3))
        for k in range(3):
            d = np.zeros(3)
            d[k] = h
            J[:, :, k] = (field(pts + d) - field(pts - d)) / (2 * h)
    div = J[:, 0, 0] + J[:, 1, 1] + J[:, 2, 2]
    curl = np.column_stack([J[:, 2, 1] - J[:, 1, 2], J[:, 0, 2] - J[:, 2, 0], J[:, 1, 0] - J[:, 0, 1]])
    return {"div": div, "curl": curl, "jacobian": J}


def drift_matrix(L: float) -> np.ndarray:
    return np.array([[1.0, L], [0.0, 1.0]])


def thick_lens_matrix(k: float, L: float) -> np.ndarray:
    """Hard-edge quadrupole (x'' = -k x) of length L: focusing for k > 0, defocusing for k < 0."""
    if k > 0:
        s = math.sqrt(k)
        return np.array([[math.cos(s * L), math.sin(s * L) / s], [-s * math.sin(s * L), math.cos(s * L)]])
    if k < 0:
        s = math.sqrt(-k)
        return np.array([[math.cosh(s * L), math.sinh(s * L) / s], [s * math.sinh(s * L), math.cosh(s * L)]])
    return drift_matrix(L)


def paraxial_matrix(profile: FringeProfile, k0: float, z_in: float, z_out: float, n_steps: int = 4000) -> np.ndarray:
    """Linear transfer matrix (x, x') from z_in to z_out of x'' = -k0 g(z) x (RK4 on n_steps steps)."""
    zs = np.linspace(z_in, z_out, n_steps + 1)
    h = zs[1] - zs[0]
    gz = profile(np.concatenate([zs, zs[:-1] + 0.5 * h]))
    g_node, g_mid = gz[:n_steps + 1], gz[n_steps + 1:]
    M = np.eye(2)                                            # columns: the two fundamental solutions (x, x')
    for i in range(n_steps):
        k1, km, k2 = k0 * g_node[i], k0 * g_mid[i], k0 * g_node[i + 1]

        def f(m, k):
            return np.array([m[1], -k * m[0]])
        a = f(M, k1)
        b = f(M + 0.5 * h * a, km)
        c = f(M + 0.5 * h * b, km)
        d = f(M + h * c, k2)
        M = M + (h / 6.0) * (a + 2 * b + 2 * c + d)
    return M


def fringe_corrected_matrix(profile: FringeProfile, k0: float, z_in: float, z_out: float,
                            first_order: bool = True) -> np.ndarray:
    """
    Hard-edge thick lens of length L_eff between the effective field boundaries, drifts to z_in / z_out, and
    (first_order=True) a first-order fringe matrix at each edge, F = [[1 + k0 I1, k0 I2], [0, 1 - k0 I1]] with the
    fringe integrals of FringeProfile.edge_moments: the soft-edge map to first order in k0 times the fringe area
    moments (valid while k0 * fringe_length^2 << 1 and the two fringes do not overlap).
    """
    em = profile.edge_moments()
    M = drift_matrix(em["z_efb_in"] - z_in)
    if first_order:
        M = np.array([[1 + k0 * em["I1_in"], k0 * em["I2_in"]], [0.0, 1 - k0 * em["I1_in"]]]) @ M
    M = thick_lens_matrix(k0, em["L_eff"]) @ M
    if first_order:
        M = np.array([[1 + k0 * em["I1_out"], k0 * em["I2_out"]], [0.0, 1 - k0 * em["I1_out"]]]) @ M
    return drift_matrix(z_out - em["z_efb_out"]) @ M
