"""Keplerian orbital math, secular + direct dynamics under Planet Nine, and a transparent P9 posterior.

Empirical tag: SIMULATION / MODEL-DEPENDENT INFERENCE. Nothing in this module is a measurement.

Units and frame
---------------
AU, yr, radians internally; degrees at the public API. J2000 ecliptic Cartesian axes.
``GM_SUN = 4 pi^2 AU^3/yr^2`` (so the time unit is the Gaussian year, 365.2569 d).

Physical model
--------------
1. Sun (optionally augmented by the giant-planet masses in the barycentric frame).
2. Jupiter-Neptune as orbit-averaged coplanar rings. For a test particle with r >> a_j the leading
   term is an effective solar oblateness,

       Phi_J2(r) = + mu * C * P2(z/r) / r^3,      C = J2 R^2 = (1/2) * sum_j (m_j / M_sun) a_j^2,

   with the symmetry axis taken along the ecliptic pole (the invariable plane is tilted by 1.58 deg;
   that tilt is neglected and is a stated limitation).
3. Planet Nine on a FIXED Keplerian ellipse (its own J2 precession period is tens of Gyr).

Two integrators
---------------
``integrate_cartesian_nbody``
    Direct heliocentric Cartesian integration (DOP853) with the indirect term
    ``-mu_9 r_9/|r_9|^3``. Exact for the model above, used as the short-horizon cross-check.

``integrate_etno_under_p9``
    First-order secular (orbit-averaged) evolution of the eccentricity vector e and the scaled
    angular momentum vector j = sqrt(1-e^2) h_hat. The J2 part is the exact closed-form average.
    The Planet Nine part is Gauss's method done numerically with no expansion in a/a_9: the test
    orbit and Planet Nine's orbit are both replaced by mass-weighted wires and Gauss's perturbation
    equations are averaged over both (periodic trapezoid rule in the two eccentric anomalies).
    The pair kernel is Plummer-softened with length b (default 3 Hill radii of Planet Nine):
    eTNO and Planet Nine orbits overlap radially, so the wires can pass arbitrarily close, where
    the secular approximation is invalid anyway and an unsoftened wire has a 1/d force singularity.

    What this model cannot do, by construction: it conserves the semi-major axis exactly, so it
    contains no mean-motion resonances, no resonant phase protection and no scattering. Batygin &
    Brown attribute the anti-aligned population to resonance-assisted confinement; a purely secular
    classification is therefore a statement about the averaged Hamiltonian only.

References
----------
Batygin & Brown 2016, AJ 151, 22; Batygin et al. 2019, Phys. Rep. 805, 1;
Brown & Batygin 2021, AJ 162, 219; Brown, Holman & Batygin 2024, AJ 167, 146;
Beust 2016, A&A 590, L2 (non-expanded secular Hamiltonian); Tremaine, Touma & Namouni 2009,
AJ 137, 3706 (vectorial secular equations); Touma, Tremaine & Kazandjian 2009, MNRAS 394, 1085
(softened Gauss wires); Gladman 1993, Icarus 106, 247 (2 sqrt(3) Hill criterion).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Sequence

import numpy as np
from scipy import special
from scipy.integrate import solve_ivp

from planet9.catalog import TNOObject

# --------------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------------

GM_SUN = 4.0 * math.pi ** 2  # AU^3 / yr^2

# IAU 2009 system of astronomical constants (Luzum et al. 2011, CeMDA 110, 293):
# Sun / (planet + satellites) mass ratios.
SUN_TO_PLANET_MASS_RATIO = {
    "Jupiter": 1047.348644,
    "Saturn": 3497.9018,
    "Uranus": 22902.98,
    "Neptune": 19412.26,
}
M_SUN_OVER_M_EARTH = 332946.0487  # IAU 2009

# Standish, "Keplerian elements for approximate positions of the major planets" (JPL SSD),
# Table 1 (valid 1800-2050): J2000 mean elements and their rates per Julian century.
# Columns: a [AU], e, I [deg], L [deg], long. of perihelion [deg], long. of asc. node [deg].
_STANDISH_ELEMENTS = {
    "Jupiter": (
        (5.20288700, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909),
        (-0.00011607, -0.00013253, -0.00183714, 3034.74612775, 0.21252668, 0.20469106),
    ),
    "Saturn": (
        (9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448),
        (-0.00125060, -0.00050991, 0.00193609, 1222.49362201, -0.41897216, -0.28867794),
    ),
    "Uranus": (
        (19.18916464, 0.04725744, 0.77263783, 313.23810451, 170.95427630, 74.01692503),
        (-0.00196176, -0.00004397, -0.00242939, 428.48202785, 0.40805281, 0.04240589),
    ),
    "Neptune": (
        (30.06992276, 0.00859048, 1.77004347, -55.12002969, 44.96476227, 131.78422574),
        (0.00026291, 0.00005105, 0.00035372, 218.45945325, -0.32241464, -0.00508664),
    ),
}

GIANT_PLANET_SEMI_MAJOR_AXIS_AU = {name: el[0][0] for name, el in _STANDISH_ELEMENTS.items()}
GIANT_PLANET_MASS_FRACTION = {name: 1.0 / ratio for name, ratio in SUN_TO_PLANET_MASS_RATIO.items()}
GIANT_PLANET_TOTAL_MASS_FRACTION = sum(GIANT_PLANET_MASS_FRACTION.values())

# Effective J2 R^2 of the Sun + four ring-averaged giant planets [AU^2].
GIANT_PLANET_J2_AU2 = 0.5 * sum(
    GIANT_PLANET_MASS_FRACTION[name] * GIANT_PLANET_SEMI_MAJOR_AXIS_AU[name] ** 2
    for name in SUN_TO_PLANET_MASS_RATIO
)

# Central GM when positions are referred to the Sun + giant-planet barycenter.
GM_BARYCENTRIC = GM_SUN * (1.0 + GIANT_PLANET_TOTAL_MASS_FRACTION)

J2000_JD = 2451545.0
NEPTUNE_CROSSING_Q_AU = 30.0
EMPIRICAL_STATUS = "simulation / model-dependent inference"

CLASS_ANTI_ALIGNED = "anti-aligned_libration"
CLASS_ALIGNED = "aligned_libration"
CLASS_CIRCULATION = "circulation"
CLASS_UNSTABLE = "unstable_scattered"
# Not one of the four dynamical outcomes: the run is shorter than one apsidal cycle, so libration
# and circulation cannot be told apart. Reported instead of guessing.
CLASS_UNRESOLVED = "unresolved_short_baseline"

# (label, catalog pdes, substrings accepted in full_name)
LANDMARK_SEDNOIDS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("Sedna", "90377", ("Sedna", "2003 VB12")),
    ("2012 VP113", "2012 VP113", ("2012 VP113",)),
    ("Leleakuhonua", "541132", ("Leleakuhonua", "2015 TG387")),
    ("2023 KQ14", "2023 KQ14", ("2023 KQ14",)),
    ("2017 OF201", "2017 OF201", ("2017 OF201",)),
    ("2021 RR205", "2021 RR205", ("2021 RR205",)),
)
STABILITY_LANDMARKS = ("Sedna", "2012 VP113", "2023 KQ14")


def wrap_180(angle_deg):
    """Wrap angle(s) in degrees to [-180, 180)."""
    return (np.asarray(angle_deg, dtype=float) + 180.0) % 360.0 - 180.0


# --------------------------------------------------------------------------------------------
# Planet Nine parameters
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Planet9Params:
    """Hypothesised Planet Nine orbit (J2000 ecliptic, referred to the Solar System barycenter)."""

    m_earth: float  # mass (Earth masses)
    a: float        # semi-major axis (AU)
    e: float        # eccentricity
    i: float        # inclination (deg)
    om: float       # longitude of ascending node Omega (deg)
    w: float        # argument of perihelion omega (deg)

    @property
    def varpi(self) -> float:
        return (self.om + self.w) % 360.0

    @property
    def pole_vector(self) -> tuple[float, float, float]:
        ir = math.radians(self.i)
        omr = math.radians(self.om)
        return (math.sin(ir) * math.sin(omr), -math.sin(ir) * math.cos(omr), math.cos(ir))

    @property
    def q(self) -> float:
        return self.a * (1.0 - self.e)

    @property
    def ad(self) -> float:
        return self.a * (1.0 + self.e)

    @property
    def gm(self) -> float:
        """GM of Planet Nine [AU^3/yr^2]."""
        return GM_SUN * self.m_earth / M_SUN_OVER_M_EARTH

    @property
    def hill_radius_au(self) -> float:
        """Hill radius evaluated at the semi-major axis [AU]."""
        return self.a * (self.m_earth / (3.0 * M_SUN_OVER_M_EARTH)) ** (1.0 / 3.0)

    def to_dict(self) -> dict[str, float]:
        return {
            "m_earth": float(self.m_earth),
            "a": float(self.a),
            "e": float(self.e),
            "i": float(self.i),
            "om": float(self.om),
            "w": float(self.w),
            "varpi": float(self.varpi),
            "q": float(self.q),
            "ad": float(self.ad),
        }


# --------------------------------------------------------------------------------------------
# Exact Keplerian orbital math
# --------------------------------------------------------------------------------------------


def solve_kepler_elliptic(M, e, tol: float = 1e-13):
    """Solve Kepler's equation E - e sin(E) = M for the eccentric anomaly E [rad].

    Scalars or broadcastable numpy arrays; valid for 0 <= e < 1. E is returned on the same
    revolution as M (E - M is 2 pi-periodic and bounded by e).

    Method: reduce M to [-pi, pi] and use the odd symmetry to work on [0, pi]. There
    f(E) = E - e sin E - M is increasing and convex, and the start E0 = min(M + e, pi) has
    f(E0) >= 0, so Newton's iteration decreases monotonically onto the root and cannot diverge at
    any eccentricity below 1.
    """
    M_arr, e_arr = np.broadcast_arrays(np.asarray(M, dtype=float), np.asarray(e, dtype=float))
    if np.any((e_arr < 0.0) | (e_arr >= 1.0)):
        raise ValueError("solve_kepler_elliptic requires 0 <= e < 1")
    scalar = M_arr.ndim == 0
    M_arr = np.atleast_1d(M_arr).astype(float)
    e_arr = np.atleast_1d(e_arr).astype(float)

    M_red = M_arr - 2.0 * np.pi * np.round(M_arr / (2.0 * np.pi))
    sign = np.where(M_red < 0.0, -1.0, 1.0)
    m = np.abs(M_red)
    E = np.minimum(m + e_arr, np.pi)
    for _ in range(200):
        f = E - e_arr * np.sin(E) - m
        if np.max(np.abs(f)) < tol:
            break
        E_new = np.clip(E - f / (1.0 - e_arr * np.cos(E)), 0.0, np.pi)
        if np.array_equal(E_new, E):
            break
        E = E_new
    out = sign * E + (M_arr - M_red)
    return float(out[0]) if scalar else out


def _kepler_scalar(M: float, e: float) -> float:
    """Pure-Python scalar version of ``solve_kepler_elliptic`` for tight ODE right-hand sides."""
    two_pi = 2.0 * math.pi
    m_red = M - two_pi * round(M / two_pi)
    sign = -1.0 if m_red < 0.0 else 1.0
    m = abs(m_red)
    E = min(m + e, math.pi)
    for _ in range(200):
        f = E - e * math.sin(E) - m
        if abs(f) < 1e-15:
            break
        E_new = min(max(E - f / (1.0 - e * math.cos(E)), 0.0), math.pi)
        if E_new == E:
            break
        E = E_new
    return sign * E


def _perifocal_basis(i_deg, om_deg, w_deg):
    """Unit vectors P (toward perihelion) and Q (90 deg ahead, in-plane); shape (..., 3)."""
    ir = np.deg2rad(np.asarray(i_deg, dtype=float))
    omr = np.deg2rad(np.asarray(om_deg, dtype=float))
    wr = np.deg2rad(np.asarray(w_deg, dtype=float))
    co, so = np.cos(omr), np.sin(omr)
    cw, sw = np.cos(wr), np.sin(wr)
    ci, si = np.cos(ir), np.sin(ir)
    P = np.stack([co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si], axis=-1)
    Q = np.stack([-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si], axis=-1)
    return P, Q


def elements_to_cartesian(a, e, i_deg, om_deg, w_deg, M_deg, mu: float = GM_SUN):
    """Keplerian elements -> position [AU] and velocity [AU/yr]; arrays of shape (..., 3)."""
    a, e, i_deg, om_deg, w_deg, M_deg = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (a, e, i_deg, om_deg, w_deg, M_deg))
    )
    E = np.asarray(solve_kepler_elliptic(np.deg2rad(M_deg), e))
    cE, sE = np.cos(E), np.sin(E)
    eta = np.sqrt(1.0 - e * e)
    P, Q = _perifocal_basis(i_deg, om_deg, w_deg)
    x_pf = a * (cE - e)
    y_pf = a * eta * sE
    r_vec = x_pf[..., None] * P + y_pf[..., None] * Q
    speed = np.sqrt(mu / a) / (1.0 - e * cE)  # n a / (1 - e cos E)
    v_vec = (-speed * sE)[..., None] * P + (speed * eta * cE)[..., None] * Q
    return r_vec, v_vec


def cartesian_to_elements(r_vec, v_vec, mu: float = GM_SUN):
    """Position [AU] / velocity [AU/yr] -> (a, e, i_deg, om_deg, w_deg, M_deg) for bound orbits.

    Degenerate conventions: Omega = 0 for an equatorial orbit (omega is then the longitude of
    perihelion) and omega = 0 for a circular orbit (M is then measured from the node).
    """
    r_vec = np.asarray(r_vec, dtype=float)
    v_vec = np.asarray(v_vec, dtype=float)
    scalar = r_vec.ndim == 1
    r_vec = np.atleast_2d(r_vec)
    v_vec = np.atleast_2d(v_vec)

    r = np.linalg.norm(r_vec, axis=-1)
    v2 = np.sum(v_vec * v_vec, axis=-1)
    h_vec = np.cross(r_vec, v_vec)
    h = np.linalg.norm(h_vec, axis=-1)
    rv = np.sum(r_vec * v_vec, axis=-1)
    e_vec = np.cross(v_vec, h_vec) / mu - r_vec / r[:, None]
    e = np.linalg.norm(e_vec, axis=-1)
    a = 1.0 / (2.0 / r - v2 / mu)

    h_hat = h_vec / h[:, None]
    inc = np.arccos(np.clip(h_hat[:, 2], -1.0, 1.0))
    node = np.stack([-h_vec[:, 1], h_vec[:, 0], np.zeros_like(h)], axis=-1)
    node_norm = np.linalg.norm(node, axis=-1)
    equatorial = node_norm < 1e-13 * h
    node_hat = np.where(
        equatorial[:, None], np.array([1.0, 0.0, 0.0]), node / np.where(equatorial, 1.0, node_norm)[:, None]
    )
    om = np.arctan2(node_hat[:, 1], node_hat[:, 0])
    m_hat = np.cross(h_hat, node_hat)  # in-plane, 90 deg ahead of the node

    circular = e < 1e-12
    ref = np.where(circular[:, None], node_hat, e_vec)
    w = np.where(
        circular, 0.0, np.arctan2(np.sum(ref * m_hat, axis=-1), np.sum(ref * node_hat, axis=-1))
    )
    # Eccentric anomaly from e cos E = 1 - r/a and e sin E = r.v / sqrt(mu a).
    ecosE = 1.0 - r / a
    esinE = rv / np.sqrt(mu * np.abs(a))
    E = np.where(
        circular,
        np.arctan2(np.sum(r_vec * m_hat, axis=-1), np.sum(r_vec * node_hat, axis=-1)),
        np.arctan2(esinE, ecosE),
    )
    M = E - esinE

    out = (
        a,
        e,
        np.rad2deg(inc),
        np.rad2deg(om) % 360.0,
        np.rad2deg(w) % 360.0,
        np.rad2deg(M) % 360.0,
    )
    if scalar:
        return tuple(float(x[0]) for x in out)
    return out


# --------------------------------------------------------------------------------------------
# Giant-planet quadrupole
# --------------------------------------------------------------------------------------------


def analytical_j2_precession(a, e, i_deg, j2_au2: float = GIANT_PLANET_J2_AU2, mu: float = GM_SUN):
    """First-order secular J2 rates (dOmega/dt, domega/dt, dvarpi/dt) in rad/yr.

    With n = sqrt(mu/a^3) and p = a (1 - e^2):
        dOmega/dt = -(3/2) n C cos(i) / p^2
        domega/dt = +(3/4) n C (5 cos^2 i - 1) / p^2
        dvarpi/dt = dOmega/dt + domega/dt
    """
    a = np.asarray(a, dtype=float)
    e = np.asarray(e, dtype=float)
    ci = np.cos(np.deg2rad(np.asarray(i_deg, dtype=float)))
    n = np.sqrt(mu / a ** 3)
    p = a * (1.0 - e * e)
    d_om = -1.5 * n * j2_au2 * ci / p ** 2
    d_w = 0.75 * n * j2_au2 * (5.0 * ci * ci - 1.0) / p ** 2
    d_varpi = d_om + d_w
    if d_om.ndim == 0:
        return float(d_om), float(d_w), float(d_varpi)
    return d_om, d_w, d_varpi


def giant_planet_barycenter_offset(epoch_jd: float):
    """Position [AU] and velocity [AU/yr] of the Sun + giant-planet barycenter relative to the Sun."""
    T = (epoch_jd - J2000_JD) / 36525.0
    R = np.zeros(3)
    V = np.zeros(3)
    for name, (el0, rate) in _STANDISH_ELEMENTS.items():
        a, e, inc, L, lon_peri, node = (x0 + x1 * T for x0, x1 in zip(el0, rate))
        frac = GIANT_PLANET_MASS_FRACTION[name]
        r_p, v_p = elements_to_cartesian(
            a, e, inc, node, lon_peri - node, L - lon_peri, mu=GM_SUN * (1.0 + frac)
        )
        R += frac * r_p
        V += frac * v_p
    scale = 1.0 + GIANT_PLANET_TOTAL_MASS_FRACTION
    return R / scale, V / scale


def to_barycentric(etno: TNOObject) -> TNOObject:
    """Re-reduce heliocentric osculating elements to the Sun + giant-planet barycenter.

    Heliocentric osculating a and e of distant objects oscillate by several per cent with the
    Sun's reflex motion (dominated by Jupiter); barycentric elements are the near-constant ones
    that secular theory needs. Planet positions come from Standish's approximate elements, which
    is ample: only the Sun's ~0.005 AU / ~0.003 AU/yr reflex offset matters.
    """
    r_h, v_h = elements_to_cartesian(etno.a, etno.e, etno.i, etno.om, etno.w, etno.ma, mu=GM_SUN)
    R_b, V_b = giant_planet_barycenter_offset(etno.epoch_jd)
    a, e, inc, om, w, ma = cartesian_to_elements(r_h - R_b, v_h - V_b, mu=GM_BARYCENTRIC)
    if not (a > 0.0 and e < 1.0):
        raise ValueError(f"{etno.pdes}: barycentric orbit is unbound (a={a:.4g}, e={e:.6g})")
    return replace(etno, a=a, e=e, i=inc, om=om, w=w, ma=ma, q=a * (1.0 - e), ad=a * (1.0 + e))


def _in_frame(etno: TNOObject, frame: str) -> tuple[TNOObject, float]:
    if frame == "barycentric":
        return to_barycentric(etno), GM_BARYCENTRIC
    if frame == "heliocentric":
        return etno, GM_SUN
    raise ValueError("frame must be 'barycentric' or 'heliocentric'")


# --------------------------------------------------------------------------------------------
# Direct Cartesian N-body cross-check
# --------------------------------------------------------------------------------------------


@dataclass
class NBodyResult:
    """Heliocentric Cartesian trajectory of a massless particle."""

    t_yr: np.ndarray
    r: np.ndarray            # (n, 3) AU
    v: np.ndarray            # (n, 3) AU/yr
    energy: np.ndarray       # v^2/2 - mu/r + Phi_J2; conserved when Planet Nine is absent
    h_vec: np.ndarray        # (n, 3) specific angular momentum; h_z conserved when P9 is absent
    a: np.ndarray
    e: np.ndarray
    i: np.ndarray
    om: np.ndarray
    w: np.ndarray
    M: np.ndarray
    n_rhs: int
    success: bool

    @property
    def varpi(self) -> np.ndarray:
        return (self.om + self.w) % 360.0

    @property
    def q(self) -> np.ndarray:
        return self.a * (1.0 - self.e)


def integrate_cartesian_nbody(
    r0: Sequence[float],
    v0: Sequence[float],
    duration_yr: float,
    *,
    mu: float = GM_SUN,
    j2_au2: float = 0.0,
    p9: Planet9Params | None = None,
    p9_mean_anomaly_deg: float = 0.0,
    n_out: int = 201,
    rtol: float = 1e-12,
    atol: float = 1e-12,
) -> NBodyResult:
    """Integrate one massless particle in heliocentric Cartesian coordinates (DOP853).

    Acceleration:
        -mu r/r^3                                      Sun
        -grad Phi_J2                                   giant-planet quadrupole (axis = ecliptic pole)
        -mu_9 (r - r_9)/|r - r_9|^3                    Planet Nine, direct
        -mu_9 r_9/|r_9|^3                              Planet Nine, indirect (non-inertial origin)
    Planet Nine follows its exact two-body ellipse about the Sun with GM = mu + mu_9.
    """
    c_j2 = float(j2_au2)
    if p9 is not None:
        mu9 = p9.gm
        P9, Q9 = _perifocal_basis(p9.i, p9.om, p9.w)
        ax, ay, az = (p9.a * P9).tolist()
        eta9 = math.sqrt(1.0 - p9.e ** 2)
        bx, by, bz = (p9.a * eta9 * Q9).tolist()
        e9 = p9.e
        n9 = math.sqrt((mu + mu9) / p9.a ** 3)
        M9_0 = math.radians(p9_mean_anomaly_deg)
    else:
        mu9 = 0.0

    def rhs(t, y):
        x, yy, z, vx, vy, vz = y
        r2 = x * x + yy * yy + z * z
        r = math.sqrt(r2)
        k = -mu / (r2 * r)
        acx, acy, acz = k * x, k * yy, k * z
        if c_j2:
            zz = z * z / r2
            f = -1.5 * mu * c_j2 / (r2 * r2 * r)
            acx += f * x * (1.0 - 5.0 * zz)
            acy += f * yy * (1.0 - 5.0 * zz)
            acz += f * z * (3.0 - 5.0 * zz)
        if mu9:
            E9 = _kepler_scalar(M9_0 + n9 * t, e9)
            c, s = math.cos(E9) - e9, math.sin(E9)
            px, py, pz = ax * c + bx * s, ay * c + by * s, az * c + bz * s
            dx, dy, dz = x - px, yy - py, z - pz
            d2 = dx * dx + dy * dy + dz * dz
            kd = -mu9 / (d2 * math.sqrt(d2))
            p2 = px * px + py * py + pz * pz
            ki = -mu9 / (p2 * math.sqrt(p2))
            acx += kd * dx + ki * px
            acy += kd * dy + ki * py
            acz += kd * dz + ki * pz
        return (vx, vy, vz, acx, acy, acz)

    t_eval = np.linspace(0.0, float(duration_yr), int(n_out))
    y0 = np.concatenate([np.asarray(r0, dtype=float), np.asarray(v0, dtype=float)])
    sol = solve_ivp(rhs, (0.0, float(duration_yr)), y0, method="DOP853", t_eval=t_eval, rtol=rtol, atol=atol)
    r = sol.y[:3].T
    v = sol.y[3:].T
    rn = np.linalg.norm(r, axis=1)
    energy = 0.5 * np.sum(v * v, axis=1) - mu / rn
    if c_j2:
        energy = energy + mu * c_j2 * (3.0 * r[:, 2] ** 2 / rn ** 2 - 1.0) / (2.0 * rn ** 3)
    a, e, inc, om, w, M = cartesian_to_elements(r, v, mu=mu)
    return NBodyResult(
        t_yr=sol.t, r=r, v=v, energy=energy, h_vec=np.cross(r, v),
        a=a, e=e, i=inc, om=om, w=w, M=M, n_rhs=int(sol.nfev), success=bool(sol.success),
    )


# --------------------------------------------------------------------------------------------
# Secular (double-averaged) integrator
# --------------------------------------------------------------------------------------------


def _vectors_from_elements(e, i_deg, om_deg, w_deg) -> np.ndarray:
    """State y = (e_vec, j_vec) with j = sqrt(1 - e^2) h_hat."""
    P, Q = _perifocal_basis(i_deg, om_deg, w_deg)
    return np.concatenate([e * P, math.sqrt(1.0 - e * e) * np.cross(P, Q)])


def _cross3(u, v) -> np.ndarray:
    """Cross product of two 3-vectors (np.cross has large per-call overhead in tight ODE loops)."""
    return np.array([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]])


def _elements_from_vectors(e_vec: np.ndarray, j_vec: np.ndarray):
    """(e, i, Omega, omega) in degrees from arrays of shape (n, 3)."""
    e = np.linalg.norm(e_vec, axis=-1)
    j_hat = j_vec / np.linalg.norm(j_vec, axis=-1, keepdims=True)
    inc = np.arccos(np.clip(j_hat[:, 2], -1.0, 1.0))
    om = np.arctan2(j_hat[:, 0], -j_hat[:, 1])
    node = np.stack([np.cos(om), np.sin(om), np.zeros_like(om)], axis=-1)
    m_hat = np.cross(j_hat, node)
    w = np.arctan2(np.sum(e_vec * m_hat, axis=-1), np.sum(e_vec * node, axis=-1))
    return e, np.rad2deg(inc), np.rad2deg(om) % 360.0, np.rad2deg(w) % 360.0


class _SecularModel:
    """Orbit-averaged equations of motion for one test particle of fixed semi-major axis."""

    def __init__(
        self,
        a: float,
        mu: float,
        p9: Planet9Params | None,
        j2_au2: float,
        softening_au: float,
        n_orbit: int,
        n_ring: int,
    ) -> None:
        self.a = float(a)
        self.mu = float(mu)
        self.n = math.sqrt(mu / a ** 3)
        self.L = math.sqrt(mu * a)
        self.c_j2 = float(j2_au2)
        self.b2 = float(softening_au) ** 2
        E = 2.0 * np.pi * (np.arange(n_orbit) + 0.5) / n_orbit
        self.cosE, self.sinE = np.cos(E), np.sin(E)
        self.n_orbit = n_orbit
        if p9 is not None and p9.m_earth > 0.0:
            self.mu9 = p9.gm
            E9 = 2.0 * np.pi * np.arange(n_ring) / n_ring
            P9, Q9 = _perifocal_basis(p9.i, p9.om, p9.w)
            self.ring = p9.a * (
                (np.cos(E9) - p9.e)[:, None] * P9 + (math.sqrt(1.0 - p9.e ** 2) * np.sin(E9))[:, None] * Q9
            )
            self.ring_w = (1.0 - p9.e * np.cos(E9)) / n_ring  # dM = (1 - e cos E) dE
            self.ring_r2 = np.sum(self.ring * self.ring, axis=1)
            self.ring_wr = self.ring_w[:, None] * self.ring
        else:
            self.mu9 = 0.0

    def _frame(self, y: np.ndarray):
        e_vec, j_vec = y[:3], y[3:]
        e = math.sqrt(e_vec @ e_vec)
        eta = math.sqrt(j_vec @ j_vec)
        j_hat = j_vec / eta
        if e > 1e-14:
            e_hat = e_vec / e
        else:  # any in-plane direction; the orbit is a circle
            trial = np.array([1.0, 0.0, 0.0]) if abs(j_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            e_hat = _cross3(j_hat, trial)
            e_hat /= math.sqrt(e_hat @ e_hat)
        return e_vec, j_vec, e, eta, j_hat, e_hat, _cross3(j_hat, e_hat)

    def _pair_kernel(self, r: np.ndarray) -> np.ndarray:
        """Softened squared separations between orbit nodes (rows) and ring nodes (columns)."""
        return np.sum(r * r, axis=1)[:, None] + self.ring_r2[None, :] - 2.0 * (r @ self.ring.T) + self.b2

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        e_vec, j_vec, e, eta, j_hat, e_hat, q_hat = self._frame(y)
        de = np.zeros(3)
        dj = np.zeros(3)

        if self.c_j2:
            # Exact orbit average of the J2 potential, symmetry axis z:
            #   H = (mu C / 4 a^3) [ eta^-3 - 3 (j.z)^2 eta^-5 ]
            jz = j_vec[2]
            cos_i = jz / eta
            pref = 0.75 * self.n * self.c_j2 / (self.a ** 2 * eta ** 5)
            z = (0.0, 0.0, 1.0)
            dj += 2.0 * pref * jz * _cross3(j_vec, z)
            de += pref * ((1.0 - 5.0 * cos_i ** 2) * _cross3(e_vec, j_vec) + 2.0 * jz * _cross3(e_vec, z))

        if self.mu9:
            a = self.a
            x = a * (self.cosE - e)
            yv = (a * eta) * self.sinE
            r = x[:, None] * e_hat + yv[:, None] * q_hat
            d2 = self._pair_kernel(r)
            k = 1.0 / (d2 * np.sqrt(d2))
            # Ring-averaged softened acceleration at orbit node i: F_i = -mu9 (r_i S0_i - S1_i).
            S0 = k @ self.ring_w
            S1 = k @ self.ring_wr
            w_m = (1.0 - e * self.cosE) / self.n_orbit
            F_mean = -self.mu9 * ((w_m * S0) @ r - w_m @ S1)
            # <r x F> = mu9 <r x S1>, with r = x e_hat + y q_hat.
            torque = self.mu9 * (_cross3(e_hat, (w_m * x) @ S1) + _cross3(q_hat, (w_m * yv) @ S1))
            dj += torque / self.L
            # <v x (r x F)> = mu9 < r (v.S1) - S1 (v.r) >; the 1/(1 - e cos E) in v cancels dM/dE.
            c1 = (-self.n * a / self.n_orbit) * self.sinE
            c2 = (self.n * a * eta / self.n_orbit) * self.cosE
            v_dot_s1 = c1 * (S1 @ e_hat) + c2 * (S1 @ q_hat)
            v_dot_r = c1 * x + c2 * yv
            v_cross_torque = self.mu9 * (v_dot_s1 @ r - v_dot_r @ S1)
            # de/dt = <F x h + v x (r x F)> / mu
            de += (_cross3(F_mean, self.L * j_vec) + v_cross_torque) / self.mu
        return np.concatenate([de, dj])

    def energy(self, y: np.ndarray) -> tuple[float, float]:
        """Averaged perturbing potential per unit mass, split as (J2, Planet Nine)."""
        _, j_vec, e, eta, _, e_hat, q_hat = self._frame(y)
        h_j2 = 0.0
        if self.c_j2:
            h_j2 = self.mu * self.c_j2 / (4.0 * self.a ** 3) * (eta ** -3 - 3.0 * j_vec[2] ** 2 * eta ** -5)
        h_p9 = 0.0
        if self.mu9:
            r = self.a * ((self.cosE - e)[:, None] * e_hat + (eta * self.sinE)[:, None] * q_hat)
            w_m = (1.0 - e * self.cosE) / self.n_orbit
            h_p9 = -self.mu9 * float(w_m @ ((1.0 / np.sqrt(self._pair_kernel(r))) @ self.ring_w))
        return h_j2, h_p9


@dataclass
class SecularIntegrationResult:
    """Time series and apsidal classification of one eTNO under J2 + Planet Nine."""

    name: str
    t_myr: np.ndarray
    a: np.ndarray
    e: np.ndarray
    i: np.ndarray
    om: np.ndarray
    w: np.ndarray
    varpi: np.ndarray
    q: np.ndarray
    delta_varpi: np.ndarray            # wrap_180(varpi - varpi_9) [deg]
    classification: str
    resolved: bool                     # at least one full apsidal cycle observed
    libration_center_deg: float | None
    libration_amplitude_deg: float | None
    delta_varpi_span_deg: float        # extent of the unwrapped delta_varpi excursion
    energy_t_myr: np.ndarray           # epochs at which the averaged Hamiltonian was audited
    energy_j2: np.ndarray
    energy_p9: np.ndarray
    energy_rel_drift: float            # max |dH| / |H(0)|
    energy_drift_over_exchange: float  # max |dH| / (energy swapped between the J2 and P9 terms)
    constraint_error: float            # max of |e.j| and |e^2 + j^2 - 1|
    terminated_early: bool             # stopped at the first q < q_crit crossing
    metadata: dict[str, object] = field(default_factory=dict)

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "classification": self.classification,
            "resolved": self.resolved,
            "duration_myr": float(self.t_myr[-1]),
            "delta_varpi_initial_deg": float(self.delta_varpi[0]),
            "delta_varpi_span_deg": float(self.delta_varpi_span_deg),
            "libration_center_deg": self.libration_center_deg,
            "libration_amplitude_deg": self.libration_amplitude_deg,
            "a_au": float(self.a[0]),
            "e_min": float(np.min(self.e)),
            "e_max": float(np.max(self.e)),
            "q_min_au": float(np.min(self.q)),
            "q_max_au": float(np.max(self.q)),
            "i_min_deg": float(np.min(self.i)),
            "i_max_deg": float(np.max(self.i)),
            "energy_rel_drift": float(self.energy_rel_drift),
            "energy_drift_over_exchange": float(self.energy_drift_over_exchange),
            "constraint_error": float(self.constraint_error),
            "terminated_early": self.terminated_early,
            "terminated_at_myr": float(self.t_myr[-1]) if self.terminated_early else None,
            **self.metadata,
        }

    def to_dict(self, max_points: int | None = 400) -> dict[str, object]:
        """JSON-serialisable summary plus (optionally decimated) time series."""
        step = 1 if not max_points else max(1, int(math.ceil(len(self.t_myr) / max_points)))
        series = {
            key: np.asarray(getattr(self, key))[::step].tolist()
            for key in ("t_myr", "a", "e", "i", "om", "w", "varpi", "q", "delta_varpi")
        }
        return {**self.summary(), "series": series}


def classify_apsidal_behavior(
    delta_varpi_deg: np.ndarray,
    q_au: np.ndarray,
    e: np.ndarray,
    q_crit_au: float = NEPTUNE_CROSSING_Q_AU,
) -> dict[str, object]:
    """Classify a delta_varpi = varpi - varpi_9 time series.

    unstable_scattered         any sample with q < q_crit or e >= 1
    circulation                unwrapped delta_varpi spans >= 360 deg
    (anti-)aligned_libration   bounded, and at least one full oscillation was seen (>= 3 crossings
                               of the mid-range); centre nearer 180 deg -> anti-aligned
    unresolved_short_baseline  bounded so far, but less than one oscillation was covered
    """
    dv = np.asarray(delta_varpi_deg, dtype=float)
    unwrapped = np.rad2deg(np.unwrap(np.deg2rad(dv)))
    lo, hi = float(np.min(unwrapped)), float(np.max(unwrapped))
    span = hi - lo
    out: dict[str, object] = {
        "delta_varpi_span_deg": span,
        "libration_center_deg": None,
        "libration_amplitude_deg": None,
        "resolved": False,
    }
    if np.any(np.asarray(q_au) < q_crit_au) or np.any(np.asarray(e) >= 1.0):
        out.update(classification=CLASS_UNSTABLE, resolved=True)
        return out
    if span >= 360.0:
        out.update(classification=CLASS_CIRCULATION, resolved=True)
        return out
    mid = 0.5 * (lo + hi)
    side = np.sign(unwrapped - mid)
    side = side[side != 0.0]
    crossings = int(np.sum(side[1:] != side[:-1]))
    if crossings < 3:
        out.update(classification=CLASS_UNRESOLVED)
        return out
    center = float(wrap_180(mid))
    out.update(
        classification=CLASS_ANTI_ALIGNED if abs(center) > 90.0 else CLASS_ALIGNED,
        resolved=True,
        libration_center_deg=center,
        libration_amplitude_deg=0.5 * span,
    )
    return out


def integrate_etno_under_p9(
    etno: TNOObject,
    p9: Planet9Params,
    duration_myr: float = 5.0,
    *,
    n_out: int = 501,
    n_energy: int = 41,
    frame: str = "barycentric",
    j2_au2: float = GIANT_PLANET_J2_AU2,
    softening_au: float | None = None,
    softening_hill_radii: float = 3.0,
    nodes_per_softening: float = 2.0,
    n_orbit: int | None = None,
    n_ring: int | None = None,
    q_crit_au: float = NEPTUNE_CROSSING_Q_AU,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> SecularIntegrationResult:
    """Secular evolution of one eTNO under Sun + giant-planet J2 + Planet Nine (see module docstring).

    The default 5 Myr horizon is far shorter than an apsidal cycle under either perturber
    (hundreds of Myr to Gyr), so the default call almost always returns
    ``unresolved_short_baseline``. Pass ``duration_myr`` of order 1000-4000 to classify.

    softening_au
        Plummer softening of the eTNO-Planet Nine pair kernel; default
        ``softening_hill_radii`` x Planet Nine's Hill radius at its semi-major axis.
    n_orbit, n_ring
        Quadrature nodes on the eTNO orbit / Planet Nine orbit. By default neighbouring nodes are
        at most ``softening / nodes_per_softening`` apart. The trapezoid error of the softened
        kernel falls as exp(-2 pi * nodes_per_softening); 2 gives ~1e-6 relative energy error over
        Gyr. Counts are clipped to [64, 1024]; ``metadata['quadrature_resolved']`` reports
        whether the clip was hit.
    """
    obj, mu = _in_frame(etno, frame)
    if not (0.0 <= obj.e < 1.0 and obj.a > 0.0):
        raise ValueError(f"{etno.pdes}: integrate_etno_under_p9 needs a bound orbit")
    b = float(softening_au) if softening_au is not None else softening_hill_radii * p9.hill_radius_au
    if p9.m_earth > 0.0 and b > 0.0:
        want_orbit = int(math.ceil(nodes_per_softening * 2.0 * math.pi * obj.a / b))
        want_ring = int(math.ceil(nodes_per_softening * 2.0 * math.pi * p9.a / b))
    else:  # no Planet Nine term to integrate, or an unsoftened kernel with user-chosen nodes
        want_orbit = want_ring = 64
    n_orbit_eff = int(n_orbit) if n_orbit is not None else min(max(want_orbit, 64), 1024)
    n_ring_eff = int(n_ring) if n_ring is not None else min(max(want_ring, 64), 1024)

    model = _SecularModel(obj.a, mu, p9, j2_au2, b, n_orbit_eff, n_ring_eff)
    y0 = _vectors_from_elements(obj.e, obj.i, obj.om, obj.w)
    year_per_myr = 1.0e6

    def rhs(t, y):
        return year_per_myr * model.rhs(t, y)

    def neptune_crossing(t, y):
        return obj.a * (1.0 - math.sqrt(y[0] ** 2 + y[1] ** 2 + y[2] ** 2)) - q_crit_au

    neptune_crossing.terminal = True
    neptune_crossing.direction = -1.0

    t_eval = np.linspace(0.0, float(duration_myr), int(n_out))
    if obj.q <= q_crit_au:
        t_out, y_out, early = t_eval[:1], y0[:, None], True
    else:
        sol = solve_ivp(
            rhs, (0.0, float(duration_myr)), y0, method="DOP853", t_eval=t_eval,
            rtol=rtol, atol=atol, events=neptune_crossing,
        )
        if not sol.success:
            raise RuntimeError(f"secular integration failed for {etno.pdes}: {sol.message}")
        early = sol.status == 1
        t_out, y_out = sol.t, sol.y
        if early:  # append the state at the crossing so q < q_crit is visible in the series
            t_out = np.append(t_out, sol.t_events[0][0])
            y_out = np.concatenate([y_out, sol.y_events[0][0][:, None]], axis=1)

    e_vec, j_vec = y_out[:3].T, y_out[3:].T
    e, inc, om, w = _elements_from_vectors(e_vec, j_vec)
    a_series = np.full_like(e, obj.a)
    q = a_series * (1.0 - e)
    if early:
        q[-1] = min(q[-1], q_crit_au * (1.0 - 1e-12))
    varpi = (om + w) % 360.0
    delta_varpi = wrap_180(varpi - p9.varpi)

    # The conserved averaged Hamiltonian costs one full double quadrature per evaluation, so it is
    # audited on at most ``n_energy`` evenly spaced outputs (always including first and last).
    k_energy = np.unique(np.linspace(0, y_out.shape[1] - 1, min(int(n_energy), y_out.shape[1])).round().astype(int))
    energies = np.array([model.energy(y_out[:, k]) for k in k_energy])
    total = energies.sum(axis=1)
    drift = float(np.max(np.abs(total - total[0])))
    exchange = max(float(np.ptp(energies[:, 0])), float(np.ptp(energies[:, 1])))
    constraint = float(
        max(
            np.max(np.abs(np.sum(e_vec * j_vec, axis=1))),
            np.max(np.abs(np.sum(e_vec * e_vec, axis=1) + np.sum(j_vec * j_vec, axis=1) - 1.0)),
        )
    )
    cls = classify_apsidal_behavior(delta_varpi, q, e, q_crit_au=q_crit_au)
    return SecularIntegrationResult(
        name=etno.full_name or etno.pdes,
        t_myr=t_out, a=a_series, e=e, i=inc, om=om, w=w, varpi=varpi, q=q, delta_varpi=delta_varpi,
        classification=str(cls["classification"]),
        resolved=bool(cls["resolved"]),
        libration_center_deg=cls["libration_center_deg"],  # type: ignore[arg-type]
        libration_amplitude_deg=cls["libration_amplitude_deg"],  # type: ignore[arg-type]
        delta_varpi_span_deg=float(cls["delta_varpi_span_deg"]),  # type: ignore[arg-type]
        energy_t_myr=t_out[k_energy],
        energy_j2=energies[:, 0],
        energy_p9=energies[:, 1],
        energy_rel_drift=drift / abs(total[0]) if total[0] != 0.0 else 0.0,
        energy_drift_over_exchange=drift / exchange if exchange > 0.0 else 0.0,
        constraint_error=constraint,
        terminated_early=bool(early),
        metadata={
            "pdes": etno.pdes,
            "method": "first-order secular: exact J2 average + softened Gauss-wire double average of Planet Nine",
            "frame": frame,
            "softening_au": b,
            "n_orbit": n_orbit_eff,
            "n_ring": n_ring_eff,
            "quadrature_resolved": bool(n_orbit_eff >= want_orbit and n_ring_eff >= want_ring),
            "semi_major_axis_conserved_by_construction": True,
            "empirical_status": EMPIRICAL_STATUS,
        },
    )


# --------------------------------------------------------------------------------------------
# Orbit-to-orbit minimum distance
# --------------------------------------------------------------------------------------------


def _ellipse_coefficients(a, e, i_deg, om_deg, w_deg):
    """r(E) = A cos E + B sin E + C for arrays of orbits; each of shape (n, 3)."""
    a = np.atleast_1d(np.asarray(a, dtype=float))
    e = np.atleast_1d(np.asarray(e, dtype=float))
    P, Q = _perifocal_basis(np.atleast_1d(i_deg), np.atleast_1d(om_deg), np.atleast_1d(w_deg))
    A = a[:, None] * P
    return A, (a * np.sqrt(1.0 - e * e))[:, None] * Q, -e[:, None] * A


def orbit_moid(
    etno: TNOObject, a9, e9, i9_deg, om9_deg, w9_deg, n_grid: int = 64, n_zoom: int = 6
) -> tuple[np.ndarray, np.ndarray]:
    """Minimum orbit intersection distance between one orbit and an array of Planet Nine orbits.

    Coarse n_grid x n_grid search in the two eccentric anomalies, then nested 7 x 7 zooms around
    the two best well-separated coarse minima (the MOID generically has one local minimum near
    each mutual node). Returns (moid_au, r9_au): the distance and Planet Nine's heliocentric
    distance at the closest point.
    """
    A1, B1, C1 = (x[0] for x in _ellipse_coefficients(etno.a, etno.e, etno.i, etno.om, etno.w))
    A9, B9, C9 = _ellipse_coefficients(a9, e9, i9_deg, om9_deg, w9_deg)
    n_s = A9.shape[0]
    grid = 2.0 * np.pi * np.arange(n_grid) / n_grid
    r1 = np.cos(grid)[:, None] * A1 + np.sin(grid)[:, None] * B1 + C1          # (n, 3)
    r1_sq = np.sum(r1 * r1, axis=1)

    def dist2(E1, E9, sl):
        p1 = np.cos(E1)[..., None] * A1 + np.sin(E1)[..., None] * B1 + C1
        p9 = np.cos(E9)[..., None] * A9[sl, None, :] + np.sin(E9)[..., None] * B9[sl, None, :] + C9[sl, None, :]
        return np.sum((p1 - p9) ** 2, axis=-1), np.linalg.norm(p9, axis=-1)

    moid = np.empty(n_s)
    r9_at = np.empty(n_s)
    offsets = np.linspace(-1.0, 1.0, 7)
    o1, o9 = (x.ravel() for x in np.meshgrid(offsets, offsets, indexing="ij"))
    idx = np.arange(n_grid)
    chunk = 256
    for start in range(0, n_s, chunk):
        sl = slice(start, min(start + chunk, n_s))
        m = sl.stop - sl.start
        r9 = (
            np.cos(grid)[None, :, None] * A9[sl, None, :]
            + np.sin(grid)[None, :, None] * B9[sl, None, :]
            + C9[sl, None, :]
        )                                                                        # (m, n, 3)
        d2 = r1_sq[None, :, None] + np.sum(r9 * r9, axis=2)[:, None, :] - 2.0 * np.einsum("ic,sjc->sij", r1, r9)
        best_d2 = np.full(m, np.inf)
        best_r9 = np.zeros(m)
        rows = np.arange(m)
        for _ in range(2):
            flat = np.argmin(d2.reshape(m, -1), axis=1)
            i1, i9 = np.unravel_index(flat, (n_grid, n_grid))
            E1c, E9c = grid[i1], grid[i9]
            half = 2.0 * np.pi / n_grid
            for _zoom in range(n_zoom):
                dd, rr = dist2(E1c[:, None] + half * o1[None, :], E9c[:, None] + half * o9[None, :], sl)
                k = np.argmin(dd, axis=1)
                E1c = E1c + half * o1[k]
                E9c = E9c + half * o9[k]
                half /= 3.0
                d_here, r_here = dd[rows, k], rr[rows, k]
            better = d_here < best_d2
            best_d2 = np.where(better, d_here, best_d2)
            best_r9 = np.where(better, r_here, best_r9)
            # Mask a +-4 cell neighbourhood of this minimum and look for the other one.
            near1 = np.abs((idx[None, :] - i1[:, None] + n_grid // 2) % n_grid - n_grid // 2) <= 4
            near9 = np.abs((idx[None, :] - i9[:, None] + n_grid // 2) % n_grid - n_grid // 2) <= 4
            d2 = np.where(near1[:, :, None] & near9[:, None, :], np.inf, d2)
        moid[sl] = np.sqrt(np.maximum(best_d2, 0.0))
        r9_at[sl] = best_r9
    return moid, r9_at


# --------------------------------------------------------------------------------------------
# Posterior inference
# --------------------------------------------------------------------------------------------

# Box prior motivated by the Brown & Batygin (2021) posterior ranges and the
# Brown, Holman & Batygin (2024) reference population. Uniform in every listed coordinate.
P9_PRIOR_BOUNDS: dict[str, tuple[float, float]] = {
    "m_earth": (3.0, 10.0),
    "a": (250.0, 650.0),
    "e": (0.10, 0.55),
    "i": (5.0, 30.0),
    "om": (0.0, 360.0),
    "w": (0.0, 360.0),
}
_PARAM_NAMES = ("m_earth", "a", "e", "i", "om", "w")
_DERIVED_NAMES = ("varpi", "q", "ad")
_CIRCULAR = ("om", "w", "varpi")


def coupling_ratio(m9_earth, a9, e9, a_k, e_k, j2_au2: float = GIANT_PLANET_J2_AU2):
    """Ratio s = B/A of the Planet Nine and giant-planet secular quadrupole strengths for an eTNO.

    With the orbit-averaged quadrupole Hamiltonians H_J2 = -A (j_hat.z)^2 and H_9 = -B (j_hat.p9)^2,
        A = 3 mu C / (4 a^3 eta^3),     B = 3 G m_9 a^2 eta^2 / (8 a_9^3 eta_9^3),
    so
        s = (m_9/M_sun) a^5 (1-e^2)^(5/2) / ( 2 C a_9^3 (1-e_9^2)^(3/2) ).
    s >> 1: Planet Nine dominates the object's secular evolution; s << 1: the giant planets do.
    The (1-e^2)^(5/2) factor is the eccentricity dependence of the coupling.
    """
    m_frac = np.asarray(m9_earth, dtype=float) / M_SUN_OVER_M_EARTH
    a_k = np.asarray(a_k, dtype=float)
    e_k = np.asarray(e_k, dtype=float)
    a9 = np.asarray(a9, dtype=float)
    e9 = np.asarray(e9, dtype=float)
    return m_frac * a_k ** 5 * (1.0 - e_k ** 2) ** 2.5 / (2.0 * j2_au2 * a9 ** 3 * (1.0 - e9 ** 2) ** 1.5)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, probs: Sequence[float]) -> list[float]:
    order = np.argsort(values)
    v = values[order]
    cdf = np.cumsum(weights[order])
    cdf = (cdf - 0.5 * weights[order]) / cdf[-1]
    return [float(np.interp(p, cdf, v)) for p in probs]


def _circular_quantile(angles_deg: np.ndarray, weights: np.ndarray, probs: Sequence[float]) -> dict[str, float]:
    """Quantiles of an angle about its weighted circular mean (avoids the 0/360 seam)."""
    rad = np.deg2rad(angles_deg)
    c, s = float(np.sum(weights * np.cos(rad))), float(np.sum(weights * np.sin(rad)))
    mean = math.degrees(math.atan2(s, c))
    r_bar = min(1.0, math.hypot(c, s) / float(np.sum(weights)))
    dev = wrap_180(angles_deg - mean)
    qs = _weighted_quantile(dev, weights, probs)
    out = {f"p{int(round(100 * p))}": (mean + q) % 360.0 for p, q in zip(probs, qs)}
    out["circular_mean"] = mean % 360.0
    out["resultant_length"] = r_bar
    out["minus"] = qs[1] - qs[0]
    out["plus"] = qs[2] - qs[1]
    return out


def find_landmarks(etnos: Sequence[TNOObject]) -> dict[str, TNOObject]:
    """Map landmark label -> catalog object for the landmark sednoids present in ``etnos``."""
    found: dict[str, TNOObject] = {}
    for label, pdes, needles in LANDMARK_SEDNOIDS:
        for obj in etnos:
            if obj.pdes == pdes or any(n in obj.full_name for n in needles):
                found[label] = obj
                break
    return found


@dataclass
class P9PosteriorResult:
    """Importance-sampled Planet Nine posterior (prior draws reweighted by the likelihood)."""

    samples: dict[str, np.ndarray]             # m_earth, a, e, i, om, w, varpi, q, ad
    log_likelihood: np.ndarray
    log_likelihood_terms: dict[str, np.ndarray]
    weights: np.ndarray                        # normalised, sum = 1
    ess: float
    quantiles: dict[str, dict[str, float]]
    map_params: Planet9Params
    map_log_likelihood: float
    libration_audit: list[dict[str, object]]
    metadata: dict[str, object]

    def __getitem__(self, key: str):
        return getattr(self, key)

    def params_at(self, index: int) -> Planet9Params:
        return Planet9Params(*(float(self.samples[name][index]) for name in _PARAM_NAMES))

    def resample(self, n: int, seed: int = 0) -> list[Planet9Params]:
        """Draw ``n`` equally weighted Planet Nine orbits from the weighted sample."""
        rng = np.random.default_rng(seed)
        return [self.params_at(int(k)) for k in rng.choice(len(self.weights), size=n, p=self.weights)]

    def to_summary_dict(self, include_samples: bool = False) -> dict[str, object]:
        out: dict[str, object] = {
            "metadata": self.metadata,
            "n_samples": int(len(self.weights)),
            "ess": float(self.ess),
            "quantiles": self.quantiles,
            "map": {**self.map_params.to_dict(), "log_likelihood": float(self.map_log_likelihood)},
            "libration_audit": self.libration_audit,
        }
        if include_samples:
            out["samples"] = {k: v.tolist() for k, v in self.samples.items()}
            out["weights"] = self.weights.tolist()
            out["log_likelihood"] = self.log_likelihood.tolist()
        return out


def infer_p9_posterior(
    etnos: list[TNOObject],
    n_samples: int = 4000,
    seed: int = 42,
    *,
    frame: str = "barycentric",
    kappa_apsidal: float = 2.0,
    kappa_pole: float = 20.0,
    belt_outer_au: float = 150.0,
    belt_width_au: float = 20.0,
    hill_clearance: float = 2.0 * math.sqrt(3.0),
    hill_clearance_width: float = 1.0,
    run_audit: bool = True,
    audit_duration_myr: float = 4000.0,
) -> P9PosteriorResult:
    """Importance-sample a Planet Nine posterior from the observed detached eTNOs.

    Empirical status: simulation / model-dependent inference. The likelihood is a transparent
    phenomenological stand-in for the simulated-population likelihood of Brown & Batygin (2021);
    it does NOT model survey selection, so any observational bias in the eTNO longitudes is
    attributed to Planet Nine.

    Prior
        Uniform box ``P9_PRIOR_BOUNDS`` (note: uniform in i, not in cos i).

    Log-likelihood for candidate theta = (m_9, a_9, e_9, i_9, Omega_9, omega_9) and eTNOs k:

        ln L = sum_k ln VM(varpi_k | varpi_9 + 180 deg, kappa_k)           (1) apsidal
             + sum_k ln Fisher(h_hat_k | p_hat_k(theta), kappa_pole)       (2) pole
             + ln sigma((q_9 - belt_outer_au) / belt_width_au)             (3a) belt crossing
             + sum_l ln sigma((MOID_l - c r_H) / (w r_H))                  (3b) landmark encounters

    (1) VM(x | mu, kappa) = exp(kappa cos(x - mu)) / (2 pi I0(kappa)), with a per-object
        concentration kappa_k = kappa_apsidal * g(s_k) * eps(e_9):
          s_k      = coupling_ratio(...)  (Planet Nine vs giant-planet secular quadrupole strength;
                     falls as (1 - e_k^2)^(5/2), i.e. low-q objects are giant-planet dominated),
          g(s)     = s / (1 + s) in [0, 1),
          eps(e_9) = [e_9 / (1 - e_9^2)] / [e_max / (1 - e_max^2)] in (0, 1]: the apsidal
                     (octupole-order) forcing vanishes for a circular Planet Nine.
        Decoupled objects get kappa_k -> 0, i.e. a uniform density that carries no information.
    (2) Fisher(h | p, kappa) = kappa / (4 pi sinh kappa) * exp(kappa h.p). The forced pole p_k is
        the quadrupole Laplace-plane pole of object k: it lies between the ecliptic pole z and
        Planet Nine's pole, tilted from z toward Planet Nine's pole by
          phi_k = (1/2) atan2( s_k sin 2 i_9, 1 + s_k cos 2 i_9 )
        (the principal axis of A z z^T + B p_9 p_9^T), with node Omega_9.
    (3a) Smooth penalty on a Planet Nine perihelion that dips into the dense detached belt.
    (3b) For Sedna, 2012 VP113 and 2023 KQ14 (when present): smooth penalty when the present-epoch
        minimum orbit intersection distance to Planet Nine's orbit is under c = 2 sqrt(3)
        (Gladman 1993) Hill radii, r_H evaluated at Planet Nine's distance at that point. This is
        a present-epoch encounter proxy, not a stability integration; the orbits precess, and
        resonant phase protection is ignored.

    Returns a ``P9PosteriorResult``; ``samples`` are the prior draws, ``weights`` the normalised
    importance weights, ``ess = 1 / sum(w^2)``.
    """
    rng = np.random.default_rng(seed)
    draws = {name: rng.uniform(*P9_PRIOR_BOUNDS[name], size=n_samples) for name in _PARAM_NAMES}
    m9, a9, e9, i9, om9, w9 = (draws[name] for name in _PARAM_NAMES)
    varpi9 = (om9 + w9) % 360.0
    q9 = a9 * (1.0 - e9)

    objs = [_in_frame(o, frame)[0] for o in etnos if 0.0 <= o.e < 1.0 and o.a > 0.0]
    if not objs:
        raise ValueError("infer_p9_posterior needs at least one bound eTNO")
    a_k = np.array([o.a for o in objs])
    e_k = np.array([o.e for o in objs])
    varpi_k = np.array([o.varpi for o in objs])
    poles_k = np.array([o.pole_vector for o in objs])                       # (K, 3)

    # ---- shared coupling ratio, shape (S, K)
    s = coupling_ratio(m9[:, None], a9[:, None], e9[:, None], a_k[None, :], e_k[None, :])
    g = s / (1.0 + s)

    # ---- (1) apsidal anti-alignment
    e_max = P9_PRIOR_BOUNDS["e"][1]
    eps = (e9 / (1.0 - e9 ** 2)) / (e_max / (1.0 - e_max ** 2))
    kappa = kappa_apsidal * g * eps[:, None]
    cos_term = np.cos(np.deg2rad(varpi_k[None, :] - varpi9[:, None] - 180.0))
    ll_apsidal = np.sum(
        kappa * cos_term - (np.log(2.0 * np.pi * special.i0e(kappa)) + kappa), axis=1
    )

    # ---- (2) forced-pole clustering
    i9r = np.deg2rad(i9)[:, None]
    phi = 0.5 * np.arctan2(s * np.sin(2.0 * i9r), 1.0 + s * np.cos(2.0 * i9r))
    om9r = np.deg2rad(om9)[:, None]
    forced = np.stack(
        [np.sin(phi) * np.sin(om9r), -np.sin(phi) * np.cos(om9r), np.cos(phi)], axis=-1
    )                                                                        # (S, K, 3)
    cos_pole = np.sum(forced * poles_k[None, :, :], axis=-1)
    log_norm_fisher = math.log(kappa_pole / (2.0 * math.pi)) - kappa_pole - math.log1p(-math.exp(-2.0 * kappa_pole))
    ll_pole = np.sum(log_norm_fisher + kappa_pole * cos_pole, axis=1)

    # ---- (3a) perihelion must clear the dense detached belt
    ll_belt = -np.logaddexp(0.0, -(q9 - belt_outer_au) / belt_width_au)

    # ---- (3b) present-epoch Hill clearance of the landmark sednoids
    landmarks_all = find_landmarks(objs)
    ll_moid = np.zeros(n_samples)
    hill_factor = (m9 / (3.0 * M_SUN_OVER_M_EARTH)) ** (1.0 / 3.0)
    for label in STABILITY_LANDMARKS:
        if label in landmarks_all:
            moid, r9_at = orbit_moid(landmarks_all[label], a9, e9, i9, om9, w9)
            r_hill = r9_at * hill_factor
            ll_moid += -np.logaddexp(0.0, -(moid - hill_clearance * r_hill) / (hill_clearance_width * r_hill))

    log_like = ll_apsidal + ll_pole + ll_belt + ll_moid
    w = np.exp(log_like - np.max(log_like))
    w /= np.sum(w)
    ess = float(1.0 / np.sum(w * w))

    samples = dict(draws)
    samples["varpi"] = varpi9
    samples["q"] = q9
    samples["ad"] = a9 * (1.0 + e9)

    probs = (0.16, 0.50, 0.84)
    quantiles: dict[str, dict[str, float]] = {}
    for name in _PARAM_NAMES + _DERIVED_NAMES:
        if name in _CIRCULAR:
            quantiles[name] = _circular_quantile(samples[name], w, probs)
        else:
            lo, mid, hi = _weighted_quantile(samples[name], w, probs)
            quantiles[name] = {"p16": lo, "p50": mid, "p84": hi, "minus": mid - lo, "plus": hi - mid}

    k_map = int(np.argmax(log_like))  # flat prior -> the posterior mode among the draws
    map_params = Planet9Params(*(float(draws[name][k_map]) for name in _PARAM_NAMES))

    audit: list[dict[str, object]] = []
    if run_audit:
        originals = find_landmarks(etnos)
        for label, _pdes, _needles in LANDMARK_SEDNOIDS:
            if label not in originals:
                continue
            obj = originals[label]
            res = integrate_etno_under_p9(obj, map_params, duration_myr=audit_duration_myr, n_out=1001, frame=frame)
            bary = _in_frame(obj, frame)[0]
            moid, r9_at = orbit_moid(bary, map_params.a, map_params.e, map_params.i, map_params.om, map_params.w)
            r_hill = float(r9_at[0]) * (map_params.m_earth / (3.0 * M_SUN_OVER_M_EARTH)) ** (1.0 / 3.0)
            audit.append(
                {
                    "landmark": label,
                    **res.summary(),
                    "e_initial": float(bary.e),
                    "q_initial_au": float(bary.q),
                    "coupling_ratio_s": float(
                        coupling_ratio(map_params.m_earth, map_params.a, map_params.e, bary.a, bary.e)
                    ),
                    "moid_now_au": float(moid[0]),
                    "moid_now_hill_radii": float(moid[0]) / r_hill,
                }
            )

    metadata: dict[str, object] = {
        "empirical_status": EMPIRICAL_STATUS,
        "method": "importance sampling of the prior (self-normalised weights)",
        "n_samples": int(n_samples),
        "seed": int(seed),
        "n_etnos": len(objs),
        "etno_pdes": [o.pdes for o in objs],
        "frame": frame,
        "prior": {
            "family": "uniform box",
            "bounds": {k: list(v) for k, v in P9_PRIOR_BOUNDS.items()},
            "motivation": "Brown & Batygin 2021 (AJ 162, 219); Brown, Holman & Batygin 2024 (AJ 167, 146)",
        },
        "likelihood": {
            "apsidal": "von Mises on varpi_k about varpi_9 + 180 deg, kappa_k = kappa_apsidal * s/(1+s) * eps(e_9)",
            "pole": "Fisher on the orbital pole about the quadrupole Laplace-plane pole of each object",
            "stability": "logistic belt-crossing penalty on q_9 + present-epoch Hill-clearance (MOID) penalty for landmarks",
            "kappa_apsidal": kappa_apsidal,
            "kappa_pole": kappa_pole,
            "belt_outer_au": belt_outer_au,
            "belt_width_au": belt_width_au,
            "hill_clearance": hill_clearance,
            "hill_clearance_width": hill_clearance_width,
            "giant_planet_j2_au2": GIANT_PLANET_J2_AU2,
            "stability_landmarks_used": [l for l in STABILITY_LANDMARKS if l in landmarks_all],
        },
        "log_likelihood_term_means": {
            "apsidal": float(np.sum(w * ll_apsidal)),
            "pole": float(np.sum(w * ll_pole)),
            "belt": float(np.sum(w * ll_belt)),
            "landmark_moid": float(np.sum(w * ll_moid)),
        },
        "audit_duration_myr": float(audit_duration_myr) if run_audit else None,
        "caveats": [
            "No survey selection function: observational longitude bias is absorbed into the fit.",
            "Likelihood is phenomenological, not a simulated-population likelihood.",
            "Secular audit conserves semi-major axis: no mean-motion resonances or scattering.",
            "Landmark stability term is a present-epoch MOID proxy, not an integration.",
            "MAP is the best of the prior draws on a flat likelihood ridge: it moves with the seed, "
            "and the libration audit shows whether it is dynamically self-consistent.",
            "Giant-planet quadrupole axis is the ecliptic pole (invariable-plane tilt 1.58 deg neglected).",
        ],
    }
    return P9PosteriorResult(
        samples=samples,
        log_likelihood=log_like,
        log_likelihood_terms={"apsidal": ll_apsidal, "pole": ll_pole, "belt": ll_belt, "landmark_moid": ll_moid},
        weights=w,
        ess=ess,
        quantiles=quantiles,
        map_params=map_params,
        map_log_likelihood=float(log_like[k_map]),
        libration_audit=audit,
        metadata=metadata,
    )
