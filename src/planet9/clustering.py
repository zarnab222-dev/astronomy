"""Empirical circular & spherical clustering diagnostics for eTNOs with selection-bias controls.

Empirical tag: MEASUREMENT (observed JPL SBDB catalog statistics) + SIMULATION (Monte Carlo
bootstrap and empirical survey-selection-function null tests).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Iterable, Sequence

import numpy as np
from scipy import special

from planet9.catalog import TNOObject, filter_sample


def circular_stats(angles_deg: Sequence[float]) -> dict[str, float]:
    """Compute circular mean, resultant length R, Rayleigh Z, exact/asymptotic p-value, and von Mises kappa."""
    arr = np.asarray(angles_deg, dtype=float)
    n = len(arr)
    if n == 0:
        raise ValueError("angles_deg must be non-empty")
    rad = np.deg2rad(arr)
    c = float(np.sum(np.cos(rad)))
    s = float(np.sum(np.sin(rad)))
    r_len = math.hypot(c, s)
    r_bar = r_len / n
    mean_deg = math.degrees(math.atan2(s, c)) % 360.0
    z_stat = n * (r_bar ** 2)

    # Berens (2009) / Zar (1999) small-sample refined Rayleigh p-value approximation
    p_asymp = math.exp(-z_stat)
    p_small = p_asymp * (
        1.0
        + (2.0 * z_stat - z_stat ** 2) / (4.0 * n)
        - (24.0 * z_stat - 132.0 * z_stat ** 2 + 76.0 * z_stat ** 3 - 9.0 * z_stat ** 4)
        / (288.0 * n ** 2)
    )
    p_val = float(min(1.0, max(0.0, p_small)))

    # Maximum-likelihood estimate of von Mises concentration kappa via A(kappa) = I1(kappa)/I0(kappa) = R_bar
    kappa = _estimate_von_mises_kappa(r_bar)

    # Circular dispersion / angular std dev in degrees: sqrt(-2 ln R_bar)
    circ_std_deg = math.degrees(math.sqrt(max(0.0, -2.0 * math.log(max(r_bar, 1e-12)))))

    return {
        "n": int(n),
        "mean_deg": mean_deg,
        "R_bar": r_bar,
        "Z": z_stat,
        "rayleigh_p_uniform": p_val,
        "von_mises_kappa": kappa,
        "circular_std_deg": circ_std_deg,
    }


def _estimate_von_mises_kappa(r_bar: float) -> float:
    """Solve I1(k)/I0(k) = r_bar using Newton-Raphson initialized from Mardia & Jupp (2000)."""
    if r_bar <= 1e-9:
        return 0.0
    if r_bar >= 1.0 - 1e-9:
        return 1e4
    if r_bar < 0.53:
        k = 2.0 * r_bar + r_bar ** 3 + (5.0 / 6.0) * r_bar ** 5
    elif r_bar < 0.85:
        k = -0.4 + 1.39 * r_bar + 0.43 / (1.0 - r_bar)
    else:
        k = 1.0 / (r_bar ** 3 - 4.0 * r_bar ** 2 + 3.0 * r_bar)
    for _ in range(12):
        a_k = float(special.i1e(k) / special.i0e(k))
        deriv = 1.0 - a_k ** 2 - a_k / max(k, 1e-9)
        if abs(deriv) < 1e-12:
            break
        step = (a_k - r_bar) / deriv
        k = max(1e-9, k - step)
        if abs(step) < 1e-10:
            break
    return float(k)


def kuiper_v_statistic(angles_deg: Sequence[float]) -> float:
    """Compute Kuiper's V = D+ + D- statistic for circular uniformity on [0, 360)."""
    arr = np.sort(np.asarray(angles_deg, dtype=float) % 360.0) / 360.0
    n = len(arr)
    if n == 0:
        raise ValueError("angles_deg must be non-empty")
    i = np.arange(1, n + 1, dtype=float)
    d_plus = float(np.max(i / n - arr))
    d_minus = float(np.max(arr - (i - 1.0) / n))
    return d_plus + d_minus


def pole_clustering_stats(objects: Sequence[TNOObject]) -> dict[str, float]:
    """Compute mean orbital pole vector, mean plane inclination/node, and pole scatter.

    Uses standard unit angular momentum h_hat = (sin(i) sin(Omega), -sin(i) cos(Omega), cos(i)).
    Tests whether the transverse pole component (hx, hy) is offset from the ecliptic pole (0, 0)
    via Hotelling-style radial distance & permutation test against random Omega (holding i fixed).
    """
    n = len(objects)
    if n == 0:
        raise ValueError("objects must be non-empty")
    poles = np.array([obj.pole_vector for obj in objects], dtype=float)
    mean_vec = np.mean(poles, axis=0)
    r_pole = float(np.linalg.norm(mean_vec))
    unit_mean = mean_vec / max(r_pole, 1e-12)

    # Mean plane inclination and ascending node implied by unit_mean = (sin(i) sin(Om), -sin(i) cos(Om), cos(i))
    mean_i_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(unit_mean[2])))))
    mean_om_deg = math.degrees(math.atan2(float(unit_mean[0]), float(-unit_mean[1]))) % 360.0

    # Transverse mean vector norm (hx_bar, hy_bar) — sensitive to forced inclination plane!
    transverse_norm = float(math.hypot(mean_vec[0], mean_vec[1]))
    # Under random Omega with fixed inclinations i_k, E[||mean(sin i_k e^{i Om_k})||^2] = sum(sin^2 i_k) / n^2
    sin_i = np.sin(np.deg2rad([obj.i for obj in objects]))
    expected_null_rms = float(math.sqrt(np.sum(sin_i ** 2)) / n)

    return {
        "n": int(n),
        "mean_hx": float(mean_vec[0]),
        "mean_hy": float(mean_vec[1]),
        "mean_hz": float(mean_vec[2]),
        "pole_R_bar": r_pole,
        "mean_plane_i_deg": mean_i_deg,
        "mean_plane_om_deg": mean_om_deg,
        "transverse_pole_norm": transverse_norm,
        "expected_random_omega_rms": expected_null_rms,
        "transverse_snr": transverse_norm / max(expected_null_rms, 1e-12),
    }


def selection_bias_null_test(
    sample: Sequence[TNOObject],
    background: Sequence[TNOObject],
    *,
    n_mc: int = 20_000,
    seed: int = 42,
) -> dict[str, float]:
    """Compare observed eTNO clustering against TWO nulls:

    1. Isotropic uniform null on [0, 360) for varpi (and random Omega holding i fixed for poles).
    2. Empirical discovery-bias null: draws n longitudes of perihelion WITH REPLACEMENT from
       the distant background TNO population (50 < a <= 150 AU, q > 30 AU), which shares
       ground-based optical survey pointing biases (galactic plane avoidance, seasonal weather,
       hemisphere coverage) but should NOT be strongly shepherded by a distant Planet Nine.

    Also computes the Watson/Kuiper-style excess clustering relative to background mean vector.
    """
    rng = np.random.default_rng(seed)
    n = len(sample)
    if n == 0 or len(background) == 0:
        raise ValueError("sample and background must be non-empty")

    sample_varpi = np.deg2rad([obj.varpi for obj in sample])
    bg_varpi = np.deg2rad([obj.varpi for obj in background])

    obs_vec = np.array([np.mean(np.cos(sample_varpi)), np.mean(np.sin(sample_varpi))])
    obs_r = float(np.linalg.norm(obs_vec))

    bg_vec = np.array([np.mean(np.cos(bg_varpi)), np.mean(np.sin(bg_varpi))])
    bg_r = float(np.linalg.norm(bg_vec))
    bg_mean_deg = math.degrees(math.atan2(float(bg_vec[1]), float(bg_vec[0]))) % 360.0

    # 1. Exact MC isotropic uniform null for R_bar and Kuiper V
    obs_kuiper = kuiper_v_statistic([obj.varpi for obj in sample])
    unif_draws = rng.uniform(0.0, 2.0 * math.pi, size=(n_mc, n))
    unif_r = np.hypot(np.mean(np.cos(unif_draws), axis=1), np.mean(np.sin(unif_draws), axis=1))
    p_uniform_mc = float((1 + np.sum(unif_r >= obs_r)) / (n_mc + 1))

    # 2. Empirical survey-selection-proxy null: resample from background TNO varpi distribution
    idx = rng.integers(0, len(bg_varpi), size=(n_mc, n))
    bg_draws = bg_varpi[idx]
    bg_draw_vecs_x = np.mean(np.cos(bg_draws), axis=1)
    bg_draw_vecs_y = np.mean(np.sin(bg_draws), axis=1)
    bg_draw_r = np.hypot(bg_draw_vecs_x, bg_draw_vecs_y)
    p_bg_r = float((1 + np.sum(bg_draw_r >= obs_r)) / (n_mc + 1))

    # Distance from background mean vector: ||obs_vec - bg_vec|| vs ||draw_vec - bg_vec||
    # Tests whether eTNOs differ in direction OR concentration from background survey bias!
    obs_shift = float(np.hypot(obs_vec[0] - bg_vec[0], obs_vec[1] - bg_vec[1]))
    bg_shifts = np.hypot(bg_draw_vecs_x - bg_vec[0], bg_draw_vecs_y - bg_vec[1])
    p_bg_shift = float((1 + np.sum(bg_shifts >= obs_shift)) / (n_mc + 1))

    # 3. Pole clustering test holding inclinations fixed and randomizing Omega
    # (a) uniform Omega null, (b) empirical background Omega null
    sin_i = np.sin(np.deg2rad([obj.i for obj in sample]))
    obs_poles = np.array([obj.pole_vector for obj in sample], dtype=float)
    obs_trans = float(np.hypot(np.mean(obs_poles[:, 0]), np.mean(obs_poles[:, 1])))

    om_unif = rng.uniform(0.0, 2.0 * math.pi, size=(n_mc, n))
    trans_unif = np.hypot(
        np.mean(sin_i * np.sin(om_unif), axis=1),
        np.mean(-sin_i * np.cos(om_unif), axis=1),
    )
    p_pole_uniform = float((1 + np.sum(trans_unif >= obs_trans)) / (n_mc + 1))

    bg_om = np.deg2rad([obj.om for obj in background])
    om_idx = rng.integers(0, len(bg_om), size=(n_mc, n))
    om_bg = bg_om[om_idx]
    trans_bg = np.hypot(
        np.mean(sin_i * np.sin(om_bg), axis=1),
        np.mean(-sin_i * np.cos(om_bg), axis=1),
    )
    p_pole_bg = float((1 + np.sum(trans_bg >= obs_trans)) / (n_mc + 1))

    # 4. Joint Fisher combination of varpi + pole clustering p-values under both nulls
    joint_stat_unif = -2.0 * (math.log(max(p_uniform_mc, 1e-12)) + math.log(max(p_pole_uniform, 1e-12)))
    joint_stat_bg = -2.0 * (math.log(max(p_bg_r, 1e-12)) + math.log(max(p_pole_bg, 1e-12)))
    # Chi-squared survival function with df=4: exp(-x/2) * (1 + x/2)
    p_joint_uniform = float(math.exp(-joint_stat_unif / 2.0) * (1.0 + joint_stat_unif / 2.0))
    p_joint_bg = float(math.exp(-joint_stat_bg / 2.0) * (1.0 + joint_stat_bg / 2.0))

    return {
        "n_sample": int(n),
        "n_background": int(len(background)),
        "n_mc": int(n_mc),
        "obs_varpi_R_bar": obs_r,
        "obs_kuiper_V": obs_kuiper,
        "bg_varpi_R_bar": bg_r,
        "bg_varpi_mean_deg": bg_mean_deg,
        "p_varpi_uniform_mc": p_uniform_mc,
        "p_varpi_bg_R_mc": p_bg_r,
        "p_varpi_bg_shift_mc": p_bg_shift,
        "p_pole_uniform_mc": p_pole_uniform,
        "p_pole_bg_mc": p_pole_bg,
        "p_joint_uniform_fisher": p_joint_uniform,
        "p_joint_bg_fisher": p_joint_bg,
    }


def leave_one_out_influence(sample: Sequence[TNOObject]) -> list[dict[str, object]]:
    """Quantify each eTNO's leave-one-out impact on varpi clustering R_bar, mean angle, and Rayleigh p."""
    if len(sample) < 3:
        return []
    full = circular_stats([obj.varpi for obj in sample])
    rows: list[dict[str, object]] = []
    for idx, obj in enumerate(sample):
        reduced = [o.varpi for j, o in enumerate(sample) if j != idx]
        sub = circular_stats(reduced)
        # Angular offset of this object from full sample circular mean in [-180, 180]
        delta = ((obj.varpi - full["mean_deg"] + 180.0) % 360.0) - 180.0
        rows.append(
            {
                "pdes": obj.pdes,
                "full_name": obj.full_name,
                "a": obj.a,
                "q": obj.q,
                "i": obj.i,
                "varpi": obj.varpi,
                "delta_from_mean_deg": delta,
                "delta_R_bar_when_removed": sub["R_bar"] - full["R_bar"],
                "p_when_removed": sub["rayleigh_p_uniform"],
                "mean_deg_when_removed": sub["mean_deg"],
            }
        )
    # Sort by largest positive increase in R_bar when removed (strongest anti-clustered outliers first)
    rows.sort(key=lambda r: float(r["delta_R_bar_when_removed"]), reverse=True)
    return rows


def axial_circular_stats(angles_deg: Sequence[float]) -> dict[str, float]:
    """2-fold axial (bimodal, 180-deg symmetric) Rayleigh test via doubling angles (2*theta mod 360).

    Relevant to Planet Nine secular dynamics because both anti-aligned (Delta varpi ~ 180 deg)
    and aligned (Delta varpi ~ 0 deg) libration islands are dynamically possible, which partially
    cancel in a standard unimodal Rayleigh test.
    """
    doubled = [(2.0 * float(a)) % 360.0 for a in angles_deg]
    st = circular_stats(doubled)
    return {
        "n": st["n"],
        "axis_deg_mod180": (st["mean_deg"] / 2.0) % 180.0,
        "R2_bar": st["R_bar"],
        "Z2": st["Z"],
        "rayleigh_p_uniform_axial": st["rayleigh_p_uniform"],
    }


def run_cut_sensitivity_suite(
    all_objects: Sequence[TNOObject],
    *,
    n_mc: int = 20_000,
    seed: int = 42,
) -> dict[str, object]:
    """Run standardized clustering & selection-bias diagnostics across literature dynamical cuts."""
    background = filter_sample(all_objects, a_min=50.0, a_max=150.0, q_min=30.0)

    cut_specs = [
        ("broad_etno_a150_q30", "Broad eTNO (a > 150, q > 30)", dict(a_min=150.0, q_min=30.0)),
        ("canonical_a250_q30", "Canonical eTNO (a > 250, q > 30)", dict(a_min=250.0, q_min=30.0)),
        ("detached_a150_q40", "Detached eTNO (a > 150, q > 40)", dict(a_min=150.0, q_min=40.0)),
        ("detached_a250_q40", "Detached eTNO (a > 250, q > 40)", dict(a_min=250.0, q_min=40.0)),
        (
            "detached_a250_q40_cc5",
            "Well-determined detached (a > 250, q > 40, cc <= 5)",
            dict(a_min=250.0, q_min=40.0, max_condition_code=5),
        ),
        (
            "multi_opp_detached_a230_q40",
            "Multi-opp detached incl. Ammonite (a > 230, q > 40, i <= 40, arc >= 365d, cc <= 5)",
            dict(a_min=230.0, q_min=40.0, i_max=40.0, min_arc_days=365, max_condition_code=5),
        ),
        ("sednoids_a150_q50", "Sednoids / IOC (a > 150, q > 50, i <= 40, cc <= 5)", dict(a_min=150.0, q_min=50.0, i_max=40.0, max_condition_code=5)),
    ]

    results: dict[str, object] = {
        "empirical_tag": "measurement + simulation (empirical survey-bias null)",
        "background_proxy": {
            "definition": "50 < a <= 150 AU, q > 30 AU",
            "n": len(background),
            "varpi": circular_stats([o.varpi for o in background]),
            "varpi_axial_2x": axial_circular_stats([o.varpi for o in background]),
            "om": circular_stats([o.om for o in background]),
            "w": circular_stats([o.w for o in background]),
        },
        "cuts": {},
    }

    cuts_out: dict[str, object] = {}
    for key, label, kwargs in cut_specs:
        sub = filter_sample(all_objects, **kwargs)
        if len(sub) < 3:
            continue
        cuts_out[key] = {
            "label": label,
            "filters": kwargs,
            "n": len(sub),
            "varpi": circular_stats([o.varpi for o in sub]),
            "varpi_axial_2x": axial_circular_stats([o.varpi for o in sub]),
            "om": circular_stats([o.om for o in sub]),
            "w": circular_stats([o.w for o in sub]),
            "poles": pole_clustering_stats(sub),
            "null_tests": selection_bias_null_test(sub, background, n_mc=n_mc, seed=seed),
            "top_outliers_loo": leave_one_out_influence(sub)[:5],
            "objects": [o.to_dict() for o in sub],
        }
    results["cuts"] = cuts_out
    return results
