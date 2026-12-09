"""Regression tests for the round-1 external review of ``planet9.linker``.

Every object here is SIMULATION (noiseless two-body orbits observed from Pan-STARRS at chosen
epochs) unless stated otherwise.
"""
import math

import numpy as np
import pytest

from planet9 import linker as L
from planet9.detections import DetectionTable

OPPOSITION_MJD = 57300.0  # arbitrary; the field is placed at opposition on this date


def _field_direction(mjd: float) -> np.ndarray:
    """Unit vector anti-solar at ``mjd`` (so the object is observed near opposition)."""
    e = L.earth_barycentric_au(mjd)
    return e / np.linalg.norm(e)


def _state(r_au: float, vt_frac: float, rdot_frac: float, pa_deg: float, mjd_ref: float):
    """Barycentric state at ``mjd_ref``: distance r along the opposition direction of
    OPPOSITION_MJD, tangential speed vt_frac * v_circ at position angle pa_deg, radial speed
    rdot_frac * v_esc."""
    n = _field_direction(OPPOSITION_MJD)
    basis = L.tangent_basis_vec(n)
    x0 = r_au * n
    v_circ = math.sqrt(L.GM_BARY / r_au)
    v_esc = math.sqrt(2 * L.GM_BARY / r_au)
    pa = math.radians(pa_deg)
    vt = vt_frac * v_circ * (math.sin(pa) * basis[1] + math.cos(pa) * basis[2])
    v0 = vt + rdot_frac * v_esc * n
    assert 0.5 * v0 @ v0 - L.GM_BARY / r_au < 0
    return x0, v0


def noiseless_table(x0, v0, mjd_ref: float, mjds, site: str = "F51") -> DetectionTable:
    mjds = np.asarray(mjds, float)
    obs = L.observer_barycentric_au(mjds, site)
    d = L.astrometric_directions(x0, v0, float(L.utc_to_tt_mjd(mjd_ref)), L.utc_to_tt_mjd(mjds), obs)
    ra, dec = L.vec_to_radec(d)
    n = len(mjds)
    return DetectionTable(
        det_id=[f"d{i}" for i in range(n)], ra_deg=ra, dec_deg=dec, mjd=mjds, mag=np.full(n, 21.0),
        mag_err=np.full(n, 0.05), band=np.full(n, "r"), exposure_id=[f"e{i}" for i in range(n)],
        survey="ps1", extra={"pos_err_arcsec": np.full(n, 0.05), "truth": np.full(n, "OBJ")})


# A 3-night seed spanning 25 days, then 2 + 2 nights in the next two seasons.
SEVEN_NIGHTS = OPPOSITION_MJD + np.array([0.0, 12.0, 25.0, 365.0, 380.0, 730.0, 746.0])


def _extend_seed(table: DetectionTable, config: L.LinkConfig, gamma: float, rdot_s: float, gamma_step: float,
                 seed_nights: int = 3):
    """Run ``_extend`` on one seed made of the first ``seed_nights`` nights of ``table``."""
    obs = L.prepare_observations(table, config)
    members = [np.flatnonzero(obs.night == n) for n in range(len(obs.night_t))]
    h = 1e-7
    x, y = L._project(obs, gamma, rdot_s, obs.obs_pos)
    xp, yp = L._project(obs, gamma + h, rdot_s, obs.obs_pos)
    trees = [L.cKDTree(np.column_stack([x[m], y[m]])) for m in members]
    jplane = L._night_jacobian_planes(obs, gamma, rdot_s, obs.obs_pos, members, h)
    return L._extend(obs, [np.flatnonzero(obs.night < seed_nights)], x, y, (xp - x) / h, (yp - y) / h, trees, members, gamma, rdot_s,
                     gamma_step, config, jplane)


def _seed_c(table, config, gamma, rdot_s, gamma_step, inner: int, monkeypatch) -> float:
    monkeypatch.setattr(L, "_EXT_INNER_ITERATIONS", inner)
    cands = _extend_seed(table, config, gamma, rdot_s, gamma_step)
    assert len(cands) == 1
    return cands[0].c


ECCENTRIC = [  # (r_au, vt_frac, rdot_frac, pa_deg): near-escape speeds, large |rdot|
    (50.0, 1.3, 0.35, 40.0), (50.0, 1.0, -0.6, 200.0), (70.0, 1.2, 0.45, 110.0),
    (70.0, 0.4, -0.65, 300.0), (90.0, 1.3, 0.3, 10.0), (90.0, 0.9, 0.6, 250.0),
]


@pytest.mark.parametrize("r_au, vt, rd, pa", ECCENTRIC + [(150.0, 1.0, 0.4, 60.0), (500.0, 1.2, -0.5, 160.0),
                                                     (1500.0, 0.8, 0.5, 330.0)])
def test_inner_fixed_point_converges_on_three_night_seed(r_au, vt, rd, pa, monkeypatch):
    # Review R1-B: the (c, rddot) fixed point inside ``_extend`` was claimed to oscillate for
    # eccentric 50-90 AU orbits on 3-night seeds. Its last two iterates must agree.
    x0, v0 = _state(r_au, vt, rd, pa, OPPOSITION_MJD)
    table = noiseless_table(x0, v0, OPPOSITION_MJD, SEVEN_NIGHTS)  # seed 1-2 yr from the reference epoch
    config = L.LinkConfig(r_min_au=40.0, r_max_au=1500.0, min_nights=3, ext_iterations=0)
    gamma = 1.0 / (r_au * 1.01)  # off-grid by 1%, as a seed found at a neighbouring step would be
    step = 0.02 * gamma
    rdot_s = 0.0
    sig_c = gamma * gamma * 0.5 * math.sqrt(2 * L.GM_BARY * gamma)
    c_n = _seed_c(table, config, gamma, rdot_s, step, L._EXT_INNER_ITERATIONS, monkeypatch)
    c_n1 = _seed_c(table, config, gamma, rdot_s, step, L._EXT_INNER_ITERATIONS + 1, monkeypatch)
    assert abs(c_n1 - c_n) < 0.01 * sig_c


@pytest.mark.parametrize("r_au, vt, rd, pa", [(50.0, 1.2, -0.45, 70.0), (66.0, 0.6, 0.5, 200.0), (90.0, 1.0, -0.6, 300.0),
                                              (150.0, 1.0, 0.4, 60.0), (500.0, 1.2, -0.5, 160.0),
                                              (1500.0, 0.8, 0.5, 330.0)])
def test_extension_model_fits_whole_noiseless_arc_at_any_grid_rdot(r_au, vt, rd, pa):
    # Found while reproducing R1-A: a point projected at the step's distance sits at
    # p_true + J (gamma_step - gamma_true), but ``_extend`` added +J (gamma_true - gamma_step).
    # dg/c entered the parallax term with the opposite sign from the one the angular-momentum
    # term, the radial-acceleration term and g_fit assume, so the 7 truth nights of 2015 RR245
    # fitted at 17" rms unless the rdot grid point happened to match the true rdot.
    x0, v0 = _state(r_au, vt, rd, pa, OPPOSITION_MJD + 365)
    table = noiseless_table(x0, v0, OPPOSITION_MJD + 365, SEVEN_NIGHTS)
    config = L.LinkConfig(r_min_au=40.0, r_max_au=1500.0, min_nights=3, ext_iterations=0, link_tol_arcsec=1e6,
                          search_rms_max_arcsec=1e9)
    gamma_true = 1.0 / r_au
    v_esc = math.sqrt(2 * L.GM_BARY * gamma_true)
    worst = 0.0
    for g_fac in (0.995, 1.005):
        for rdot_s in (-0.5 * v_esc, 0.0, 0.5 * v_esc):
            cands = _extend_seed(table, config, g_fac * gamma_true, rdot_s, 0.01 * gamma_true, seed_nights=7)
            assert len(cands) == 1 and cands[0].n_nights == 7
            worst = max(worst, cands[0].rms)
            # dg, c are offsets of the TRUE gamma and gdot from the step's
            assert abs(cands[0].gamma / gamma_true - 1) < 0.002
    assert worst < 0.2  # was 0.3-117" before the sign fix (second-order terms left: <= 0.15" at 50 AU)


def _noise_nights(seed: int = 0, per_night: int = 40, radius_deg: float = 0.5) -> DetectionTable:
    """SIMULATION: uniform single-detection noise on a PS1-like cadence (15 nights per season,
    +/- 100 days around opposition, 3 seasons) in a cap around the field. It gives the search a
    realistic season structure; with the object alone the 1/r grid comes from 3 nights only and
    is too coarse to seed at 500 AU (a separate, pre-existing limitation)."""
    rng = np.random.default_rng(seed)
    nights = np.concatenate([OPPOSITION_MJD + 365.25 * s + np.sort(rng.uniform(-100, 100, 15)) for s in range(3)])
    nights = np.round(nights) + 0.4
    n = len(nights) * per_night
    mjd = np.repeat(nights, per_night) + rng.uniform(0, 0.1, n)
    c = _field_direction(OPPOSITION_MJD)
    basis = L.tangent_basis_vec(c)
    rr = np.radians(radius_deg) * np.sqrt(rng.uniform(0, 1, n))
    th = rng.uniform(0, 2 * np.pi, n)
    v = c[None, :] + (rr * np.cos(th))[:, None] * basis[1] + (rr * np.sin(th))[:, None] * basis[2]
    ra, dec = L.vec_to_radec(v)
    return DetectionTable(
        det_id=[f"n{i}" for i in range(n)], ra_deg=ra, dec_deg=dec, mjd=mjd, mag=np.full(n, 21.5),
        mag_err=np.full(n, 0.1), band=np.full(n, "r"), exposure_id=[f"x{i}" for i in range(n)], survey="ps1",
        extra={"pos_err_arcsec": np.full(n, 0.1), "truth": np.full(n, "")})


def _concat(a: DetectionTable, b: DetectionTable) -> DetectionTable:
    cols = {c: np.concatenate([np.asarray(getattr(a, c)), np.asarray(getattr(b, c))]) for c in a._columns}
    extra = {k: np.concatenate([np.asarray(a.extra[k]), np.asarray(b.extra[k])]) for k in a.extra}
    return DetectionTable(**cols, survey=a.survey, extra=extra)


@pytest.mark.parametrize("vt, rd, pa", [(0.5, 0.0, 30.0), (1.0, 0.3, 120.0), (0.3, -0.3, 250.0), (1.2, 0.1, 300.0)])
def test_short_seed_grows_across_seasons_500au(vt, rd, pa):
    # Review R1-A: a 3-night seed over 25 days plus 2 + 2 nights in later seasons. The seed
    # cannot fix (dg, c), so predictions a year later are uncertain by hundreds of arcsec along
    # one direction; the old circular gate (radius from the covariance trace, capped at 12")
    # skipped every other season.
    from planet9.mining import P9_CONFIG
    x0, v0 = _state(500.0, vt, rd, pa, OPPOSITION_MJD + 365)
    obj = noiseless_table(x0, v0, OPPOSITION_MJD + 365, SEVEN_NIGHTS + 0.45)
    table = _concat(obj, _noise_nights())
    links = L.link(table, P9_CONFIG)
    best = [lk for lk in links if lk.truth_label == "OBJ"]
    assert len(best) == 1
    assert best[0].n_nights == 7 and best[0].truth_purity == 1.0
    assert abs(best[0].r_au - 500.0) < 5.0
    assert sum(1 for lk in links if lk.truth_label != "OBJ") == 0


def test_prepare_observations_on_empty_table_raises_value_error():
    # Review R1-D: a zero-row table hit a numpy casting error before the intended ValueError.
    e = np.zeros(0)
    s = np.zeros(0, dtype=str)
    table = DetectionTable(det_id=s, ra_deg=e, dec_deg=e, mjd=e, mag=e, mag_err=e, band=s, exposure_id=s, survey="ps1")
    with pytest.raises(ValueError, match="no observations"):
        L.prepare_observations(table)
    nan = np.full(2, np.nan)
    table = DetectionTable(det_id=["a", "b"], ra_deg=nan, dec_deg=nan, mjd=nan, mag=nan, mag_err=nan, band=["r", "r"],
                           exposure_id=["", ""], survey="ps1")
    with pytest.raises(ValueError, match="no observations"):
        L.prepare_observations(table)


def test_orbit_chi2_counts_the_rdot_prior_it_puts_in_dof():
    # Review R1-D: dof = 2 n - 6 + 1 counts the rdot prior as a datum, so chi2 must include its
    # residual. A noiseless object fits the data exactly; what is left is (rdot / sigma_prior)^2.
    r_au, rd = 150.0, 0.3
    x0, v0 = _state(r_au, 0.8, rd, 45.0, OPPOSITION_MJD + 365)
    table = noiseless_table(x0, v0, OPPOSITION_MJD + 365, SEVEN_NIGHTS)
    links = L.link(table, L.LinkConfig(r_min_au=100.0, r_max_au=300.0))
    assert len(links) == 1
    lk = links[0]
    assert lk.dof == 2 * 7 - 6 + 1
    data_chi2 = lk.n_detections * lk.rms_arcsec ** 2 / 0.05 ** 2
    prior_chi2 = (lk.rdot_au_yr / (0.5 * math.sqrt(2 * L.GM_BARY / lk.r_au))) ** 2
    assert prior_chi2 > 0.3  # (0.3 / 0.5)^2 = 0.36
    assert lk.chi2 == pytest.approx(data_chi2 + prior_chi2, rel=0.05)
