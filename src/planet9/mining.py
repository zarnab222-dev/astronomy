"""Sky-mining driver: archive orphans -> linker -> false-alarm nulls, and the known-TNO gate.

The gate comes first: a search configuration only earns the right to report candidates or
limits after it recovers real known distant TNOs blind from the same archive.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from . import ps1
from .controls import score_recovery
from .detections import DetectionTable, ExposureTable
from .linker import InjectionModel, Link, LinkConfig, false_alarm_null, injection_recovery, link

CACHE = Path(__file__).resolve().parents[2] / "data" / "archive_cache"
CONTROL_FIELDS = CACHE / "controls" / "fields"

# Search configurations. CONTROL covers the 50-100 AU regime of the known-TNO controls, where
# sky motion is ~6"/day and PS1 revisits are weeks apart, so pairs need a wide radius budget.
# P9 is the target regime: slow enough that the default 90" budget spans a whole season.
CONTROL_CONFIG = LinkConfig(r_min_au=45.0, r_max_au=130.0, min_nights=5, pair_radius_budget_arcsec=400.0)
P9_CONFIG = LinkConfig(r_min_au=150.0, r_max_au=1500.0, min_nights=5)


NSC_OBS_CODES = {"c4d": "W84", "k4m": "695", "ksb": "695"}


def _blind(t: DetectionTable, ra_err: str, dec_err: str, obs_code: np.ndarray | None = None) -> DetectionTable:
    """Linker input: positions, times, photometry and catalogue astrometric errors only.
    Truth labels and every other survey column are dropped."""
    extra = {"ra_err_arcsec": np.asarray(t.extra[ra_err], float), "dec_err_arcsec": np.asarray(t.extra[dec_err], float)}
    if obs_code is not None:
        extra["obs_code"] = obs_code
    return DetectionTable(**{c: getattr(t, c) for c in t._columns}, survey=t.survey, extra=extra)


def nsc_orphans(dets: DetectionTable) -> DetectionTable:
    """NSC DR2 harvests are already single-night sources (server-side deltamjd cut)."""
    codes = np.array([NSC_OBS_CODES.get(str(i), "500") for i in dets.extra["instrument"]])
    return _blind(dets, "raerr", "decerr", codes)


def ps1_orphans(dets: DetectionTable, cuts: ps1.QualityCuts = ps1.QualityCuts()) -> tuple[DetectionTable, dict]:
    """Single-night sources passing quality cuts. Orphan selection sees every detection so
    that poor detections of stars still mark them static."""
    orphan = ps1.select_orphans(dets).mask
    good = ps1.quality_mask(dets, cuts)
    keep = orphan & good
    stats = {"n_raw": len(dets), "n_orphan": int(orphan.sum()), "n_orphan_quality": int(keep.sum())}
    if "truth" in dets.extra:
        truth = dets.extra["truth"].astype(bool)
        nights = ps1.night_index(dets.mjd)
        stats.update(
            truth_raw=int(truth.sum()), truth_orphan=int((truth & orphan).sum()),
            truth_kept=int((truth & keep).sum()),
            truth_nights_raw=len(set(nights[truth])), truth_nights_kept=len(set(nights[truth & keep])),
        )
    return dets.select(keep), stats


def _link_rows(links: Sequence[Link], top: int = 10) -> list[dict]:
    return [{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in l.summary().items()}
            for l in links[:top]]


_OBLIQUITY_J2000 = np.radians(23.4392911)


def true_barycentric_r_au(field: DetectionTable, mjd_ref: float, site: str = "F51") -> float:
    """MEASUREMENT-derived truth: barycentric distance of a labelled control at ``mjd_ref`` (UTC).

    For each truth detection, the observed direction u and Horizons' heliocentric range r (both at
    light-emission time) fix the position: |obs - sun + D u| = r gives D, and the barycentric
    position is obs + D u (observer from the DE441 Earth table, Sun from the Standish giant-planet
    SSB offset, ~1e-4 AU). A quadratic in emission time is evaluated at ``mjd_ref``."""
    from .ephemeris import ssb_offset
    from .linker import C_AU_PER_YR, DAYS_PER_YR, observer_barycentric_au, radec_to_vec

    truth = np.asarray(field.extra["truth"], bool)
    t = np.asarray(field.mjd, float)[truth]
    r_h = np.asarray(field.extra["pred_r_au"], float)[truth]
    u = radec_to_vec(field.ra_deg[truth], field.dec_deg[truth])
    obs = observer_barycentric_au(t, site)
    ce, se = np.cos(_OBLIQUITY_J2000), np.sin(_OBLIQUITY_J2000)
    sun = []
    for jd in t + 2400000.5:
        x, y, z = -ssb_offset(float(jd))[0]
        sun.append((x, ce * y - se * z, se * y + ce * z))
    p = obs - np.asarray(sun)
    b = np.einsum("ij,ij->i", u, p)
    dist = -b + np.sqrt(b * b - (np.einsum("ij,ij->i", p, p) - r_h * r_h))
    r_b = np.linalg.norm(obs + dist[:, None] * u, axis=1)
    t_emit = t - dist / (C_AU_PER_YR / DAYS_PER_YR)
    deg = min(2, len(t) - 1)
    return float(np.polyval(np.polyfit(t_emit - mjd_ref, r_b, deg), 0.0))


def run_control(designation: str, config: LinkConfig = CONTROL_CONFIG,
                cuts: ps1.QualityCuts = ps1.QualityCuts()) -> dict:
    """MEASUREMENT: blind linker run on a labelled known-TNO field (the linker never sees
    the truth column; it is used only to score the output)."""
    field = DetectionTable.load(CONTROL_FIELDS / f"field_{designation}.npz")
    orphans, stats = ps1_orphans(field, cuts)
    blind = _blind(orphans, "raErr", "decErr")
    diag: dict = {}
    t0 = time.perf_counter()
    links = link(blind, config, diagnostics=diag)
    seconds = time.perf_counter() - t0
    score = score_recovery([l.det_ids for l in links], orphans, min_nights=config.min_nights)
    out = {"designation": designation, **stats, "n_links": len(links), "link_seconds": round(seconds, 1),
           **{f"score_{k}": v for k, v in dataclasses.asdict(score).items()}}
    if score.best_link >= 0:
        best = links[score.best_link]
        out["best_link"] = dict(_link_rows([best])[0], mjd_ref=float(best.mjd_ref))
        out["true_r_au"] = true_barycentric_r_au(field, best.mjd_ref)
        out["true_r_au_definition"] = ("barycentric distance at the link's reference epoch, from Horizons heliocentric "
                                       "r at each truth detection (quadratic in time); same quantity as best_link.r_au")
        out["true_r_helio_median_au"] = float(np.median(field.extra["pred_r_au"][field.extra["truth"].astype(bool)]))
    true_ids = set(orphans.det_id[orphans.extra["truth"].astype(bool)])
    row = {d: i for i, d in enumerate(orphans.det_id)}
    out["other_links"] = [
        dict(_link_rows([l])[0], detections=[
            {"mjd": float(orphans.mjd[row[d]]), "ra_deg": float(orphans.ra_deg[row[d]]),
             "dec_deg": float(orphans.dec_deg[row[d]]), "band": str(orphans.band[row[d]]),
             "mag": float(orphans.mag[row[d]])} for d in l.det_ids])
        for k, l in enumerate(links) if k != score.best_link and not (set(l.det_ids) & true_ids)]
    out["n_false_links"] = len(out["other_links"])
    out["diagnostics"] = {k: v for k, v in diag.items() if isinstance(v, (int, float, str))}
    return out


def mine(orphans: DetectionTable, config: LinkConfig = P9_CONFIG, *, area_deg2: float,
         null_kinds: Sequence[str] = ("parallax_flip", "parallax_rotate"), n_null: int = 3) -> tuple[dict, list[Link]]:
    """Real-geometry links plus same-data nulls, tabulated by n_nights.

    A link is only interesting if its n_nights exceeds everything the nulls produce on the
    same detections; ``above_null`` lists those."""
    diag: dict = {}
    t0 = time.perf_counter()
    links = link(orphans, config, diagnostics=diag)
    out = {"n_orphans": len(orphans), "area_deg2": area_deg2, "link_seconds": round(time.perf_counter() - t0, 1),
           "n_links": len(links), "links": _link_rows(links, top=50), "nulls": {},
           "diagnostics": {k: v for k, v in diag.items() if isinstance(v, (int, float, str))}}
    nights = sorted({l.n_nights for l in links} | {config.min_nights})
    out["real_counts"] = {str(k): sum(1 for l in links if l.n_nights >= k) for k in nights}
    for kind in null_kinds:
        res = false_alarm_null(orphans, config, kind=kind, n_realizations=1 if kind == "parallax_flip" else n_null,
                               area_deg2=area_deg2)
        ks = sorted({l.n_nights for ls in res.links for l in ls} | set(nights))
        exposure = res.n_realizations * area_deg2  # realizations x deg^2
        totals = {k: int(res.counts(k).sum()) for k in ks}
        out["nulls"][kind] = {"n_realizations": res.n_realizations,
                              "counts": {str(k): res.counts(k).tolist() for k in ks},
                              "per_deg2": {str(k): {"rate": totals[k] / exposure,
                                                    "ci95_poisson": (poisson_interval(totals[k]) / exposure).tolist()}
                                           for k in ks},
                              "max_n_nights": max((l.n_nights for ls in res.links for l in ls), default=0)}
    null_max = max((v["max_n_nights"] for v in out["nulls"].values()), default=0)
    out["null_max_n_nights"] = null_max
    out["above_null"] = [dict(l.summary(), det_ids=list(l.det_ids)) for l in links if l.n_nights > null_max]
    return out, links


# Fraction of real known-TNO detections that survive the PS1 quality cuts (controls: 53/62 for
# Sedna, ~0.84 on faint static point sources in the pilot).
PS1_QUALITY_CUT_EFFICIENCY = 0.84


def ps1_injection_setup(exposures: ExposureTable) -> tuple[ExposureTable, InjectionModel]:
    """Injection model from the harvest's own per-exposure measurements: ``maglim`` becomes the
    measured 50% recovery magnitude of static stars, the rolloff width and plateau are the
    medians of the per-exposure fits, and the plateau is scaled by the quality-cut efficiency."""
    x = exposures.extra
    m50 = np.where(np.isfinite(x["m50_recovery"]), x["m50_recovery"], exposures.maglim - 0.09)
    width = float(np.nanmedian(x["recovery_width"]))
    plateau = float(np.nanmedian(x["recovery_eff"]))
    exp = ExposureTable(**{c: (m50 if c == "maglim" else getattr(exposures, c)) for c in exposures._columns},
                        survey=exposures.survey)
    return exp, InjectionModel(m50_offset_mag=0.0, rolloff_width_mag=width, p_max=plateau * PS1_QUALITY_CUT_EFFICIENCY)


# Object colour templates (band - r, AB) for injection. The default is the red TNO template of
# ``InjectionModel``; which template a result should assume is the project owner's call, so the
# alternatives are only reported side by side when asked for.
COLOR_TEMPLATES = {
    "red_default": InjectionModel().colors,
    # methane-absorbed ice giant (review r1): g-r = 0.2, r-i = -0.3, r-z = -0.8, r-y = -1.0
    "methane_blue": (("g", 0.2), ("r", 0.0), ("i", 0.3), ("z", 0.8), ("y", 1.0)),
}


def clopper_pearson(k, n, cl: float = 0.95) -> np.ndarray:
    """Exact binomial interval(s) for k successes in n trials; shape (..., 2). n = 0 gives [0, 1]."""
    from scipy.stats import beta
    k, n = np.asarray(k, float), np.asarray(n, float)
    a = (1 - cl) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        lo = np.where(k > 0, beta.ppf(a, k, n - k + 1), 0.0)
        hi = np.where(k < n, beta.ppf(1 - a, k + 1, n - k), 1.0)
    return np.stack([np.nan_to_num(lo, nan=0.0), np.nan_to_num(hi, nan=1.0)], axis=-1)


def poisson_interval(n, cl: float = 0.95) -> np.ndarray:
    """Exact (Garwood) interval(s) for a Poisson mean given n observed counts; shape (..., 2)."""
    from scipy.stats import chi2
    n = np.asarray(n, float)
    a = (1 - cl) / 2
    lo = np.where(n > 0, chi2.ppf(a, 2 * n) / 2, 0.0)
    return np.stack([lo, chi2.ppf(1 - a, 2 * n + 2) / 2], axis=-1)


def ps1_injection_filter(raw: DetectionTable, **orphan_kw):
    """``inj_filter`` for ``injection_recovery``: run ``ps1.select_orphans`` on the full harvest plus
    the injected rows (which carry no objID) and keep the injected rows that survive, so the
    completeness includes losses to orphan selection (self-coincidence across nights, chance
    coincidence with static sources)."""
    base = {c: getattr(raw, c) for c in raw._columns}
    obj = np.asarray(raw.extra["objID"], np.int64)

    def keep(inj: DetectionTable) -> np.ndarray:
        merged = DetectionTable(**{c: np.concatenate([base[c], getattr(inj, c)]) for c in raw._columns},
                                survey=raw.survey, extra={"objID": np.r_[obj, np.zeros(len(inj), np.int64)]})
        return ps1.select_orphans(merged, **orphan_kw).mask[len(raw):]
    return keep


def completeness(orphans: DetectionTable, exposures: ExposureTable, model: InjectionModel,
                 config: LinkConfig = P9_CONFIG, *, r_values: Sequence[float] = (200, 300, 500, 800, 1200),
                 mag_values: Sequence[float] = (20.0, 20.5, 21.0, 21.5, 22.0), n_per_cell: int = 4,
                 seeds: Sequence[int] = (1, 2, 3, 4, 5), box=None, coverage=None, raw: DetectionTable | None = None,
                 color_templates: Sequence[str] | None = None) -> dict:
    """SIMULATION on a measured background: synthetic bound objects observed at the real exposure
    epochs/footprints with the measured detection model, linked together with the real orphans.

    ``box`` (searched region; uniform placement, rows outside dropped) and ``coverage`` (measured
    per-exposure footprint) make the geometry match the real search; ``raw`` (the full PS1
    harvest) applies orphan selection to the injected rows. Without them the legacy behaviour
    (centred cap, disk footprint, no selection) is kept. ``color_templates`` names entries of
    ``COLOR_TEMPLATES`` to report in ``by_color_template`` alongside the result for ``model``."""
    inj_filter = ps1_injection_filter(raw) if raw is not None else None
    tot = {k: 0 for k in ("injected", "detectable", "recovered")}
    extra_links, inj_rows = [], []
    for seed in seeds:
        res = injection_recovery(orphans, exposures, r_values=r_values, mag_values=mag_values,
                                 n_per_cell=n_per_cell, config=config, model=model, seed=seed,
                                 box=box, coverage=coverage, inj_filter=inj_filter)
        for k in tot:
            tot[k] = tot[k] + res[k]
        extra_links.append(res["n_links_without_injection"])
        inj_rows.append(res["n_inj_rows"])
    out = {"empirical_tag": "simulation (synthetic objects injected into measured orphans at real exposure epochs)",
           "r_values_au": list(r_values), "r_mag_values": list(mag_values), "model": dataclasses.asdict(model),
           "geometry": {"placement": "box" if box is not None else "centred cap",
                        "footprint": "coverage map" if coverage is not None else "fov disk",
                        "orphan_selection_on_injections": raw is not None},
           "n_per_cell": n_per_cell * len(seeds), **tot,
           "completeness": tot["recovered"] / np.maximum(tot["injected"], 1),
           "completeness_ci95_clopper_pearson": clopper_pearson(tot["recovered"], tot["injected"]),
           "linker_efficiency": tot["recovered"] / np.maximum(tot["detectable"], 1),
           "links_without_injection_per_run": extra_links, "injected_rows_per_run": inj_rows}
    if color_templates:
        out["by_color_template"] = {
            name: completeness(orphans, exposures, dataclasses.replace(model, colors=COLOR_TEMPLATES[name]), config,
                               r_values=r_values, mag_values=mag_values, n_per_cell=n_per_cell, seeds=seeds,
                               box=box, coverage=coverage, raw=raw)
            for name in color_templates}
    return out


def _dump(obj: dict, path: Path | None) -> None:
    text = json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(text)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("control", help="blind known-TNO recovery on a labelled PS1 field")
    c.add_argument("designation", nargs="+")
    c.add_argument("--out", type=Path)
    m = sub.add_parser("mine", help="P9-regime search with same-data nulls on a harvested field")
    m.add_argument("survey", choices=("ps1", "nsc"))
    m.add_argument("detections", type=Path)
    m.add_argument("--area", type=float, required=True, help="field area in deg^2")
    m.add_argument("--min-nights", type=int, default=P9_CONFIG.min_nights)
    m.add_argument("--n-null", type=int, default=3)
    m.add_argument("--exposures", type=Path, help="ExposureTable npz; enables injection-recovery (ps1 only)")
    m.add_argument("--coverage", type=Path, help="ps1.Coverage npz: measured per-exposure footprint for injection")
    m.add_argument("--box", type=float, nargs=4, metavar=("RA_MIN", "RA_MAX", "DEC_MIN", "DEC_MAX"),
                   help="searched box: injections placed uniformly in it, rows outside dropped")
    m.add_argument("--color-templates", nargs="*", choices=sorted(COLOR_TEMPLATES),
                   help="also report completeness for these colour templates")
    m.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    if args.cmd == "control":
        _dump({"empirical_tag": "measurement", "results": [run_control(d) for d in args.designation]}, args.out)
    elif args.cmd == "mine":
        dets = DetectionTable.load(args.detections)
        if args.survey == "ps1":
            kept, stats = ps1_orphans(dets)
            if "in_core" in kept.extra:
                kept = kept.select(kept.extra["in_core"].astype(bool))
            orphans = _blind(kept, "raErr", "decErr")
        else:
            orphans, stats = nsc_orphans(dets), {"n_raw": len(dets)}
        config = dataclasses.replace(P9_CONFIG, min_nights=args.min_nights)
        out, _ = mine(orphans, config, area_deg2=args.area, n_null=args.n_null)
        if args.exposures and args.survey == "ps1":
            exp, model = ps1_injection_setup(ExposureTable.load(args.exposures))
            out["completeness"] = completeness(
                orphans, exp, model, config, raw=dets, box=ps1.Box(*args.box) if args.box else None,
                coverage=ps1.Coverage.load(args.coverage) if args.coverage else None,
                color_templates=args.color_templates)
        _dump({"empirical_tag": "measurement (real archive detections; nulls are the same data with broken parallax)",
               "survey": args.survey, "source": str(args.detections), "selection": stats,
               "config": dataclasses.asdict(config), **out}, args.out)


if __name__ == "__main__":
    main()
