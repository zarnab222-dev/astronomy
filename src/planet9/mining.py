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
    """NSC DR2 harvests are already single-night sources (server-side ndet / deltamjd cut)."""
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
        out["best_link"] = _link_rows([best])[0]
        out["true_r_au"] = float(np.median(field.extra["pred_r_au"][field.extra["truth"].astype(bool)]))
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
        out["nulls"][kind] = {"n_realizations": res.n_realizations,
                              "counts": {str(k): res.counts(k).tolist() for k in ks},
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


def completeness(orphans: DetectionTable, exposures: ExposureTable, model: InjectionModel,
                 config: LinkConfig = P9_CONFIG, *, r_values: Sequence[float] = (200, 300, 500, 800, 1200),
                 mag_values: Sequence[float] = (20.0, 20.5, 21.0, 21.5, 22.0), n_per_cell: int = 4,
                 seeds: Sequence[int] = (1, 2, 3, 4, 5)) -> dict:
    """SIMULATION on a measured background: synthetic bound objects observed at the real exposure
    epochs/footprints with the measured detection model, linked together with the real orphans."""
    tot = {k: 0 for k in ("injected", "detectable", "recovered")}
    extra_links = []
    for seed in seeds:
        res = injection_recovery(orphans, exposures, r_values=r_values, mag_values=mag_values,
                                 n_per_cell=n_per_cell, config=config, model=model, seed=seed)
        for k in tot:
            tot[k] = tot[k] + res[k]
        extra_links.append(res["n_links_without_injection"])
    return {"empirical_tag": "simulation (synthetic objects injected into measured orphans at real exposure epochs)",
            "r_values_au": list(r_values), "r_mag_values": list(mag_values), "model": dataclasses.asdict(model),
            "n_per_cell": n_per_cell * len(seeds), **tot,
            "completeness": tot["recovered"] / np.maximum(tot["injected"], 1),
            "linker_efficiency": tot["recovered"] / np.maximum(tot["detectable"], 1),
            "links_without_injection_per_run": extra_links}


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
            out["completeness"] = completeness(orphans, exp, model, config)
        _dump({"empirical_tag": "measurement (real archive detections; nulls are the same data with broken parallax)",
               "survey": args.survey, "source": str(args.detections), "selection": stats,
               "config": dataclasses.asdict(config), **out}, args.out)


if __name__ == "__main__":
    main()
