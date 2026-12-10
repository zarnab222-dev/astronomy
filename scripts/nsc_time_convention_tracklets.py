import json, time
import numpy as np
from planet9 import nsc
from planet9 import nsc_controls as C
from planet9.detections import DetectionTable
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
t0 = time.time()
d = DetectionTable.load(ROOT / "data" / "archive_cache" / "nsc" / "nsc_pilot_cosmos_150_2_detections.npz")
x = d.extra
ms, et = np.asarray(x["mjd_start"], float), np.asarray(x["exptime"], float)
night = nsc.night_id(ms, x["instrument"])
tr = C.intra_night_tracklets(d.ra_deg, d.dec_deg, ms, d.exposure_id, night, et, v_min_arcsec_hr=10.0)
print("tracklets", len(tr), round(time.time() - t0), "s", flush=True)
sig = np.sqrt(0.5 * (np.asarray(x["raerr"], float) ** 2 + np.asarray(x["decerr"], float) ** 2) + 0.01 ** 2)
mixed = [k for k in tr if np.ptp(et[k]) > 0]
fit_all = C.exposure_time_fraction_fit(d.ra_deg, d.dec_deg, ms, et, sig, tr)
fit_mixed = C.exposure_time_fraction_fit(d.ra_deg, d.dec_deg, ms, et, sig, mixed) if mixed else None
# rates for context
rates = []
for k in tr:
    xx, yy = C.controls.tangent_offsets_arcsec(d.ra_deg[k], d.dec_deg[k], d.ra_deg[k][0], d.dec_deg[k][0])
    h = (ms[k] - ms[k][0]) * 24
    if np.ptp(h) > 0:
        rates.append(float(np.hypot(np.polyfit(h, xx, 1)[0], np.polyfit(h, yy, 1)[0])))
# robustness: drop tracklets whose own chi2/dof at the best f is > 10 (possible mis-associations)
keep = []
for k in mixed:
    # outlier screen symmetric in the hypotheses: best of f = 0 and f = 0.5 must fit (chi2/dof < 10)
    f1 = C.exposure_time_fraction_fit(d.ra_deg, d.dec_deg, ms, et, sig, [k], grid=np.array([0.0, 0.5]))
    if f1["chi2_min"] / max(2 * len(k) - 4, 1) < 10:
        keep.append(k)
fit_clean = C.exposure_time_fraction_fit(d.ra_deg, d.dec_deg, ms, et, sig, keep) if keep else None
# jackknife over halves of the clean tracklets (by index parity) as a stability check
halves = [C.exposure_time_fraction_fit(d.ra_deg, d.dec_deg, ms, et, sig, keep[p::2])["f_best"] for p in (0, 1)] if len(keep) > 10 else None
long_ = [k for k in keep if et[k].max() >= 300]
fit_long = C.exposure_time_fraction_fit(d.ra_deg, d.dec_deg, ms, et, sig, long_) if long_ else None
out = {"empirical_tag": "measurement (NSC DR2 orphans of the cached COSMOS pilot, 150-151, +2..+3 deg; no catalogue of "
                        "known objects used: straight-line intra-night tracklets of fast movers)",
       "model": "t_eff = mjd + f * exptime; f = 0.5 -> mjd is exposure start (centroid at mid-exposure); f = 0 -> mjd is mid",
       "n_tracklets": len(tr), "n_tracklets_mixed_exptime": len(mixed), "n_tracklets_clean": len(keep),
       "tracklet_rate_arcsec_hr_quantiles": np.quantile(rates, [0.1, 0.5, 0.9]).tolist() if rates else None,
       "exptime_values_in_tracklets": sorted(set(np.concatenate([et[k] for k in tr]).tolist())) if tr else [],
       "fit_all": fit_all, "fit_mixed_exptime": fit_mixed, "fit_clean": fit_clean, "fit_clean_halves_f_best": halves,
       "fit_clean_with_exposure_ge_300s": fit_long,
       "clean_rule": "mixed-exposure-time tracklets whose better fit of f = 0 or f = 0.5 has chi2/dof < 10",
       "seconds": round(time.time() - t0, 1)}
open(ROOT / "results" / "mining" / "nsc_time_convention_tracklets.json", "w").write(
    json.dumps(C._jsonable(out), indent=1))
print(json.dumps(C._jsonable({k: v for k, v in out.items() if k != "exptime_values_in_tracklets"}), indent=1))
