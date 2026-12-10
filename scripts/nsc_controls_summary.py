import glob, json
from pathlib import Path
from planet9 import nsc_controls as C
RES = Path("D:/sandbox/astronomy/.claude/worktrees/agent-a964ee65019c963df/results/mining")
sample = json.load(open(RES / "nsc_controls_sample.json"))
results = [json.load(open(f)) for f in sorted(glob.glob(str(RES / "nsc_control_*.json")))]
s = C.summarize(results, sample)
done = {r["designation"] for r in results}
from planet9.mining import clopper_pearson
rf = s["recovered_fraction_in_band"]
clean = [t for t in s["controls"] if t["designation"] in rf["designations"] and not t["n_query_errors"]]
kc = sum(bool(t["recovered"]) for t in clean)
s["recovered_fraction_in_band_no_query_errors"] = {
    "note": "same, excluding controls whose verdict rests on incomplete night/harvest queries",
    "k": kc, "n": len(clean), "ci95_clopper_pearson": clopper_pearson(kc, len(clean)).tolist(),
    "designations": [t["designation"] for t in clean]}
s["not_run_reason"] = "Data Lab (db02) 'too many clients' / read timeouts 2026-12-09 ~18:30-21:00; batch stopped"
s["not_run"] =[x["pdes"] for v in sample["strata"].values() for x in v["selected"] if x["pdes"] not in done]
trk = RES / "nsc_time_convention_tracklets.json"
if trk.exists():
    s["time_convention_tracklets"] = json.load(open(trk))
s["sample"] = {k: v for k, v in sample.items() if k != "strata"}
(RES / "nsc_controls_summary.json").write_text(json.dumps(C._jsonable(s), indent=1))
for t in s["controls"]:
    print({k: t[k] for k in ("designation", "stratum", "status", "r_helio_au", "nights_available", "nights_detected_any_cut",
                            "nights_after_orphan_selection", "nights_linked", "recovered", "fitted_minus_true_r_au",
                            "chi2_dof", "n_false_links", "known_check")})
print(json.dumps({k: s[k] for k in ("recovered_fraction_in_band", "false_links", "not_run")}, indent=1))
