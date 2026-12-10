import json, sys, time, traceback
from pathlib import Path
from planet9 import nsc_controls as C
from planet9.detections import ExposureTable
RES = Path("D:/sandbox/astronomy/.claude/worktrees/agent-a964ee65019c963df/results/mining")
CACHE = Path("D:/sandbox/astronomy/data/archive_cache/nsc_controls")
sample = json.load(open(RES / "nsc_controls_sample.json"))
rows = {r["pdes"].strip(): r for r in json.loads((CACHE / "screen_two_body.json").read_text())["rows"]}
exp = ExposureTable.load("D:/sandbox/astronomy/data/archive_cache/nsc/nsc_dr2_exposures.npz")
names = [s["pdes"] for st in sample["strata"].values() for s in st["selected"]]
if len(sys.argv) > 1:
    names = sys.argv[1:]
for d in names:
    out = RES / f"nsc_control_{d.replace(' ', '_')}.json"
    prev = json.loads(out.read_text()) if out.exists() else {}
    if prev.get("status") in ("linked", "below_threshold") and not prev.get("night_query_errors") \
            and not prev.get("harvest_errors"):
        print(d, "done already", flush=True)
        continue
    t0 = time.time()
    print("START", d, time.strftime("%H:%M"), flush=True)
    try:
        res = C.run_nsc_control(d, exp, rows[d]["exposure_index"], cache=CACHE,
                                group_deg=0.0 if d == "136199" else 0.1)
        res["screen"] = {k: v for k, v in rows[d].items() if k != "exposure_index"}
        out.write_text(json.dumps(res, indent=1))
        b = res.get("blind", {})
        print("DONE", d, res["status"], "avail", res["coverage"]["nights_available"], "recovered", res.get("recovered"),
              "linked", res.get("nights_linked"), "orphans", res.get("field_n_orphans"), "link_s", b.get("link_seconds"),
              "false", b.get("n_false_links"), "dr", res.get("fitted_minus_true_r_au"),
              "known", (res.get("known_check") or {}).get("verdict"), round(time.time() - t0), "s", flush=True)
    except Exception:
        print("FAILED", d, traceback.format_exc()[-1500:], flush=True)
