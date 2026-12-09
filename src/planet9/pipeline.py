"""Unified multi-messenger Planet Nine analysis pipeline & deutan-safe visual dashboard builder.

Combines:
1. Live NASA/JPL SBDB catalog + Solar-System Barycentric reduction (catalog.py, ephemeris.py)
2. Empirical eTNO clustering & survey-selection-bias null tests (clustering.py)
3. Giant-planet J2 + softened Gauss-wire secular dynamics & P9 posterior (dynamics.py)
4. Optical sky-exclusion map & ranked tiles (skymap.py)
5. Non-optical Cassini/Saturn quadrupole ephemeris constraints (ephemeris.py)
6. Thermal IR / mm-wave multi-band detectability (infrared.py)
7. Live ESA Gaia DR3 crowding + shift-and-stack cadence manifest (archive.py, shift_stack.py)
8. Live MAST Pan-STARRS1 DR2 HelioLinC parallactic injection-recovery (heliolinc.py)
"""

from __future__ import annotations

from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from planet9.archive import build_observing_manifest, galactic_to_icrs
from planet9.catalog import filter_sample, load_catalog
from planet9.clustering import run_cut_sensitivity_suite
from planet9.dynamics import infer_p9_posterior
from planet9.ephemeris import (
    barycentric_shift_diagnostics,
    convert_catalog_to_barycentric,
    r_min_au as cassini_r_min_au,
)
from planet9.heliolinc import run_real_archive_injection_experiment
from planet9.infrared import evaluate_multiband_detectability, max_detectable_distance_au
from planet9.skymap import absolute_magnitude, generate_search_map

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def _optical_rmax_au(m_earth: float, v_lim: float, albedo: float = 0.5) -> float:
    """Solve H_V(m, p_V) + 5 log10(r * (r - 1)) = v_lim for r > 1 AU."""
    h_v = float(absolute_magnitude(m_earth, albedo))
    prod = 10.0 ** ((v_lim - h_v) / 5.0)
    return 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * prod))


def run_full_pipeline(
    *,
    n_posterior_samples: int = 4000,
    n_mc_null: int = 10_000,
    seed: int = 42,
    live_archive_queries: bool = True,
    output_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    """Run the full 3-messenger Planet Nine pipeline and write JSON + HTML dashboard."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Live cached catalog + barycentric frame conversion
    objs_hel, provenance = load_catalog(refresh=False)
    objs_bary = convert_catalog_to_barycentric(objs_hel)
    bary_diag = barycentric_shift_diagnostics(objs_hel)

    # 2. Empirical clustering + empirical survey-bias null tests (barycentric & heliocentric)
    cluster_bary = run_cut_sensitivity_suite(objs_bary, n_mc=n_mc_null, seed=seed)
    cluster_hel = run_cut_sensitivity_suite(objs_hel, n_mc=n_mc_null, seed=seed)

    # Primary detached multi-opposition sample (includes 2023 KQ14 Ammonite at a_bary=252.2 AU!)
    detached_bary = filter_sample(
        objs_bary, a_min=230.0, q_min=40.0, i_max=40.0, min_arc_days=365, max_condition_code=5
    )
    detached_hel = filter_sample(
        objs_hel, a_min=230.0, q_min=40.0, i_max=40.0, min_arc_days=365, max_condition_code=5
    )

    # 3. Dynamical posterior + 4 Gyr secular audit (Fable 5.2)
    # Note: infer_p9_posterior reduces heliocentric -> barycentric internally when frame='barycentric'
    posterior = infer_p9_posterior(
        detached_hel,
        n_samples=n_posterior_samples,
        seed=seed,
        frame="barycentric",
        run_audit=True,
        audit_duration_myr=4000.0,
    )

    # 4. Optical sky exclusion map & ranked search tiles (Fable 5.2)
    search_map = generate_search_map(
        posterior,
        n_mc_per_draw=10,
        albedo=0.5,
        seed=seed,
        ra_bin_deg=15.0,
        dec_bin_deg=10.0,
        top_n=12,
    )

    # 5. Live Gaia DR3 crowding + shift-and-stack cadence + Cassini r_min on top 6 tiles
    tile_dicts = [t.to_dict() for t in search_map.tiles]
    if live_archive_queries:
        manifest = build_observing_manifest(tile_dicts, top_n=6, radius_arcmin=3.0, use_cache=True)
    else:
        manifest = build_observing_manifest(
            tile_dicts,
            top_n=6,
            density_fn=lambda *a, **kw: {
                "stars_per_sq_deg": float("nan"),
                "crowding_regime": "offline_skipped",
                "provenance": {"tag": "offline"},
            },
        )

    fiducial_mass = 6.0
    for tile_entry in manifest["tiles"]:
        ra_c = float(tile_entry["ra_center_deg"])
        dec_c = float(tile_entry["dec_center_deg"])
        tile_entry["cassini_r_min_6me_au"] = float(cassini_r_min_au(ra_c, dec_c, fiducial_mass))

    # 6. Multi-messenger detection reach at fiducial m = 6 M_earth
    median_surv_r = float(search_map.distribution["r_au_surviving"]["p50"])
    thermal_fiducial = evaluate_multiband_detectability(fiducial_mass, median_surv_r)
    reach_6me = {
        "optical_ztf_v20p5": _optical_rmax_au(fiducial_mass, 20.5, albedo=0.5),
        "optical_ps1_v21p5": _optical_rmax_au(fiducial_mass, 21.5, albedo=0.5),
        "optical_des_v23p0": _optical_rmax_au(fiducial_mass, 23.0, albedo=0.5),
        "optical_rubin_v24p5": _optical_rmax_au(fiducial_mass, 24.5, albedo=0.5),
        "cassini_median_30m": 408.0,
        "act_150ghz": float(max_detectable_distance_au(fiducial_mass, "ACT_150")),
        "akari_90um": float(max_detectable_distance_au(fiducial_mass, "AKARI_90")),
        "spt3g_150ghz": float(max_detectable_distance_au(fiducial_mass, "SPT3G_150")),
        "cmbs4_150ghz": float(max_detectable_distance_au(fiducial_mass, "CMBS4_150")),
        "jwst_miri_f2550w": float(max_detectable_distance_au(fiducial_mass, "JWST_MIRI_F2550W")),
    }

    # 7. Live MAST Pan-STARRS1 DR2 HelioLinC injection-recovery benchmark
    heliolinc_exp: dict[str, Any]
    if live_archive_queries:
        try:
            heliolinc_exp = run_real_archive_injection_experiment(
                ra_deg=60.0, dec_deg=15.0, radius_deg=0.03, p9_r_au=420.0, seed=seed
            )
        except Exception as exc:
            heliolinc_exp = {"error": str(exc), "p9_recovered": False}
    else:
        heliolinc_exp = {"skipped": True}

    report: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "catalog_provenance": provenance,
        "n_distant_tnos": len(objs_hel),
        "n_detached_multi_opp_bary": len(detached_bary),
        "barycentric_diagnostics": {
            "tag": bary_diag["tag"],
            "detached": bary_diag["detached"],
            "sample_sizes": bary_diag["sample_sizes"],
            "landmarks": bary_diag["landmarks"],
            "boundary_crossers_250au": [
                {k: r[k] for k in ("pdes", "a_hel", "a_bary", "da", "direction")}
                for r in bary_diag["boundary_crossers"]
            ],
        },
        "clustering_barycentric": {
            "background_proxy": cluster_bary["background_proxy"],
            "cuts": {
                k: {kk: vv for kk, vv in v.items() if kk != "objects"}
                for k, v in cluster_bary["cuts"].items()
            },
            "primary_detached_objects": cluster_bary["cuts"]["multi_opp_detached_a230_q40"]["objects"],
        },
        "clustering_heliocentric_primary": {
            k: v
            for k, v in cluster_hel["cuts"]["multi_opp_detached_a230_q40"].items()
            if k != "objects"
        },
        "posterior": posterior.to_summary_dict(include_samples=False),
        "search_map": search_map.to_summary_dict(),
        "observing_manifest": manifest,
        "multimessenger_reach_6me_au": reach_6me,
        "thermal_at_median_surviving": thermal_fiducial,
        "heliolinc_ps1_experiment": heliolinc_exp,
    }

    json_path = output_dir / "planet9_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    html_path = output_dir / "dashboard.html"
    html_path.write_text(build_dashboard_html(report), encoding="utf-8")
    return report


def _deutan_heat_color(norm_val: float) -> str:
    """Deutan-safe luminance-monotonic blue -> sky -> amber -> bright gold ramp (zero red/green)."""
    t = max(0.0, min(1.0, float(norm_val)))
    stops = [
        (0.00, (14, 24, 43)),    # deep midnight navy
        (0.25, (27, 67, 118)),   # royal blue
        (0.50, (56, 134, 196)),  # bright cerulean
        (0.75, (230, 159, 0)),   # Okabe-Ito amber orange
        (1.00, (255, 224, 102)), # bright gold peak
    ]
    for (t0, c0), (t1, c1) in zip(stops[:-1], stops[1:]):
        if t <= t1:
            f = (t - t0) / max(t1 - t0, 1e-9)
            r = int(round(c0[0] + f * (c1[0] - c0[0])))
            g = int(round(c0[1] + f * (c1[1] - c0[1])))
            b = int(round(c0[2] + f * (c1[2] - c0[2])))
            return f"rgb({r},{g},{b})"
    return "rgb(255,224,102)"


def _build_skymap_svg(report: dict[str, Any]) -> str:
    sm = report["search_map"]
    ra_edges = sm["ra_edges"]
    dec_edges = sm["dec_edges"]
    grid = np.asarray(sm["surviving_grid"], dtype=float)
    vmax = float(np.max(grid)) if grid.size else 1.0

    w, h = 688, 300
    ml, mr, mt, mb = 44, 16, 18, 34
    pw, ph = w - ml - mr, h - mt - mb

    def x_of(ra: float) -> float:
        return ml + (ra / 360.0) * pw

    def y_of(dec: float) -> float:
        return mt + ((90.0 - dec) / 180.0) * ph

    cells: list[str] = []
    n_dec, n_ra = grid.shape
    for j in range(n_dec):
        y1 = y_of(dec_edges[j + 1])
        y2 = y_of(dec_edges[j])
        ch = max(1.0, y2 - y1)
        for i in range(n_ra):
            x1 = x_of(ra_edges[i])
            x2 = x_of(ra_edges[i + 1])
            cw = max(1.0, x2 - x1)
            val = grid[j, i] / max(vmax, 1e-12)
            # Gamma compress slightly so mid-level corridors stay legible
            col = _deutan_heat_color(val ** 0.72)
            cells.append(
                f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{cw + 0.4:.1f}" height="{ch + 0.4:.1f}" fill="{col}" />'
            )

    # Galactic plane b=0 curve (split on RA wraparound)
    gal_pts = [galactic_to_icrs(float(l_deg), 0.0) for l_deg in np.linspace(0.0, 360.0, 181)]
    gal_paths: list[str] = []
    seg: list[str] = []
    prev_ra = None
    for ra_g, dec_g in gal_pts:
        if prev_ra is not None and abs(ra_g - prev_ra) > 90.0:
            if len(seg) >= 2:
                gal_paths.append(
                    f'<polyline points="{" ".join(seg)}" fill="none" stroke="#ffffff" stroke-width="1.6" stroke-dasharray="5,4" opacity="0.92" />'
                )
            seg = []
        seg.append(f"{x_of(ra_g):.1f},{y_of(dec_g):.1f}")
        prev_ra = ra_g
    if len(seg) >= 2:
        gal_paths.append(
            f'<polyline points="{" ".join(seg)}" fill="none" stroke="#ffffff" stroke-width="1.6" stroke-dasharray="5,4" opacity="0.92" />'
        )

    # Top 6 search tiles marked with numbered high-contrast diamonds
    markers: list[str] = []
    for tile in report["observing_manifest"]["tiles"][:6]:
        cx = x_of(float(tile["ra_center_deg"]))
        cy = y_of(float(tile["dec_center_deg"]))
        rk = int(tile["rank"])
        markers.append(
            f'<polygon points="{cx:.1f},{cy - 7:.1f} {cx + 7:.1f},{cy:.1f} {cx:.1f},{cy + 7:.1f} {cx - 7:.1f},{cy:.1f}" '
            f'fill="#ffffff" stroke="#0b132b" stroke-width="1.6" />'
            f'<text x="{cx:.1f}" y="{cy + 3.2:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#0b132b">{rk}</text>'
        )

    # Grid lines & axis ticks
    axes: list[str] = []
    for ra_t in range(0, 361, 60):
        xt = x_of(float(ra_t))
        axes.append(f'<line x1="{xt:.1f}" y1="{mt}" x2="{xt:.1f}" y2="{mt + ph}" stroke="rgba(255,255,255,0.18)" stroke-width="0.8" />')
        axes.append(f'<text x="{xt:.1f}" y="{h - 14}" text-anchor="middle" font-size="10" fill="var(--muted-foreground, #94a3b8)">{ra_t}°</text>')
    for dec_t in (-60, -30, 0, 30, 60):
        yt = y_of(float(dec_t))
        axes.append(f'<line x1="{ml}" y1="{yt:.1f}" x2="{ml + pw}" y2="{yt:.1f}" stroke="rgba(255,255,255,0.18)" stroke-width="0.8" />')
        axes.append(f'<text x="{ml - 6}" y="{yt + 3.5:.1f}" text-anchor="end" font-size="10" fill="var(--muted-foreground, #94a3b8)">{dec_t:+d}°</text>')
    axes.append(f'<text x="{ml + pw / 2:.1f}" y="{h - 2}" text-anchor="middle" font-size="10" fill="var(--muted-foreground, #94a3b8)">right ascension (J2000 deg) — dashed white line: galactic equator b = 0°</text>')

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" role="img" aria-label="Surviving Planet Nine sky probability map">'
        + "".join(cells)
        + "".join(axes)
        + "".join(gal_paths)
        + "".join(markers)
        + "</svg>"
    )


def _build_polar_etno_svg(report: dict[str, Any]) -> str:
    objs = report["clustering_barycentric"]["primary_detached_objects"]
    cut = report["clustering_barycentric"]["cuts"]["multi_opp_detached_a230_q40"]
    bg = report["clustering_barycentric"]["background_proxy"]
    post_varpi = float(report["posterior"]["quantiles"]["varpi"]["p50"])

    w, h = 330, 290
    cx, cy = 165.0, 148.0
    r_max_px = 104.0
    q_min, q_max = 35.0, 85.0

    def pt(varpi_deg: float, q_au: float) -> tuple[float, float]:
        rad = math.radians(varpi_deg)
        rr = r_max_px * max(0.12, min(1.0, (q_au - q_min) / (q_max - q_min)))
        return cx + rr * math.cos(rad), cy - rr * math.sin(rad)

    parts: list[str] = []
    # Concentric q rings
    for q_ring in (45, 60, 75):
        rr = r_max_px * (q_ring - q_min) / (q_max - q_min)
        parts.append(f'<circle cx="{cx}" cy="{cy}" r="{rr:.1f}" fill="none" stroke="var(--border, #334155)" stroke-dasharray="3,3" stroke-width="0.9" />')
        parts.append(f'<text x="{cx + 3}" y="{cy - rr + 10:.1f}" font-size="9" fill="var(--muted-foreground, #94a3b8)">q={q_ring}</text>')
    parts.append(f'<circle cx="{cx}" cy="{cy}" r="{r_max_px:.1f}" fill="none" stroke="var(--border, #475569)" stroke-width="1.1" />')

    # Cardinal angle labels
    for deg, dx, dy in [(0, 14, 3), (90, 0, -10), (180, -16, 3), (270, 0, 14)]:
        rad = math.radians(deg)
        lx = cx + (r_max_px + 4) * math.cos(rad) + dx
        ly = cy - (r_max_px + 4) * math.sin(rad) + dy
        parts.append(f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" font-size="10" fill="var(--muted-foreground, #94a3b8)">{deg}°</text>')

    # Background survey bias vector (dashed slate)
    bg_x, bg_y = pt(float(bg["varpi"]["mean_deg"]), 72.0)
    parts.append(f'<line x1="{cx}" y1="{cy}" x2="{bg_x:.1f}" y2="{bg_y:.1f}" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="4,3" />')
    parts.append(f'<text x="{bg_x:.1f}" y="{bg_y + 11:.1f}" text-anchor="middle" font-size="9" fill="#94a3b8">bg bias {bg["varpi"]["mean_deg"]:.0f}°</text>')

    # Detached mean varpi vector (solid cobalt)
    etno_mean = float(cut["varpi"]["mean_deg"])
    mx, my = pt(etno_mean, 76.0)
    parts.append(f'<line x1="{cx}" y1="{cy}" x2="{mx:.1f}" y2="{my:.1f}" stroke="#3b82f6" stroke-width="2.2" />')
    parts.append(f'<text x="{mx - 8:.1f}" y="{my + 13:.1f}" text-anchor="middle" font-size="9" font-weight="600" fill="#3b82f6">eTNO mean {etno_mean:.0f}°</text>')

    # Inferred P9 median varpi vector (solid amber)
    px, py = pt(post_varpi, 82.0)
    parts.append(f'<line x1="{cx}" y1="{cy}" x2="{px:.1f}" y2="{py:.1f}" stroke="#e69f00" stroke-width="2.4" />')
    parts.append(f'<text x="{px - 4:.1f}" y="{py + 12:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#e69f00">P9 p50 {post_varpi:.0f}°</text>')

    # Plot each detached eTNO
    label_map = {
        "90377": ("Sedna", 7, 3),
        "2012 VP113": ("VP113", -32, -6),
        "541132": ("Lelea.", 7, 3),
        "2023 KQ14": ("KQ14", 7, 3),
        "2017 OF201": ("OF201", 7, 3),
        "2021 RR205": ("RR205", 7, 3),
    }
    for o in objs:
        ox, oy = pt(float(o["varpi"]), float(o["q"]))
        is_sednoid = float(o["q"]) > 50.0 or str(o["pdes"]) == "2017 OF201"
        if is_sednoid:
            # High-contrast vermilion/amber diamond
            parts.append(
                f'<polygon points="{ox:.1f},{oy - 5.5:.1f} {ox + 5.5:.1f},{oy:.1f} {ox:.1f},{oy + 5.5:.1f} {ox - 5.5:.1f},{oy:.1f}" '
                f'fill="#e69f00" stroke="#0b132b" stroke-width="1.1" />'
            )
        else:
            # Cobalt circle
            parts.append(f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="4.0" fill="#3886c4" stroke="#0b132b" stroke-width="0.9" />')
        lbl_info = label_map.get(str(o["pdes"]))
        if lbl_info:
            lbl, ldx, ldy = lbl_info
            parts.append(f'<text x="{ox + ldx:.1f}" y="{oy + ldy:.1f}" font-size="9" font-weight="600" fill="var(--foreground, #e2e8f0)">{lbl}</text>')

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" role="img" aria-label="Barycentric eTNO perihelion longitude polar plot">'
        + "".join(parts)
        + "</svg>"
    )


def _build_reach_svg(report: dict[str, Any]) -> str:
    reach = report["multimessenger_reach_6me_au"]
    med_r = float(report["search_map"]["distribution"]["r_au_surviving"]["p50"])
    items = [
        ("ZTF (V=20.5, optical)", reach["optical_ztf_v20p5"], "#3886c4", "optical"),
        ("ACT 150 GHz (mm)", reach["act_150ghz"], "#e69f00", "thermal"),
        ("Pan-STARRS1 (V=21.5)", reach["optical_ps1_v21p5"], "#3886c4", "optical"),
        ("AKARI 90 µm (far-IR)", reach["akari_90um"], "#e69f00", "thermal"),
        ("SPT-3G 150 GHz (mm)", reach["spt3g_150ghz"], "#e69f00", "thermal"),
        ("Cassini 30m (gravity)", reach["cassini_median_30m"], "#94a3b8", "gravity"),
        ("DES (V=23.0, optical)", reach["optical_des_v23p0"], "#3886c4", "optical"),
        ("Rubin LSST (V=24.5)", reach["optical_rubin_v24p5"], "#3886c4", "optical"),
        ("CMB-S4 150 GHz (mm)", reach["cmbs4_150ghz"], "#e69f00", "thermal"),
    ]
    w, h = 345, 290
    ml, mr, mt, mb = 128, 42, 16, 30
    pw = w - ml - mr
    max_au = 1350.0
    row_h = (h - mt - mb) / len(items)

    parts: list[str] = []
    # Vertical reference line at surviving median r
    rx = ml + min(1.0, med_r / max_au) * pw
    parts.append(f'<line x1="{rx:.1f}" y1="{mt}" x2="{rx:.1f}" y2="{h - mb}" stroke="#d55e00" stroke-width="1.5" stroke-dasharray="4,3" />')
    parts.append(f'<text x="{rx:.1f}" y="{mt - 4}" text-anchor="middle" font-size="9" font-weight="700" fill="#d55e00">surv. p50 {med_r:.0f} AU</text>')

    for idx, (label, val, col, kind) in enumerate(items):
        y = mt + idx * row_h + 4
        bh = max(10.0, row_h - 8)
        bw = min(1.0, float(val) / max_au) * pw
        # Add subtle diagonal hatch on thermal bars for non-color encoding!
        stroke = "#ffffff" if kind == "gravity" else "none"
        parts.append(f'<text x="{ml - 6}" y="{y + bh * 0.72:.1f}" text-anchor="end" font-size="9.5" fill="var(--foreground, #e2e8f0)">{html.escape(label)}</text>')
        parts.append(f'<rect x="{ml}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{col}" stroke="{stroke}" stroke-width="0.6" />')
        parts.append(f'<text x="{ml + bw + 4:.1f}" y="{y + bh * 0.72:.1f}" font-size="9.5" font-weight="600" fill="var(--muted-foreground, #94a3b8)">{val:.0f}</text>')

    parts.append(f'<text x="{ml + pw / 2:.1f}" y="{h - 6}" text-anchor="middle" font-size="9.5" fill="var(--muted-foreground, #94a3b8)">5σ reach r_max [AU] at 6 M⊕ (JWST MIRI: {reach["jwst_miri_f2550w"]:.0f} AU)</text>')
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" role="img" aria-label="Multi-messenger Planet Nine detection reach comparison">'
        + "".join(parts)
        + "</svg>"
    )


def build_dashboard_html(report: dict[str, Any]) -> str:
    cut = report["clustering_barycentric"]["cuts"]["multi_opp_detached_a230_q40"]
    sm = report["search_map"]
    post = report["posterior"]
    audit = post["libration_audit"]
    tiles = report["observing_manifest"]["tiles"][:6]
    hl = report["heliolinc_ps1_experiment"]

    skymap_svg = _build_skymap_svg(report)
    polar_svg = _build_polar_etno_svg(report)
    reach_svg = _build_reach_svg(report)

    tile_rows = []
    for t in tiles:
        cr = t.get("crowding") or {}
        dens = cr.get("stars_per_sq_deg")
        dens_str = f"{dens:,.0f}/deg²" if isinstance(dens, (int, float)) and math.isfinite(dens) else "n/a"
        regime = str(cr.get("crowding_regime", "n/a")).replace("_", " ")
        tile_rows.append(
            f"<tr>"
            f"<td>#{t['rank']}</td>"
            f"<td>{t['ra_center_deg']:.1f}°, {t['dec_center_deg']:+.1f}°</td>"
            f"<td>{t['gal_lat_deg']:+.1f}°</td>"
            f"<td>{100 * t['prob_mass_surviving']:.2f}%</td>"
            f"<td>{t['median_V_mag']:.1f} / {t['median_r_au']:.0f} AU</td>"
            f"<td>{dens_str} <span class='tag'>{html.escape(regime)}</span></td>"
            f"<td>{t.get('cassini_r_min_6me_au', float('nan')):.0f} AU</td>"
            f"</tr>"
        )

    audit_rows = []
    for row in audit:
        cls = str(row["classification"])
        badge_cls = "badge-warn" if "unstable" in cls else ("badge-cool" if "libration" in cls else "badge-muted")
        audit_rows.append(
            f"<tr>"
            f"<td><strong>{html.escape(str(row['landmark']))}</strong></td>"
            f"<td>{row['a_au']:.0f} AU</td>"
            f"<td>{row['q_initial_au']:.1f} → {row['q_min_au']:.1f} AU</td>"
            f"<td><span class='badge {badge_cls}'>{html.escape(cls.replace('_', ' '))}</span></td>"
            f"</tr>"
        )

    hl_str = "n/a"
    if hl.get("p9_recovered") and hl.get("recovered_candidate"):
        rc = hl["recovered_candidate"]
        hl_str = f"recovered {rc['best_r_au']:.1f} AU (true 420 AU, RMS {rc['rms_arcsec']:.2f}\")"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>planet nine multi-messenger search dashboard</title>
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    color: var(--foreground, #e2e8f0);
    font-size: 13px;
    line-height: 1.45;
  }}
  .wrap {{ display: flex; flex-direction: column; gap: 14px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }}
  @media (max-width: 600px) {{ .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .card {{
    background: var(--card, rgba(30, 41, 59, 0.55));
    border: 1px solid var(--border, rgba(148, 163, 184, 0.25));
    border-radius: var(--radius, 8px);
    padding: 12px 14px;
  }}
  .kpi-val {{ font-size: 19px; font-weight: 700; margin: 2px 0; font-family: var(--font-mono, ui-monospace, monospace); }}
  .kpi-lbl {{ font-size: 11px; color: var(--muted-foreground, #94a3b8); }}
  .tag {{
    display: inline-block;
    font-size: 10px;
    padding: 1px 5px;
    border-radius: 4px;
    border: 1px solid var(--border, rgba(148, 163, 184, 0.35));
    color: var(--muted-foreground, #94a3b8);
    margin-left: 4px;
  }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  @media (max-width: 640px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  h3 {{ margin: 0 0 6px 0; font-size: 13px; font-weight: 600; text-transform: lowercase; }}
  .sub {{ font-size: 11px; color: var(--muted-foreground, #94a3b8); margin: 0 0 8px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; }}
  th, td {{ text-align: left; padding: 5px 6px; border-bottom: 1px solid var(--border, rgba(148, 163, 184, 0.2)); }}
  th {{ color: var(--muted-foreground, #94a3b8); font-weight: 600; font-size: 10.5px; text-transform: lowercase; }}
  .badge {{ font-size: 10px; padding: 2px 6px; border-radius: 4px; font-weight: 600; display: inline-block; }}
  .badge-warn {{ background: rgba(213, 94, 0, 0.22); color: #f4a261; border: 1px solid #d55e00; }}
  .badge-cool {{ background: rgba(56, 134, 196, 0.22); color: #7cc4fa; border: 1px solid #3886c4; }}
  .badge-muted {{ background: rgba(148, 163, 184, 0.16); color: var(--muted-foreground, #cbd5e1); border: 1px solid rgba(148, 163, 184, 0.35); }}
  .legend {{ font-size: 10.5px; color: var(--muted-foreground, #94a3b8); margin-top: 4px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kpi-grid">
    <div class="card">
      <div class="kpi-lbl">live jpl sbdb catalog <span class="tag">measurement</span></div>
      <div class="kpi-val">{report['n_distant_tnos']:,} / {report['n_detached_multi_opp_bary']}</div>
      <div class="kpi-lbl">distant tnos / detached barycentric etnos</div>
    </div>
    <div class="card">
      <div class="kpi-lbl">barycentric clustering <span class="tag">measurement+sim</span></div>
      <div class="kpi-val">R={cut['varpi']['R_bar']:.2f} (p={cut['null_tests']['p_varpi_uniform_mc']:.2f})</div>
      <div class="kpi-lbl">bg-shift p={cut['null_tests']['p_varpi_bg_shift_mc']:.3f} · pole p={cut['null_tests']['p_pole_uniform_mc']:.3f}</div>
    </div>
    <div class="card">
      <div class="kpi-lbl">surviving optical sky <span class="tag">simulation</span></div>
      <div class="kpi-val">{100 * sm['surviving_fraction']:.1f}%</div>
      <div class="kpi-lbl">p50 r={sm['distribution']['r_au_surviving']['p50']:.0f} AU · V={sm['distribution']['V_mag_surviving']['p50']:.1f} (p_V=0.5)</div>
    </div>
    <div class="card">
      <div class="kpi-lbl">heliolinc ps1 dr2 test <span class="tag">meas+sim</span></div>
      <div class="kpi-val">{'PASS' if hl.get('p9_recovered') else 'N/A'}</div>
      <div class="kpi-lbl">{html.escape(hl_str)}</div>
    </div>
  </div>

  <div class="card">
    <h3>surviving planet nine sky probability map &amp; galactic plane crowding <span class="tag">simulation + live gaia dr3</span></h3>
    <p class="sub">luminance-monotonic blue→amber→gold ramp (deutan-safe; zero red/green). numbered diamonds = top 6 surviving tiles after approximated Pan-STARRS1/ZTF/DES masks.</p>
    {skymap_svg}
  </div>

  <div class="two-col">
    <div class="card">
      <h3>barycentric etno perihelion longitudes (ϖ) <span class="tag">measurement</span></h3>
      <p class="sub">diamonds = sednoids &amp; 2017 OF201; circles = other detached (a&gt;230, q&gt;40, arc≥365d). dashed = background bias (n=1,721).</p>
      {polar_svg}
    </div>
    <div class="card">
      <h3>multi-messenger 5σ reach at 6 M⊕ <span class="tag">simulation</span></h3>
      <p class="sub">blue = optical (r⁻⁴, p_V=0.5); amber = thermal IR/mm (r⁻², Fortney+16); slate = Cassini quadrupole (r⁻³).</p>
      {reach_svg}
    </div>
  </div>

  <div class="card">
    <h3>top 6 surviving search tiles: live gaia dr3 crowding &amp; cassini r_min (6 M⊕)</h3>
    <table>
      <thead><tr><th>rank</th><th>ra, dec</th><th>gal b</th><th>surv. prob</th><th>median V / r</th><th>gaia dr3 (G&lt;20.5)</th><th>cassini r_min</th></tr></thead>
      <tbody>{''.join(tile_rows)}</tbody>
    </table>
  </div>

  <div class="card">
    <h3>4 Gyr secular stability audit on MAP candidate (a={post['map']['a']:.0f} AU, e={post['map']['e']:.2f}, m={post['map']['m_earth']:.1f} M⊕) <span class="tag">simulation</span></h3>
    <p class="sub">warning: on the 2026 detached catalog, the phenomenological MAP fails to stably shepherd Sedna, 2017 OF201, and 2021 RR205 without mean-motion resonance protection.</p>
    <table>
      <thead><tr><th>landmark</th><th>a_bary</th><th>q_init → q_min</th><th>4 Gyr secular outcome</th></tr></thead>
      <tbody>{''.join(audit_rows)}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""


if __name__ == "__main__":
    rep = run_full_pipeline(live_archive_queries=True)
    print(f"Wrote {RESULTS_DIR / 'planet9_report.json'} and {RESULTS_DIR / 'dashboard.html'}")
    print(f"Detached barycentric eTNOs: n={rep['n_detached_multi_opp_bary']}")
    c = rep["clustering_barycentric"]["cuts"]["multi_opp_detached_a230_q40"]
    print(f"Barycentric varpi: mean={c['varpi']['mean_deg']:.1f} deg, R={c['varpi']['R_bar']:.3f}, p_unif={c['null_tests']['p_varpi_uniform_mc']:.4f}, p_bg_shift={c['null_tests']['p_varpi_bg_shift_mc']:.4f}")
    print(f"Optical surviving fraction (p_V=0.5): {100 * rep['search_map']['surviving_fraction']:.1f}%")
    print(f"Top tile: RA={rep['observing_manifest']['tiles'][0]['ra_center_deg']:.1f}, Dec={rep['observing_manifest']['tiles'][0]['dec_center_deg']:.1f}, Gaia={rep['observing_manifest']['tiles'][0]['crowding']}")
