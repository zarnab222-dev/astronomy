# astronomy

multi-messenger computational astronomy workbench for investigating the Planet Nine hypothesis and reprocessing public optical/infrared/astrometric sky archives.

built with a strict empirical boundary: every module and output explicitly separates **measurement** (live NASA/JPL SBDB, ESA Gaia DR3, MAST Pan-STARRS1 DR2, IRSA AllWISE queries) from **simulation** (secular perturbation ODEs, Cassini tidal-quadrupole modeling, Planck cooling curves, shift-and-stack benchmarks, and model-dependent inference).

## architecture

```text
src/planet9/
├── catalog.py      # live NASA/JPL SBDB API ingestion, caching, dynamical sample cuts
├── ephemeris.py    # heliocentric -> solar-system barycentric (SSB) conversion + Cassini/Saturn 6-DOF STM quadrupole model
├── clustering.py   # unimodal/axial circular & pole clustering + empirical survey-selection-bias null tests + LOO outliers
├── dynamics.py     # giant-planet J2 + Touma-Tremaine softened Gauss-wire secular integrator, direct N-body verifier, P9 posterior
├── skymap.py       # J2000/Galactic transforms, approximated Pan-STARRS1/ZTF/DES exclusion masks, ranked sky search tiles
├── infrared.py     # Planck thermal cooling model (Fortney+16 scaling) + WISE/AKARI/JWST/ACT/SPT-3G/CMB-S4 r^-2 detectability + IRSA TAP
├── heliolinc.py    # first linker prototype (superseded by linker.py; its analytic Earth model is off by up to 6.7e-3 AU)
├── detections.py   # columnar DetectionTable / ExposureTable contract shared by harvesters, linker and controls
├── ps1.py          # bulk MAST Pan-STARRS1 DR2 single-epoch harvester: paging, quality cuts, orphan selection, per-exposure depth
├── nsc.py          # anonymous NOIRLab NSC DR2 (DECam) access, all-sky exposure coverage map, server-side orphan harvest
├── controls.py     # JPL Horizons client + known distant TNOs labelled in real PS1 detections (blind-recovery fields)
├── linker.py       # scalable barycentric HelioLinC-style linker, full two-body orbit fit, same-data nulls, injection
├── mining.py       # driver: orphans -> blind link -> nulls -> injection-recovery, and the known-TNO gate
├── shift_stack.py  # matched-filter sigma-clipped shift-and-stack detector + Galactic-crowding injection-recovery benchmark
├── archive.py      # live ESA Gaia DR3 / VizieR TAP stellar crowding queries + shift-and-stack cadence & archival viewer manifest
└── pipeline.py     # end-to-end 3-messenger runner emitting results/planet9_report.json and deutan-safe results/dashboard.html

docs/
└── computational_astronomy_discoveries_2021_2026.md  # primary-sourced survey of computational & AI astronomy breakthroughs (2021–2026)
```

## quickstart

requires Python 3.11+ and `uv`:

```bash
uv sync --extra dev
uv run pytest -v
uv run python -m planet9.pipeline
```

outputs are written to `results/planet9_report.json` and `results/dashboard.html`.

## key findings on the live dec 2026 catalog

- **barycentric frame matters (measurement):** converting the live `1,832`-object JPL SBDB distant-TNO catalog (`a > 50 AU, q > 30 AU`) from heliocentric to solar-system barycentric elements shifts `2023 KQ14` ("Ammonite") across `250 AU` upward (`247.56` → `252.19 AU`), moves `Sedna` from `543.7` to `506.2 AU`, and drops `2024 FX26` and `2026 BT17` below `250 AU`.
- **raw apsidal clustering has weakened (measurement + simulation):** with recent multi-opposition discoveries (`2023 KQ14`, `2017 OF201`, `2021 RR205`, `2021 DK18`, `2024 FX26`), neither unimodal nor 2-fold axial $\varpi$ clustering in the detached sample is individually significant at $p < 0.05$, though the detached mean $\varpi$ sits $\sim 140^\circ$ away from the heavily biased background distant-TNO distribution (`n = 1,721`, $p_{\text{unif}} = 2.5 \times 10^{-15}$).
- **phenomenological posterior fails its own 4 Gyr secular audit (simulation):** on the 2026 detached catalog, the importance-sampled posterior is weak (mass essentially returns the prior; poles dominate apsides) and its MAP destabilizes `Sedna`, `2017 OF201`, and `2021 RR205` to $q < 30\text{ AU}$ under pure secular dynamics (highlighting the necessity of mean-motion resonance protection if Planet Nine exists).
- **remaining optical corridor sits in crowded Galactic-plane fields (simulation + live Gaia DR3 measurement):** after approximated Pan-STARRS1/ZTF/DES exclusion masks, surviving probability mass concentrates where the ecliptic crosses the Galactic plane ($|b| < 15^\circ$, median $r \approx 631\text{ AU}$, $V \approx 21.7$, $\mu \approx 0.26''/\text{hr}$).
- **multi-messenger leverage at $6\,M_\oplus$ (simulation):**
  - optical ($r^{-4}$, $R = 3.0\,R_\oplus$, $p_V = 0.5$): ZTF `507 AU`, Pan-STARRS1 `638 AU`, DES `900 AU`, Rubin LSST `1,272 AU`
  - gravitational quadrupole ($r^{-3}$, Cassini `30 m` post-fit floor): `408 AU` median (`251–596 AU` sky range)
  - thermal IR / mm ($r^{-2}$, albedo- and crowding-independent): ACT `226 AU`, AKARI `357 AU`, SPT-3G `390 AU`, CMB-S4 `871 AU`, JWST MIRI `3,757 AU` (follow-up)
- **the first linker prototype only passed its own test (measurement):** `heliolinc.py` recovered an injected `420 AU` object because injection and recovery shared the same analytic Earth model, which is off by `2.6e-3` to `6.7e-3 AU` against JPL Horizons over 2010-2026 (arcseconds at `400 AU`). `linker.py` replaces it; see sky mining below.

## explicit caveats

- the dynamical posterior uses a phenomenological likelihood without a full survey-selection function, and the secular integrator conserves $a$ (no mean-motion resonances or close scattering).
- optical survey exclusion masks are box/logistic literature approximations after Brown, Holman & Batygin (2024), not pixel-level completeness maps.
- Cassini constraints use a linearized 6-DOF STM Saturn tidal-quadrupole model, not a global INPOP/DE440 solar-system fit.
- thermal mm/IR fluxes assume a uniform blackbody at $T_{\text{eff}}$ (Fortney et al. 2016 cooling anchors); real H₂ CIA makes mm brightness temperatures higher (conservative lower bound), while non-equilibrium CH₄/H₂O chemistry can significantly alter WISE W1/W2.
