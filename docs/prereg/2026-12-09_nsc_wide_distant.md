# pre-registration: wide search for distant objects in the noirlab source catalog, 45 to 1500 AU

written 2026-12-09, before any cell outside the two 1 deg2 pilots was harvested or linked. the
owner said the same day that an honest null is a result worth publishing ("it'll save other agents
time"). destination: one `null-result` entry on skydex (`macrogrants/skydex`), or candidate
entries if anything survives vetting. the owner approves the exact entry before any pull request.

## question

in the parts of the sky where the noirlab source catalog dr2 (nsc dr2) saw the same place on
enough nights, is there a moving object at 45 to 1500 AU that is not in any catalogue? if none is
found, how bright and how distant an object would the search have caught, over how much sky?

## data

- nsc dr2 single-night sources ("orphans": every measurement of the catalogue object falls inside
  0.3 days), harvested anonymously from astro data lab with the cuts in `nsc.orphan_sql`.
- unit of sky: the 1 deg cells of `nsc.sky_cells` (41,252 cells).
- cell rule, fixed here from the exposure table alone: a cell is eligible when it has at least 5
  distinct nights with a 5-sigma limit of 22.5 or fainter (in the exposure's own band), at least 3
  of them inside 160 days spanning 8 days or more, and galactic latitude of 20 deg or more either
  side of the plane. measured on 2026-12-09: 12,660 deg2 eligible.
- search tier: eligible cells outside the dark energy survey footprint, about 6,400 deg2 with the
  rough box used so far (dec -66 to +5, ra 300 to 100). the box is replaced by the survey's
  published footprint before stage 1.
- control tier: eligible cells inside that footprint. they are used for blind recovery of known
  objects, not for the null, because the survey's own search there is deeper.

## search

- the existing linker (`linker.py`) in two distance bands: near, 45 to 150 AU; far, 150 to
  1500 AU. at least 5 nights per link. bound orbits only.
- an object at 87 AU swings 1.3 deg a year from parallax alone, so a link is built on a block of
  cells around each cell, and credited to the cell holding its mean position. block size per band
  is set in stage 0 from measured cost and measured injection efficiency, then frozen.
- nulls: the same detections with the parallax term broken (`parallax_flip`, `parallax_rotate`),
  3 realisations per block. pooled over all blocks this gives the count of chance links by number
  of nights and by fit quality.

## what is reported

- per cell: harvested or failed, linked or failed, number of sources, nights, links, null links,
  seconds. a cell whose harvest or link step failed is counted as not searched, never as empty.
- completeness (simulation): synthetic objects on bound orbits injected into the real sources at
  the real exposure times, through every step (detection limit and footprint of each ccd, source
  cuts, same-night merging, linking, block edges, vetting). reported on a grid of r magnitude and
  distance as effective area: the sum over searched cells of area times recovered fraction.
- the null (measurement plus simulation): the number of unknown objects passing vetting, and for
  each magnitude and distance the 95% poisson upper limit on sky density, 3.0 divided by the
  effective area when the count is zero.
- every link that reaches vetting and fails is listed with the step that removed it.

## vetting, fixed before stage 1

a link is a candidate only if it passes all of these, in order:

1. fit quality: chi2 per degree of freedom at or below the 99th percentile of injected objects.
2. brightness: per-band magnitudes consistent with one object (same percentile rule).
3. not known: `known.check_track` returns `clear` (skybot and mpchecker both answered, no
   designation on the track at two epochs). `incomplete` is not a pass.
4. beats chance: the pooled null has fewer than 0.01 links per searched cell at that number of
   nights and fit quality.
5. pixels: the object is visible at the predicted place in public decam images on nights the link
   did not use, and absent from displaced control positions.

what passes 1 to 4 but has not been through 5 is published as "link, not confirmed", not as a
candidate.

## comparison that could change the conclusion

known distant objects in the control tier are searched blind with the frozen settings. the
fraction recovered must agree with the injection completeness at their magnitude and distance
(binomial 95% interval). if known objects are recovered clearly less often than injections say,
the completeness model is wrong and no limit is published until it is fixed.

## stages and gates

- **stage 0, engineering:** 20 eligible cells spread in right ascension and depth. measures
  harvest time, link time per block size, chance links per cell, and injection efficiency. links
  on these cells may be inspected to fix bugs; the cells are rerun in stage 1 like any other.
- **gate a:** at least 3 known objects in nsc dr2 recovered blind under the frozen settings.
- **gate b:** injection completeness runs through the whole pipeline with ccd-level footprints,
  and agrees with gate a.
- **gate c:** neon reviews this document and the code before stage 1 (two rounds at most).
- **stage 1:** search tier in tranches of about 500 deg2, deepest cells first. after each tranche
  the per-cell ledger is committed.
- **stop early if:** projected cpu for the search tier exceeds 14 days at the allowed footprint;
  or chance links passing steps 1 to 3 exceed 1 per 10 deg2 (the pixel step would not scale).
- **gate d:** the owner approves the skydex entry text and files before the pull request.

## budget

- cpu only: one process at idle priority, 2 threads, under 6 GB, sharing the machine with the
  owner's other project. no gpu, no colab.
- network: at most 3 data lab queries in flight, anonymous.
- disk: up to 60 GB of cached catalogue rows under `data/`.

## choices that are the owner's, with the default used until they say otherwise

1. astrometric error floor for fit quality: 0.05 arcsec as merged (alternatives measured on
   controls: 0.055 pooled, 0.028 robust).
2. object colours for completeness: red (typical distant object) as headline, methane-blue
   reported beside it.
3. depth threshold of the cell rule (22.5) and the 5-night minimum.
4. distance bands (45 to 150, 150 to 1500 AU).
5. whether the control tier is also searched for new objects after the comparison is done.

## predictions, written before the run

- new objects passing all five vetting steps: zero. cerati's search of the same catalogue at
  22.7 to 88.9 AU reports nothing undesignated beyond 80 AU.
- known objects recovered in the search tier: a handful, all brighter than r = 22.
- the far band will be limited by cadence, not depth: most eligible cells have their nights
  spread over years, and completeness beyond 500 AU will be under 30% even at r = 21.
