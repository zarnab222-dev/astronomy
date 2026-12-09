# pre-registration: shift-and-stack vs cv for faint moving objects in archival decam images

written 2026-12-08, before any benchmark image was downloaded. owner sign-off on the two
judgment calls (which cv forms, which headline metric) was given the same day.

## question

on real archival decam exposures, at a fixed false-alarm rate, does a cv stage recover fainter
moving objects than classical shift-and-stack alone?

## arms

- **baseline:** static-sky subtraction, per-frame psf matched filter, shift-and-stack over trial
  orbits, threshold on stack signal-to-noise.
- **alt 1, enhance then stack:** a learned per-frame enhancer (denoise/sharpen), then the same stack.
- **alt 2, stack then classify:** the same stack, then a learned classifier rescoring candidates
  from their per-frame cutouts.

## data

- field: decam cosmos deep field, r band, 86 s exposures, about 15 per night every 3 nights.
- development: one patch of 0.12 x 0.12 deg, season 2021-03-17 to 2021-05-14.
- held out: a second, non-overlapping patch, season 2023-03-01 to 2023-04-30. nobody looks at
  held-out detections or injections until every arm is frozen under a git tag.
- limit: 20 GB on disk, local gpu only, no paid compute.

## tasks

- **far:** 150 to 1500 AU, the whole season as one window.
- **near:** 30 to 100 AU, a window of at most 7 days.

(amendment before data, 2026-12-08: the draft shown to the owner split by "30 to 100 AU" and
"100 to 1500 AU" without windows. a 30 AU object crosses the patch in days, so the near task needs
a short window, and the far task starts at 150 AU where a season-long window is usable.)

## metric

m50: magnitude at which recovery of injected objects falls to half its bright-end plateau, from a
maximum-likelihood logistic fit (`stackbench.fit_m50`). each arm's threshold is set on its own
null so that false alarms are at most 1 per deg2 (`stackbench.threshold_at_far`). headline number:
m50(alt) - m50(baseline) on the same injected objects, paired-bootstrap 95% interval
(`stackbench.delta_m50`), per task.

- injections: two-body bound orbits planted into native pixels before resampling
  (`stackbench.inject`), at least 300 objects per task, magnitudes uniform from 0.5 mag brighter
  than the single-frame limit to 0.5 mag fainter than the ideal stack limit.
- null: whole nights moved to other nights' dates (`stackbench.scramble`), at least 2 deg2 of
  scrambled area per arm and task. if that is not affordable, the rate is relaxed to 10 per deg2
  and reported as a deviation.
- a candidate matches an injected object when its predicted positions fall within 1.5 arcsec
  (median) on at least half the frames where the object is on the patch (`stackbench.match`).

## gates

1. the baseline's m50 gain over the single-frame limit must be within 0.3 mag of
   `stackbench.theoretical_gain_mag` on the development patch, for objects that stay on the patch.
   otherwise the baseline is fixed first and no comparison counts.
2. all arms frozen (git tag `stack-vs-cv-frozen`) before the held-out patch is scored.
3. the held-out patch is scored once. no tuning afterwards.
4. classifier and enhancer are trained only on the development patch.

## predictions (author: the orchestrating model, recorded before data)

- alt 1: delta m50 <= 0. reason: for a point source in gaussian noise the matched-filter stack is
  the optimal linear statistic; a per-frame nonlinear step cannot add information and tends to
  erase sub-threshold signal.
- alt 2: delta m50 between +0.2 and +0.5. reason: real noise has artifacts a classifier can reject,
  letting the threshold drop at the same false-alarm rate.

## what would change the conclusion

- alt 1 delta >= +0.2 with the interval excluding 0: the prediction is wrong and enhance-then-stack
  becomes the primary method.
- alt 2 delta < +0.1: cv is not worth its complexity for this problem.

## tags

injection results are **simulation on measured background**. any known object recovered in the
field is a **measurement**. note: this field is one of the deep fields another group has already
stacked, so it is a method benchmark, not a search for new objects.

## amendments

- 2026-12-08, before any arm was scored: the owner raised the disk allowance to about 100 GB.
  raw downloads are now kept (limit 60 GB for this benchmark). patch size and windows unchanged.
- 2026-12-08, before any arm was scored: the owner made all gpu and colab use conditional on an
  external (gemini neon) review and then their own explicit approval. "local gpu only" in the
  data section above is therefore withdrawn: all arms are developed and timed on cpu until a
  specific gpu request is approved. any gpu use will be listed here with its approval date.
- 2026-12-09, before any cube was built or any arm scored: the 86 s exposures turn out to come
  from three pointings (about 5 exposures each per night), and no sky position is covered by all
  three. patches therefore sit in the overlap of two pointings and are covered by about two
  thirds of a season's exposures: development (149.7734, +1.8295), up to 182 exposures on 20
  nights; held out (149.8995, +1.8265), up to 108 exposures on 12 nights. the patches do not
  overlap. only 86 s exposures are used, as registered. archive header zeropoints were found to
  be off by +0.07 to +0.32 mag, so every frame's zeropoint is measured against gaia and
  pan-starrs stars instead.
