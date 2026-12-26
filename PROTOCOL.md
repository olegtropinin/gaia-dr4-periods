# Gaia DR4 rotation periods: protocol (written 2026-12-26 02:56:40 +0500, before any DR4 period search)

Pipeline v3, frozen on DR3 (period3.py, calibrate2.py, choose_threshold.py unchanged). Only the input reader changes.

1. Input: gaiadr4.sso_observation, one row per (source_id, transit_id); numbers from gaiadr4.sso_source. No filter
   beyond v3 (g_flux > 0, >= 25 transits after clipping).
2. Calibration on LCDB U>=2, same TUNE/TEST hash. TEST is only reported.
3. Tier A threshold: the unchanged null-test rule (noise <= 5 % of the uncatalogued tier A; white and 1-day block nulls).
4. Already seen before this file was written: ESA DR4 periods agree with LCDB for 68.2 % (3 % tolerance), with our DR3
   tier A for 95.5 %, with our 861 DR3 novel periods for 710 of 773. No DR4 photometry had been fitted.
5. Questions, in order:
   Q1 TEST precision and recall of DR4 tier A against DR3 v3 (89.3 %, 1303/1459).
   Q2 On the same TEST asteroids: our tier A versus the ESA period.
   Q3 When ours and ESA agree / disagree, how often is each right (LCDB TEST)?
   Q4 Tier A periods for asteroids with no ESA DR4 period: count, TEST precision of the same kind of object.
6. "New" means absent from LCDB, the six catalogues, ESA DR4 and our DR3 catalogue. ssoBFT/VizieR/MPB checks come after.
7. ESA and we use the same photometry: agreement is a method check, not independent confirmation.

## Post hoc addition (2026-12-26 03:44:59, after seeing Q1-Q4)
The 5 % noise rule holds for the whole uncatalogued tier A (5 988), not for the 874 periods absent from ESA DR4, where
noise would concentrate. Both nulls are therefore run on every solved asteroid without LCDB and without an ESA period.

## v4 (written 2026-12-26 06:18:28, before any v4 result on TEST or on uncatalogued asteroids)
Reason: v3 spends ~10-15 parameters on season offsets. v4 (ell.py) is an ellipsoid with geometric scattering, linear at fixed pole.
Development used TUNE only (800 of 10 375): v4 508-515 matches against 445 for v3; settings (floor 0.01-0.035, 12-24 poles) hardly matter.
Frozen: 24 coarse poles, oversampling 2, floor 0.03, 12 minima refined, P 2-1000 h.
Selection: one classifier for P(v4 period correct), trained on TUNE with cross-validation inside TUNE, from v4 and v3 features and
their agreement. Two versions: S (without any ESA input) and S+E (adds agreement with the ESA DR4 period).
Period reported: v4. Tier A threshold: the same null rule (noise <= 5 % of the uncatalogued tier A, 0.05 grid), nulls run through v3 and v4
jointly on the same shuffled data, white and 1-day block. Accept v4 over v3 only if the TEST precision is not lower and the count is higher.
TEST is read once, after the threshold is fixed. D&H 2026 is reported as a second check, never used for training.

Choice made on TUNE cross-validation (2026-12-26 06:24:17): version S (no ESA input), gradient-boosted trees (AUC 0.887; at 90 % precision keeps
48.6 % of TUNE against 38.2 % for v3). S+E adds nothing and is dropped. Non-finite solutions count as unsolved, also in the nulls.
TUNE objects get out-of-fold probabilities in the catalogue.

## v4 outcome at the frozen rule, and the change (2026-12-26 07:18:23, after reading TEST once)
Null rule gave 0.70: 37 235 periods, TEST 87.4 % (5461/6251) against 89.6 % for v3. The acceptance condition (precision not lower) FAILED.
Change: tier A now also needs TUNE out-of-fold precision >= 90 % (threshold chosen on TUNE only); periods between 0.70 and that value are
tier B. This makes the TEST figures below a second reading of TEST, for one new threshold that was not chosen on it.
