# TESS check of Gaia DR4 periods without an LCDB period. Written 2026-12-26 13:05:17 +0500, before any lightcurve was extracted.
Targets: all 1,066 tier-A conflicts with ESA without an LCDB period, and all 1,680 candidates, that have a TESS sector with >= 5 days on silicon and predicted V <= 18.0 (jobs.csv, random order).
One sector per asteroid: the brightest, excluding sectors 27, 39, 55 and 65, where the October 2026 run found a systematic near 16 h.
Photometry, period search and thresholds as frozen in October (gaia-tess-check, R = 0.44, D_ALT = 46.3). The search does not see the Gaia periods.
Outcome: among detections, the share within 3 % of our period and within 3 % of ESA's, for each group; Wilson 95 %. Expected ceiling: 77/85 (TESS against LCDB on the October controls).
Analysed once, when the job list is finished; if time runs out, on the finished part of the random order. The already known October result (8 of 11 conflicts, 7 of 7 without ESA period) is reported separately.
Asteroids already measured in October are kept in the list only if they get a new sector; otherwise they are counted once.
