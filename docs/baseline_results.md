# Baseline results: small waters in the 1940s photos

Run 2026-12-11 with `config/baseline.yaml` (sha256 prefix `97b7e3093c30ae69`), following [baseline_protocol.md](baseline_protocol.md).

## Square level

| Sheet | Role | Report count | Detected | Count error | Report area (m²) | Detected area (m²) |
|---|---|---|---|---|---|---|
| 2D9h Tollarp | development | 67 | 15 | -78 % | 52,687 | 2,864 |
| 3D4g Vinslöv | held out | 67 | 5 | -93 % | 12,298 | 341 |
| 3D6i Knislinge | held out | 76 | 21 | -72 % | 124,542 | 1,011 |

## Point level

A report point counts as found when a detection lies within 25 m of it after the frozen offset of (+15, -44) m.

| Sheet | Report points | Found | Detections on a report point | Report points with any dark candidate within 25 m | Offset measured on the sheet (m) |
|---|---|---|---|---|---|
| 2D9h | 67 | 2 | 2 of 15 | 18 | (14.9, -44.4) |
| 3D4g | 67 | 3 | 2 of 5 | 21 | (8.5, -42.1) |
| 3D6i | 76 | 3 | 3 of 21 | 23 | (12.7, -40.3) |

The last column checks the offset; it was measured on each sheet after the run and never applied.

## Why it fails

On 2D9h, the 25 candidates near a report point and the 443 others have overlapping medians and quartiles on all nine features: area, contrast, interior texture, edge strength, solidity, circularity, elongation, and the brightness and texture of the surroundings. No threshold on these features separates them.

The photographs show why. A field pond of the 1940s is usually ringed by trees, so from above it is a tree clump. Tree clumps without water look the same. In woodland the report's points often sit on dark gaps in the canopy. Large waters are lost for a separate reason: the background estimate uses a 30 m Gaussian, so a lake darkens its own background and is never a candidate.

Even before filtering, only 18 to 23 of the 67 to 76 report points per sheet have a dark candidate within 25 m. A detector of this kind therefore reaches at most about a third of the report's points. The next step is a model that learns from the report's points and sees the surroundings.
