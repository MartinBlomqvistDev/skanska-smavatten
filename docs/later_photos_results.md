# Model 2 on later photographs: results

Run once on 2026-12-22 for issue #13, following [later_photos_protocol.md](later_photos_protocol.md) with `config/later_photos.yaml`. No rule changed after the first prediction. Photographs: `pipeline/20_later_photos.py`. Test: `pipeline/21_later_test.py`. Model 2 was trained on the 1940s photographs alone and ran unchanged.

## Result

In the photographs from 1998 to 2002, model 2 finds 317 of the report's 1,400 small waters (23 %). In the 1940s photographs of the same 30 sheets it finds 1,233 of 2,525 (49 %). The heatmap values tend to be higher at the 1940s waters that remain than at those that are gone.

| Question | Measure | 95 % interval | Reading set by the protocol |
|---|---|---|---|
| Does the model find the report's waters? | Macro F1 0.229 | 0.184 to 0.277 | Neither a loss nor a gain is shown |
| Does it tell remaining waters from vanished ones? | AUC 0.790 | 0.747 to 0.828 | Yes |

The first reading compares F1 scores. It does not mean that the model works as well as before, because recall fell by more than half.

## Does the model find the report's waters?

| Measure | Photographs from 1998 to 2002 | 1940s photographs, same sheets |
|---|---|---|
| Macro F1 | 0.229 (0.184 to 0.277) | 0.364 (0.297 to 0.430) |
| Recall | 0.226 (0.169 to 0.291) | 0.488 (0.396 to 0.566) |
| Precision | 0.285 (0.212 to 0.358) | 0.421 (0.333 to 0.503) |
| Detections | 1,114 | 2,929 |
| Unmatched detections per km² | 1.06 | 2.27 |
| Macro F1 of the baseline | 0.036 (0.015 to 0.060) | 0.084 |

Recall and precision are pooled over the sheets. F1 falls when there are fewer waters to find, even if the model works as before. The protocol therefore compares macro F1 with the value to expect from an unchanged model:

| Macro F1 of model 2 minus | Difference | 95 % interval |
|---|---|---|
| The baseline, 0.036 | 0.194 | 0.144 to 0.242 |
| The expected value, adjusted for larger waters, 0.247 | -0.018 | -0.062 to 0.025 |
| The expected value, unadjusted, 0.286 | -0.057 | -0.105 to -0.010 |

Model 2 is above the baseline. The interval against the adjusted expected value includes 0, which gives the reading. Against the unadjusted value, macro F1 is lower.

An unchanged model would have found about 37 % of the waters with the size adjustment and 45 % without it. Model 2 found 23 %. Its macro F1 stays near the adjusted value because the unmatched detections also fell by more than half. The model makes fewer detections of both kinds.

| 2000s points | Found | Recall |
|---|---|---|
| With a 1940s point within 50 m | 162 of 524 | 0.31 |
| Without one | 155 of 876 | 0.18 |
| On water below 0.1 ha today | 102 of 314 | 0.32 |
| On larger water today | 47 of 416 | 0.11 |
| Without a water surface in today's map | 168 of 670 | 0.25 |

Larger waters explain only part of the fall. In the 1940s photographs the model finds 100 of 151 points on water below 0.1 ha today (66 %). In the later ones it finds 102 of 314 (32 %). The test does not show why.

F1 is lower than in the 1940s photographs on 24 of the 30 sheets. The four test sheets go from 0.449 to 0.201 in macro F1, the three former test sheets from 0.259 to 0.131 and the 23 development sheets from 0.363 to 0.247.

## Does it tell remaining waters from vanished ones?

| AUC | Value | 95 % interval |
|---|---|---|
| Photographs from 1998 to 2002 | 0.790 | 0.747 to 0.828 |
| 1940s photographs | 0.468 | 0.418 to 0.519 |
| Difference | 0.322 | 0.283 to 0.363 |

Both conditions in the protocol hold. Points are compared within the same sheet and forest class. In about four pairs of five, the remaining water has a higher value in the later photograph than the vanished one. The 1940s photographs do not show this difference.

| 1940s points | With a detection, 1998 to 2002 | With a detection, 1940s |
|---|---|---|
| Remaining | 154 of 529 (29 %) | 247 of 529 (47 %) |
| Vanished | 86 of 1,996 (4 %) | 1,009 of 1,996 (51 %) |

The AUC measures how the heatmap ranks the points. At the model's threshold, 71 % of the remaining waters have no detection.

The protocol compares the AUC with two simulated values, 0.73 and 0.69. The simulation counted each point as detected or not. The test uses the heatmap's values, which also rank the points below the threshold, so the two cannot be compared directly. If the points in the table are pooled and counted only as detected or not, the AUC is about 0.62. That is below both simulated values. This calculation was added after the test.

## Change in the count

| From the 1940s to the 2000s | Change | 95 % interval |
|---|---|---|
| The report's count | -45 % | |
| Model 2's detections | -62 % | -69 to -53 % |
| Expected from an unchanged model, unadjusted | -21 % | -30 to -13 % |
| Expected from an unchanged model, adjusted | -24 % | -33 to -16 % |

The detections fall more than the report's count. Because recall fell too, the change in detections does not measure how many small waters were lost.

## Photographs from 1985

These results are secondary and have no reading. They cover the 17 sheets that have a photograph from 1985.

| Measure | Photographs from 1985 | 1940s photographs, same sheets |
|---|---|---|
| Macro F1 | 0.203 (0.148 to 0.259) | 0.336 (0.258 to 0.414) |
| Recall | 0.255 (0.172 to 0.354) | 0.415 (0.310 to 0.502) |
| Precision | 0.220 (0.161 to 0.274) | 0.396 (0.283 to 0.514) |
| Detections | 641 | 1,355 |
| Unmatched detections per km² | 1.18 | 1.93 |
| AUC, remaining against vanished | 0.754 (0.682 to 0.811) | 0.484 (0.376 to 0.565) |

The model finds 141 of 553 report points. The expected macro F1 is 0.228 with the size adjustment and 0.253 without it. The baseline has 0.053. The picture is the same as for 1998 to 2002. Recall falls, and the heatmap values tend to be higher at remaining waters.

The detections fall by 53 % and the report's count by 57 %. The two figures are close. Because recall fell here too, they do not show that the model measured the loss.

## Training seeds

The fold models of all three training seeds were run on the 23 development sheets in the photographs from 1998 to 2002.

| Seed | Macro F1 | AUC |
|---|---|---|
| 20261211 | 0.247 | 0.789 |
| 20261212 | 0.265 | 0.805 |
| 20261213 | 0.268 | 0.796 |

## Each sheet

Photographs from 1998 to 2002:

| Sheet | Flight year | Report points | Detections | Found | Recall | F1 | Recall, 1940s | F1, 1940s |
|---|---|---|---|---|---|---|---|---|
| 1C8h | 1998 | 14 | 19 | 3 | 0.21 | 0.18 | 0.65 | 0.42 |
| 1C8j | 1998 | 21 | 48 | 9 | 0.43 | 0.26 | 0.59 | 0.46 |
| 1D8h | 1999 | 15 | 29 | 5 | 0.33 | 0.23 | 0.66 | 0.45 |
| 1D9g | 1999 | 42 | 47 | 10 | 0.24 | 0.22 | 0.54 | 0.39 |
| 2C0h | 1998 | 131 | 59 | 24 | 0.18 | 0.25 | 0.71 | 0.59 |
| 2C1e | 1998 | 16 | 25 | 2 | 0.12 | 0.10 | 0.54 | 0.37 |
| 2C2i | 1998 | 153 | 35 | 12 | 0.08 | 0.13 | 0.35 | 0.37 |
| 2C5i | 1998 | 54 | 9 | 5 | 0.09 | 0.16 | 0.61 | 0.64 |
| 2C6f | 1998 | 37 | 44 | 13 | 0.35 | 0.32 | 0.71 | 0.43 |
| 2C8g | 1998 | 78 | 62 | 33 | 0.42 | 0.47 | 0.62 | 0.57 |
| 2C8i | 1998 | 45 | 60 | 20 | 0.44 | 0.38 | 0.77 | 0.77 |
| 2D0a | 1998 | 48 | 55 | 16 | 0.33 | 0.31 | 0.44 | 0.44 |
| 2D0f | 1999 | 64 | 49 | 17 | 0.27 | 0.30 | 0.75 | 0.55 |
| 2D0g | 1999 | 38 | 40 | 14 | 0.37 | 0.36 | 0.51 | 0.29 |
| 2D3a | 1998 | 35 | 17 | 1 | 0.03 | 0.04 | 0.39 | 0.41 |
| 2D4a | 1998 | 38 | 14 | 3 | 0.08 | 0.12 | 0.46 | 0.42 |
| 2D4h | 1999 | 48 | 36 | 15 | 0.31 | 0.36 | 0.38 | 0.46 |
| 2D5a | 1999 | 56 | 24 | 10 | 0.18 | 0.25 | 0.30 | 0.31 |
| 2D7c | 1999 | 61 | 69 | 38 | 0.62 | 0.58 | 0.61 | 0.70 |
| 2D9h | 1999 | 30 | 14 | 4 | 0.13 | 0.18 | 0.27 | 0.24 |
| 3C4g | 2002 | 47 | 41 | 6 | 0.13 | 0.14 | 0.37 | 0.29 |
| 3C6g | 2002 | 22 | 60 | 2 | 0.09 | 0.05 | 0.13 | 0.10 |
| 3C6j | 2002 | 26 | 16 | 5 | 0.19 | 0.24 | 0.10 | 0.06 |
| 3C8h | 2002 | 52 | 34 | 11 | 0.21 | 0.26 | 0.09 | 0.13 |
| 3D4b | 1999 | 45 | 21 | 10 | 0.22 | 0.30 | 0.06 | 0.09 |
| 3D4d | 1999 | 66 | 31 | 19 | 0.29 | 0.39 | 0.22 | 0.31 |
| 3D4g | 1999 | 38 | 19 | 4 | 0.11 | 0.14 | 0.27 | 0.27 |
| 3D6i | 1999 | 46 | 39 | 3 | 0.07 | 0.07 | 0.32 | 0.27 |
| 3E0b | 2001 | 4 | 88 | 2 | 0.50 | 0.04 | 0.06 | 0.03 |
| 4E0a | 2000 | 30 | 10 | 1 | 0.03 | 0.05 | 0.07 | 0.10 |

Photographs from 1985:

| Sheet | Flight year | Report points | Detections | Found | Recall | F1 | Recall, 1940s | F1, 1940s |
|---|---|---|---|---|---|---|---|---|
| 1D8h | 1985 | 19 | 31 | 5 | 0.26 | 0.20 | 0.66 | 0.45 |
| 1D9g | 1985 | 36 | 27 | 5 | 0.14 | 0.16 | 0.54 | 0.39 |
| 2D0a | 1985 | 42 | 61 | 16 | 0.38 | 0.31 | 0.44 | 0.44 |
| 2D0f | 1985 | 42 | 52 | 14 | 0.33 | 0.30 | 0.75 | 0.55 |
| 2D0g | 1985 | 28 | 28 | 7 | 0.25 | 0.25 | 0.51 | 0.29 |
| 2D3a | 1985 | 30 | 40 | 9 | 0.30 | 0.26 | 0.39 | 0.41 |
| 2D4a | 1985 | 36 | 31 | 9 | 0.25 | 0.27 | 0.46 | 0.42 |
| 2D4h | 1985 | 43 | 65 | 8 | 0.19 | 0.15 | 0.38 | 0.46 |
| 2D5a | 1985 | 52 | 48 | 15 | 0.29 | 0.30 | 0.30 | 0.31 |
| 2D7c | 1985 | 40 | 88 | 32 | 0.80 | 0.50 | 0.61 | 0.70 |
| 2D9h | 1985 | 29 | 31 | 7 | 0.24 | 0.23 | 0.27 | 0.24 |
| 3D4b | 1985 | 32 | 18 | 5 | 0.16 | 0.20 | 0.06 | 0.09 |
| 3D4d | 1985 | 39 | 28 | 3 | 0.08 | 0.09 | 0.22 | 0.31 |
| 3D4g | 1985 | 28 | 23 | 2 | 0.07 | 0.08 | 0.27 | 0.27 |
| 3D6i | 1985 | 28 | 55 | 3 | 0.11 | 0.07 | 0.32 | 0.27 |
| 3E0b | 1985 | 5 | 14 | 0 | 0.00 | 0.00 | 0.06 | 0.03 |
| 4E0a | 1985 | 24 | 1 | 1 | 0.04 | 0.08 | 0.07 | 0.10 |

## Notes on the run

- All 47 photographs passed the checks. Each covers its whole sheet, apart from at most 0.02 % of the area.
- After the shift, two of the report's 2000s points and one of its 1980s points lie outside the sheets. They are left out.
- The expected values use the later counts of table A.3. The observed scores use the points extracted from the report's figure.
- The second question uses the 1940s points that lie inside both photographs: 2,525 for 1998 to 2002 and 1,291 for 1985.
- The interval of the 1940s AUC on the 17 sheets differs from the protocol's in the second decimal, because the bootstrap samples are different.
- The protocol lists the limits of the comparison. The most important are that the report's later count may be more complete than its 1940s count and that precision is a lower bound.

[later_photos/results.json](later_photos/results.json) holds every estimate and the counts for each sheet.

## Next

Model 2 cannot be used to count small waters in later photographs: it misses more than three in four of those in the report. A count that spans the periods needs a model that has been tested on photographs from each of them. Whether training on later photographs would restore recall has not been tried.
