# Model 3: results

Run on 2026-12-23 for issue #47, following [model_protocol_v3.md](model_protocol_v3.md) with `config/model_v3.yaml`. No rule changed after training started. Training: `pipeline/22_train_periods.py`. Comparison: `pipeline/24_compare_periods.py`, merged before any result of model C had been read. All figures are in [model3/comparison.json](model3/comparison.json).

Model A is the recipe of model 2, trained on the 1940s photographs alone. Model C is the same network trained on photographs from the 1940s, 1985 and 1998 to 2002. Both were cross-validated on the 23 development sheets with three seeds. Every result below comes from sheets that the model was not trained on and is a mean over the seeds, unless a seed is named.

## Result

**Model C is selected.** In the photographs from 1998 to 2002 its macro F1 is 0.313, against 0.260 for A. In the 1940s photographs the two score about the same.

**C cannot be used to follow the change in the number of small waters.** It finds 47 % of the report's waters in the 1940s photographs and 27 % in the later ones. The protocol requires the later recall to be at least 0.8 times the earlier one. It is 0.57 times.

| Condition | Value | Limit | Holds |
|---|---|---|---|
| Selection: macro F1, 1998 to 2002 | 0.313 | above 0.2805 | Yes |
| Selection: macro F1, 1940s | 0.364 | at least 0.3418 | Yes |
| Change: AUC, 1998 to 2002 | 0.844 (0.804 to 0.874) | interval above 0.5 | Yes |
| Change: that AUC minus the one in the 1940s photographs | 0.379 (0.339 to 0.413) | interval above 0 | Yes |
| Change: recall, 1998 to 2002 divided by 1940s | 0.57 | 0.8 to 1.25 | No |

## The two models

| Photographs | Sheets | Macro F1, A | Macro F1, C | C minus A, 95 % interval | C higher on |
|---|---|---|---|---|---|
| 1940s | 23 | 0.362 | 0.364 | +0.003 (-0.006 to 0.012) | 11 of 23 |
| 1998 to 2002 | 23 | 0.260 | 0.313 | +0.053 (0.026 to 0.083) | 19 of 23 |
| 1985 | 12 | 0.229 | 0.258 | +0.029 (0.009 to 0.052) | 7 of 12 |

| Photographs | Model | Report points | Detections | Found | Precision | Recall |
|---|---|---|---|---|---|---|
| 1940s | A | 2,004 | 2,227 | 982 | 44 % | 49 % |
| 1940s | C | 2,004 | 2,016 | 944 | 47 % | 47 % |
| 1998 to 2002 | A | 1,082 | 876 | 276 | 32 % | 26 % |
| 1998 to 2002 | C | 1,082 | 614 | 288 | 47 % | 27 % |
| 1985 | A | 413 | 494 | 123 | 25 % | 30 % |
| 1985 | C | 413 | 310 | 108 | 35 % | 26 % |

The gain in the later photographs comes mostly from precision. C makes 325 detections there without a report point, against 600 for A. It finds 288 of the 1,082 report points, against 276. That small increase comes from one sheet, 2C2i, where C finds 34 of 153 points and A 12. On the other 22 sheets together C finds 254 points and A 264. This breakdown was made after the results were known.

An unchanged model would be expected to score 0.289 in the later photographs, or 0.250 with the adjustment for larger waters. C is above both values. A lies between them.

The threshold is 0.15 for both models and all seeds. In the later photographs, each seed of C scores above every seed of A:

| Seed | A, 1940s | C, 1940s | A, 1998 to 2002 | C, 1998 to 2002 |
|---|---|---|---|---|
| 20261211 | 0.363 | 0.367 | 0.247 | 0.303 |
| 20261212 | 0.357 | 0.362 | 0.265 | 0.308 |
| 20261213 | 0.366 | 0.365 | 0.268 | 0.329 |

The photographs from 1985 cover 12 of the sheets. The protocol makes no claim for that period.

## Change over time

| From the 1940s to the 2000s | Change |
|---|---|
| The report's points | -46.0 % |
| Average change on the training folds, applied to each held-out sheet | -45.9 % |
| Detections, A | -60.7 % |
| Detections, C | -69.5 % |

C's detections fall more than the report's count. Its precision is 47 % in both periods, so the extra fall comes from the lower recall. At the threshold candidates next to 0.15, the fall is between 52 and 82 %.

The heatmap tells remaining waters from vanished ones. Compared within the same sheet and forest class, a 1940s water that remains has a higher heatmap value in the later photograph than one that is gone in about 84 pairs of 100. For A it is about 80. In the 1940s photographs neither model shows this difference (AUC 0.47 for both).

For each sheet, the change in C's detections has a Spearman correlation of 0.44 with the change in the report's count. The interval, -0.003 to 0.760, just includes 0. For A the correlation is 0.16 (-0.27 to 0.55).

## Woodland, and waters that are gone

Recall by today's land cover:

| Today | 1940s points | A | C | 2000s points | A | C |
|---|---|---|---|---|---|---|
| Open land | 1,258 | 61 % | 59 % | 642 | 31 % | 33 % |
| Forest edge | 389 | 38 % | 37 % | 343 | 18 % | 20 % |
| Woodland | 357 | 17 % | 15 % | 97 | 15 % | 9 % |

Later photographs did not help in woodland. In the 1998 to 2002 photographs C finds about 9 of the 97 woodland points and A about 15. The source for woodland remains open.

Training on later photographs could have shifted C towards waters that still exist. Recall in the 1940s photographs shows no such shift. For C it is 45 % for the 442 points that survive and 48 % for the 1,562 that are gone. For A it is 47 % and 50 %. Survival follows the rule in the [protocol for later photographs](later_photos_protocol.md), which corrects for the print offset. The tables for model 2 used the points as printed, so their figures differ slightly.

## Limits

- The threshold and the model were chosen on the same 23 sheets that are reported here. The gain may be smaller on other sheets.
- C was trained on the report's points from the later periods. It may have learned which waters the report tends to count there, besides how they look. The cross-validation cannot separate the two.
- C saw about half as many chips from the 1940s photographs as A did. Its recall there is two percentage points lower and its precision three points higher. The protocol cannot say which part of this comes from the chips.
- Precision is a lower bound, since a detection without a report point may be a small water that the report does not have.

## Test sheets in Skåne

The final models were scored once on the test sheets, on 2026-12-23. C was trained on all 23 development sheets with each of the three seeds, and A likewise. Every model used the threshold chosen in the cross-validation, 0.15. The results of model 2 on these sheets were known when the protocol was written, so this is not an independent test. It does not change the selection.

C does not score below A in the 1940s photographs or in the later ones. The four test sheets, as means over the seeds:

| Photographs | Sheets | Macro F1, A | Macro F1, C | Precision, A | Precision, C | Recall, A | Recall, C |
|---|---|---|---|---|---|---|---|
| 1940s | 4 | 0.443 | 0.458 | 40 % | 43 % | 63 % | 61 % |
| 1998 to 2002 | 4 | 0.213 | 0.264 | 28 % | 44 % | 21 % | 23 % |
| 1985 | 2 | 0.194 | 0.203 | 19 % | 36 % | 17 % | 13 % |

The three former test sheets have more woodland and are reported apart. There C scores below A in the 1940s photographs and in those from 1998 to 2002:

| Photographs | Sheets | Macro F1, A | Macro F1, C | Precision, A | Precision, C | Recall, A | Recall, C |
|---|---|---|---|---|---|---|---|
| 1940s | 3 | 0.263 | 0.219 | 24 % | 22 % | 29 % | 21 % |
| 1998 to 2002 | 3 | 0.159 | 0.143 | 18 % | 24 % | 12 % | 10 % |
| 1985 | 3 | 0.129 | 0.144 | 11 % | 18 % | 14 % | 12 % |

Step: `pipeline/25_test_skane.py`. All figures are in [model3/test_skane.json](model3/test_skane.json).

## Halland

The test in Halland was not run, although the protocol planned it. The project ends with a map of Skåne from the 1940s. The test uses photographs from 1996 and counts per sheet without positions, so it would not have shown how good that map is. No model was run on the Halland photographs before this decision.

## Each sheet in the cross-validation

Means over the three seeds. Detections and found points are rounded to whole numbers.

Photographs from 1998 to 2002:

| Sheet | Report points | Detections, A | Detections, C | Found, A | Found, C | F1, A | F1, C |
|---|---|---|---|---|---|---|---|
| 1C8h | 14 | 17 | 13 | 3 | 3 | 0.17 | 0.23 |
| 1C8j | 21 | 43 | 19 | 9 | 7 | 0.28 | 0.33 |
| 2C2i | 153 | 30 | 47 | 12 | 34 | 0.13 | 0.34 |
| 2C5i | 54 | 11 | 13 | 6 | 9 | 0.18 | 0.26 |
| 2C6f | 37 | 38 | 29 | 13 | 14 | 0.35 | 0.43 |
| 2C8g | 78 | 65 | 47 | 33 | 29 | 0.47 | 0.46 |
| 2C8i | 45 | 52 | 36 | 21 | 19 | 0.43 | 0.48 |
| 2D0a | 48 | 42 | 26 | 15 | 14 | 0.34 | 0.38 |
| 2D0f | 64 | 62 | 36 | 21 | 20 | 0.33 | 0.41 |
| 2D0g | 38 | 40 | 28 | 13 | 12 | 0.33 | 0.35 |
| 2D3a | 35 | 24 | 14 | 3 | 5 | 0.10 | 0.21 |
| 2D4a | 38 | 11 | 16 | 3 | 8 | 0.11 | 0.31 |
| 2D4h | 48 | 38 | 27 | 16 | 14 | 0.37 | 0.37 |
| 2D5a | 56 | 24 | 24 | 10 | 12 | 0.25 | 0.29 |
| 2D7c | 61 | 73 | 46 | 38 | 33 | 0.57 | 0.62 |
| 3C4g | 47 | 51 | 23 | 8 | 6 | 0.16 | 0.17 |
| 3C6g | 22 | 75 | 51 | 3 | 4 | 0.07 | 0.11 |
| 3C6j | 26 | 14 | 19 | 5 | 7 | 0.25 | 0.30 |
| 3C8h | 52 | 36 | 18 | 11 | 7 | 0.26 | 0.21 |
| 3D4b | 45 | 20 | 11 | 10 | 6 | 0.30 | 0.21 |
| 3D4d | 66 | 34 | 26 | 20 | 18 | 0.40 | 0.38 |
| 3E0b | 4 | 63 | 33 | 2 | 2 | 0.06 | 0.11 |
| 4E0a | 30 | 11 | 12 | 2 | 5 | 0.08 | 0.26 |

1940s photographs:

| Sheet | Report points | Detections, A | Detections, C | Found, A | Found, C | F1, A | F1, C |
|---|---|---|---|---|---|---|---|
| 1C8h | 52 | 110 | 95 | 34 | 32 | 0.42 | 0.44 |
| 1C8j | 59 | 96 | 83 | 35 | 31 | 0.45 | 0.44 |
| 2C2i | 165 | 164 | 167 | 62 | 70 | 0.38 | 0.42 |
| 2C5i | 130 | 131 | 121 | 82 | 77 | 0.63 | 0.62 |
| 2C6f | 69 | 154 | 142 | 48 | 48 | 0.43 | 0.45 |
| 2C8g | 143 | 175 | 166 | 91 | 82 | 0.57 | 0.53 |
| 2C8i | 223 | 217 | 213 | 170 | 162 | 0.77 | 0.74 |
| 2D0a | 91 | 100 | 86 | 44 | 39 | 0.46 | 0.44 |
| 2D0f | 85 | 147 | 124 | 64 | 64 | 0.55 | 0.62 |
| 2D0g | 37 | 102 | 100 | 21 | 20 | 0.30 | 0.29 |
| 2D3a | 77 | 72 | 51 | 29 | 26 | 0.39 | 0.41 |
| 2D4a | 61 | 77 | 77 | 27 | 27 | 0.40 | 0.39 |
| 2D4h | 150 | 104 | 101 | 58 | 57 | 0.46 | 0.45 |
| 2D5a | 69 | 74 | 67 | 22 | 21 | 0.31 | 0.31 |
| 2D7c | 232 | 168 | 159 | 140 | 137 | 0.70 | 0.70 |
| 3C4g | 59 | 86 | 67 | 21 | 18 | 0.28 | 0.29 |
| 3C6g | 38 | 67 | 61 | 5 | 5 | 0.09 | 0.10 |
| 3C6j | 20 | 48 | 41 | 3 | 3 | 0.09 | 0.11 |
| 3C8h | 54 | 21 | 14 | 5 | 4 | 0.14 | 0.13 |
| 3D4b | 66 | 26 | 19 | 4 | 4 | 0.09 | 0.09 |
| 3D4d | 67 | 31 | 28 | 13 | 12 | 0.26 | 0.25 |
| 3E0b | 17 | 31 | 11 | 1 | 1 | 0.04 | 0.07 |
| 4E0a | 40 | 26 | 22 | 3 | 3 | 0.10 | 0.09 |

Photographs from 1985:

| Sheet | Report points | Detections, A | Detections, C | Found, A | Found, C | F1, A | F1, C |
|---|---|---|---|---|---|---|---|
| 2D0a | 42 | 61 | 41 | 16 | 12 | 0.31 | 0.30 |
| 2D0f | 42 | 65 | 36 | 15 | 14 | 0.29 | 0.35 |
| 2D0g | 28 | 29 | 20 | 8 | 9 | 0.27 | 0.38 |
| 2D3a | 30 | 43 | 24 | 9 | 8 | 0.25 | 0.31 |
| 2D4a | 36 | 30 | 27 | 8 | 8 | 0.25 | 0.26 |
| 2D4h | 43 | 69 | 41 | 9 | 7 | 0.16 | 0.16 |
| 2D5a | 52 | 44 | 34 | 16 | 15 | 0.33 | 0.34 |
| 2D7c | 40 | 90 | 55 | 32 | 27 | 0.49 | 0.56 |
| 3D4b | 32 | 18 | 7 | 5 | 4 | 0.20 | 0.20 |
| 3D4d | 39 | 32 | 19 | 4 | 3 | 0.11 | 0.10 |
| 3E0b | 5 | 11 | 5 | 0 | 0 | 0.00 | 0.00 |
| 4E0a | 24 | 3 | 3 | 1 | 2 | 0.10 | 0.14 |

## Each test sheet and seed

The seeds are 20261211, 20261212 and 20261213. The first four sheets are the test sheets, the last three the former ones.

| Sheet | Photographs | Report points | F1, A, by seed | F1, C, by seed |
|---|---|---|---|---|
| 1D8h | 1940s | 32 | 0.45, 0.37, 0.41 | 0.43, 0.46, 0.45 |
| 1D8h | 1998 to 2002 | 15 | 0.23, 0.23, 0.20 | 0.36, 0.36, 0.30 |
| 1D8h | 1985 | 19 | 0.20, 0.25, 0.30 | 0.22, 0.21, 0.31 |
| 1D9g | 1940s | 57 | 0.39, 0.38, 0.37 | 0.39, 0.42, 0.40 |
| 1D9g | 1998 to 2002 | 42 | 0.22, 0.24, 0.26 | 0.27, 0.25, 0.22 |
| 1D9g | 1985 | 36 | 0.16, 0.12, 0.13 | 0.16, 0.18, 0.14 |
| 2C0h | 1940s | 174 | 0.59, 0.58, 0.60 | 0.59, 0.58, 0.58 |
| 2C0h | 1998 to 2002 | 131 | 0.25, 0.29, 0.27 | 0.32, 0.36, 0.35 |
| 2C1e | 1940s | 48 | 0.37, 0.39, 0.42 | 0.39, 0.40, 0.38 |
| 2C1e | 1998 to 2002 | 16 | 0.10, 0.15, 0.11 | 0.13, 0.12, 0.12 |
| 2D9h | 1940s | 67 | 0.24, 0.27, 0.29 | 0.23, 0.22, 0.23 |
| 2D9h | 1998 to 2002 | 30 | 0.18, 0.29, 0.22 | 0.20, 0.27, 0.20 |
| 2D9h | 1985 | 29 | 0.23, 0.19, 0.23 | 0.27, 0.26, 0.25 |
| 3D4g | 1940s | 67 | 0.27, 0.28, 0.24 | 0.20, 0.21, 0.28 |
| 3D4g | 1998 to 2002 | 38 | 0.14, 0.13, 0.17 | 0.09, 0.08, 0.12 |
| 3D4g | 1985 | 28 | 0.08, 0.07, 0.08 | 0.17, 0.09, 0.10 |
| 3D6i | 1940s | 76 | 0.27, 0.25, 0.27 | 0.21, 0.17, 0.22 |
| 3D6i | 1998 to 2002 | 46 | 0.07, 0.14, 0.09 | 0.12, 0.11, 0.12 |
| 3D6i | 1985 | 28 | 0.07, 0.09, 0.11 | 0.09, 0.04, 0.04 |
