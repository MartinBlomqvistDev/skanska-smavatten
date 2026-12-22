# Model 2 results: small waters in the 1940s photos

Run following [model_protocol_v2.md](model_protocol_v2.md) with `config/model_v2.yaml`. The cross-validation folds, the final model and the test ran on a Mac Studio (MPS) on 2026-12-18. Training: `pipeline/06_train.py`. Cross-validation scoring: `pipeline/09_cross_validate.py`. Test: `pipeline/13_test.py`.

## Gating check for variant B

The relief band was sampled at the 1,570 vanished 1940s points inside the masks of the 23 development sheets and at as many random points. At the vanished points the band lies lower, with an AUC of 0.630. The protocol required at least 0.60, so variant B was trained. The median of each point's lowest relief within 15 m is -0.459 m at vanished points and -0.237 m at random points.

## Selection by cross-validation

Every development sheet was predicted by the fold model that had not trained on it. Both variants reached their highest macro F1 at threshold 0.15.

| Variant | Threshold | Macro F1 | Precision | Recall | F1 | Recall, vanished | Recall, surviving |
|---|---|---|---|---|---|---|---|
| A, photo | 0.15 | 0.363 | 0.447 | 0.485 | 0.465 | 0.492 | 0.461 |
| B, photo and relief | 0.15 | 0.353 | 0.439 | 0.478 | 0.457 | 0.475 | 0.486 |

Precision, recall and F1 are pooled over the 23 sheets. B was not selected. Its macro F1 is 0.009 lower than A's; the rule requires it to be at least 0.02 higher. B has the higher F1 on 9 of the 23 sheets; the rule requires at least 13. Its drop in recall on vanished points, 0.017, is within the limit of 0.02. Variant A at threshold 0.15 was retrained on all 23 development sheets and became model 2.

## Spread between training seeds

Protocol 2 trained each variant with one seed, 20261211. To see how much macro F1 moves when only the seed changes, variant A's four folds were trained with two more seeds on the same Mac Studio on 2026-12-22. The test sheets were not used. The seeds and the rule below were committed in `config/seed_spread.yaml` before the runs. Comparison: `pipeline/19_seed_spread.py`.

| Seed | Threshold | Macro F1 | Precision | Recall | F1 | Recall, vanished | Recall, surviving |
|---|---|---|---|---|---|---|---|
| 20261211 | 0.15 | 0.3627 | 0.447 | 0.485 | 0.465 | 0.492 | 0.461 |
| 20261212 | 0.15 | 0.3571 | 0.429 | 0.499 | 0.462 | 0.499 | 0.500 |
| 20261213 | 0.15 | 0.3655 | 0.447 | 0.486 | 0.466 | 0.489 | 0.472 |

Every seed reached its highest macro F1 at threshold 0.15. The mean macro F1 is 0.362 and the standard deviation 0.004. The largest difference between two seeds is 0.008. Runs on MPS also vary slightly with the same seed; the spread includes that. Three seeds give only a rough scale for the seed's effect.

F1 on a single sheet moves more. The gap between a sheet's highest and lowest F1 over the three seeds has a median of 0.027. The largest gap is 0.082, on 3D4d. The spread was not measured on the four test sheets, where model 2 and model 1 differ by 0.008 in macro F1.

Protocol 2's selection rule was also applied to every ordered pair of seeds, as if they were variants A and B. It never selects one seed over another. The difference of 0.009 between variants A and B is about as large as the largest difference between two of A's seeds. A difference of that size does not show that the relief band makes the model worse. The band gave no gain either, so the selection stands.

In the next protocol, each model is cross-validated with these three seeds. A new model is selected only if its mean macro F1 exceeds the current model's by more than a margin. The margin is the larger of protocol 2's 0.02 and the largest difference between two of A's seeds. With these results, it is 0.02.

## Test, run once

Model 2, model 1 and the baseline ran once on the four test sheets, with the same matching: a report point counts as found when a detection lies within 25 m of it, one detection per point. The test sheets use the frozen offset of (+15, -44) m. A 1940s point counts as surviving when the report has a 2000s point within 50 m of it.

| Method | Macro F1 | Detections | Found | Precision | Recall | Pooled F1 |
|---|---|---|---|---|---|---|
| Model 2 | 0.449 | 500 | 201 of 311 | 0.402 | 0.646 | 0.496 |
| Model 1 | 0.441 | 483 | 196 of 311 | 0.406 | 0.630 | 0.494 |
| Baseline | 0.108 | 336 | 44 of 311 | 0.131 | 0.141 | 0.136 |

Macro F1 is the primary metric: F1 per sheet, averaged over the four sheets. The other columns are pooled over the sheets.

Model 2, per sheet:

| Sheet | Report count | Detections | Count error | Found | Precision | Recall | F1 | Vanished found | Surviving found |
|---|---|---|---|---|---|---|---|---|---|
| 1D8h Kåseberga | 32 | 62 | +94 % | 21 | 0.339 | 0.656 | 0.447 | 19 of 28 | 2 of 4 |
| 1D9g Köpingebro | 57 | 102 | +79 % | 31 | 0.304 | 0.544 | 0.390 | 28 of 50 | 3 of 7 |
| 2C0h Alstad | 174 | 243 | +40 % | 123 | 0.506 | 0.707 | 0.590 | 90 of 129 | 33 of 45 |
| 2C1e Tygelsjö | 48 | 93 | +94 % | 26 | 0.280 | 0.542 | 0.369 | 25 of 46 | 1 of 2 |
| Pooled | 311 | 500 | +61 % | 201 | 0.402 | 0.646 | 0.496 | 162 of 253 | 39 of 58 |

Model 1, per sheet:

| Sheet | Report count | Detections | Count error | Found | Precision | Recall | F1 | Vanished found | Surviving found |
|---|---|---|---|---|---|---|---|---|---|
| 1D8h Kåseberga | 32 | 68 | +112 % | 20 | 0.294 | 0.625 | 0.400 | 18 of 28 | 2 of 4 |
| 1D9g Köpingebro | 57 | 113 | +98 % | 29 | 0.257 | 0.509 | 0.341 | 26 of 50 | 3 of 7 |
| 2C0h Alstad | 174 | 219 | +26 % | 120 | 0.548 | 0.690 | 0.611 | 89 of 129 | 31 of 45 |
| 2C1e Tygelsjö | 48 | 83 | +73 % | 27 | 0.325 | 0.562 | 0.412 | 26 of 46 | 1 of 2 |
| Pooled | 311 | 483 | +55 % | 196 | 0.406 | 0.630 | 0.494 | 159 of 253 | 37 of 58 |

Baseline, per sheet:

| Sheet | Report count | Detections | Count error | Found | Precision | Recall | F1 | Vanished found | Surviving found |
|---|---|---|---|---|---|---|---|---|---|
| 1D8h Kåseberga | 32 | 91 | +184 % | 1 | 0.011 | 0.031 | 0.016 | 1 of 28 | 0 of 4 |
| 1D9g Köpingebro | 57 | 34 | -40 % | 3 | 0.088 | 0.053 | 0.066 | 3 of 50 | 0 of 7 |
| 2C0h Alstad | 174 | 70 | -60 % | 31 | 0.443 | 0.178 | 0.254 | 25 of 129 | 6 of 45 |
| 2C1e Tygelsjö | 48 | 141 | +194 % | 9 | 0.064 | 0.188 | 0.095 | 8 of 46 | 1 of 2 |
| Pooled | 311 | 336 | +8 % | 44 | 0.131 | 0.141 | 0.136 | 37 of 253 | 7 of 58 |

Precision is a lower bound: a detection without a report point may be a small water the report does not have.

## Secondary evaluation

Model 2 also ran once on the former test sheets. They are no longer independent: protocol 2 was written after missed points on two of them had been inspected.

| Sheet | Report count | Detections | Count error | Found | Precision | Recall | F1 | Vanished found | Surviving found |
|---|---|---|---|---|---|---|---|---|---|
| 2D9h Tollarp | 67 | 83 | +24 % | 18 | 0.217 | 0.269 | 0.240 | 17 of 60 | 1 of 7 |
| 3D4g Vinslöv | 67 | 68 | +1 % | 18 | 0.265 | 0.269 | 0.267 | 18 of 58 | 0 of 9 |
| 3D6i Knislinge | 76 | 102 | +34 % | 24 | 0.235 | 0.316 | 0.270 | 20 of 66 | 4 of 10 |
| Pooled | 210 | 253 | +20 % | 60 | 0.237 | 0.286 | 0.259 | 55 of 184 | 5 of 26 |

Macro and pooled F1 are both 0.259. In its own test on these sheets, model 1 found 48 of the 210 points. Its pooled F1 there was 0.22 ([model_results.md](model_results.md)).

## Where the model works

Out-of-fold F1 of variant A at threshold 0.15 for each development sheet, against its forest share today in Lantmäteriet's Topografi 10. Nothing was selected on this.

| Sheet | Forest share | Report points | Detections | Found | F1 |
|---|---|---|---|---|---|
| 1C8h | 0.6 % | 52 | 110 | 34 | 0.420 |
| 1C8j | 0.9 % | 59 | 94 | 35 | 0.458 |
| 2C8g | 1.3 % | 143 | 165 | 88 | 0.571 |
| 2C6f | 2.4 % | 69 | 157 | 49 | 0.434 |
| 2C8i | 3.5 % | 223 | 224 | 172 | 0.770 |
| 2D0f | 4.7 % | 85 | 147 | 64 | 0.552 |
| 2D0g | 5.2 % | 37 | 92 | 19 | 0.295 |
| 2D7c | 6.1 % | 232 | 173 | 142 | 0.701 |
| 2C5i | 8.4 % | 130 | 118 | 79 | 0.637 |
| 2D0a | 13.3 % | 91 | 92 | 40 | 0.437 |
| 2D4a | 18.0 % | 61 | 71 | 28 | 0.424 |
| 2D5a | 26.9 % | 69 | 67 | 21 | 0.309 |
| 3E0b | 27.4 % | 17 | 49 | 1 | 0.030 |
| 2D4h | 30.4 % | 150 | 100 | 57 | 0.456 |
| 2C2i | 31.4 % | 165 | 147 | 57 | 0.365 |
| 3C4g | 38.9 % | 59 | 93 | 22 | 0.289 |
| 3C6g | 46.6 % | 38 | 62 | 5 | 0.100 |
| 2D3a | 58.8 % | 77 | 70 | 30 | 0.408 |
| 3D4d | 63.8 % | 67 | 30 | 15 | 0.309 |
| 3C6j | 74.1 % | 20 | 46 | 2 | 0.061 |
| 3C8h | 80.4 % | 54 | 22 | 5 | 0.132 |
| 3D4b | 87.2 % | 66 | 24 | 4 | 0.089 |
| 4E0a | 89.4 % | 40 | 23 | 3 | 0.095 |

The Spearman correlation between forest share and F1 over the 23 sheets is -0.72. For variant B it is -0.78.

## What the numbers show

Model 2 scores about the same as model 1 on the test sheets: macro F1 0.449 against 0.441. Model 2 has the higher F1 on 1D8h and 1D9g, model 1 on 2C0h and 2C1e. Since the protocol set no test for a difference between the two models, none is claimed.

Both models do far better on the test sheets than on the former test sheets, as the protocol expected. The test sheets are open farmland, with forest on 0 to 8 % of each; the former test sheets have 34 to 52 %. Across the development sheets, too, F1 falls as the forest share rises.

On the former test sheets, model 1's counts came within 9 to 12 % of the report's ([model_results.md](model_results.md)). On the new test sheets neither model comes close: model 2 makes 61 % more detections than the report counts; model 1 makes 55 % more. The baseline's total comes within 8 % of the report's. It finds 14 % of the report's points.

Recall is about the same for small waters that had vanished by the 2000s (162 of 253) as for those that survived (39 of 58).

![A window of test sheet 2C0h in the 1940s photograph and in today's orthophoto, with the report's 1940s points and model 2's detections](img/then_and_now.png)

The figure shows one 800 × 800 m window of test sheet 2C0h, near Alstad. `pipeline/14_then_and_now.py` chose it by a fixed rule. A window on a 250 m grid over the test sheets is eligible when:

- it lies wholly inside the sheet;
- no building in today's Topografi 10 touches it;
- forest covers 5 to 50 % of it;
- model 2 found at least one of its report points and missed at least one.

Of the windows, 143 pass the first two conditions and two pass all four. The rule takes the one whose share of points found lies closest to model 2's pooled recall on the test sheets, 0.646. Here model 2 found 5 of the 7 report points. None of the seven has a 2000s point in the report within 50 m.

All five of model 2's detections in this window lie on report points. Across the four test sheets, 299 of its 500 detections were not matched to a report point. At the window's west edge, beside one of the two missed points, the 1940s photograph shows a farmstead that is gone today.

## Survival by today's forest

A third model could be given a band from today's terrain model, which shows small waters that still exist and the hollows that others left. `pipeline/18_woodland_survival.py` compares the report's 1940s and 2000s points on the 23 development sheets, to see how far the later waters overlap the 1940s count. A 1940s point survives when its sheet has a 2000s point within 50 m. A 2000s point is new when its sheet has no 1940s point within 50 m. The forest classes are those of the [visibility check](visibility_protocol.md): the forest share in Topografi 10 within 30 m of the point is below 10 % (open), at least 75 % (woodland) or in between (edge).

In the report's figure, the 2000s points lie about 6 m east and 16 m south of the 1940s points for the same water. This is the median over the 410 pairs of points that are each other's nearest within 50 m. The step moves the 2000s points back by that distance before it counts.

| Today | 1940s points | Surviving | By chance | 2000s points | New |
|---|---|---|---|---|---|
| Open | 1258 | 269 (21 %, 19 to 24 %) | 24 | 634 | 371 (59 %, 55 to 62 %) |
| Edge | 389 | 147 (38 %, 33 to 43 %) | 12 | 348 | 197 (57 %, 51 to 62 %) |
| Woodland | 357 | 26 (7 %, 5 to 10 %) | 7 | 100 | 77 (77 %, 68 to 84 %) |
| All | 2004 | 442 (22 %, 20 to 24 %) | 44 | 1082 | 645 (60 %, 57 to 62 %) |

The ranges are 95 % Wilson intervals. They treat the points as independent, but the points lie clustered on 23 sheets. The column "By chance" is the number of 1940s points that still have a 2000s point within 50 m when each sheet's 2000s points are moved 150, 250 or 400 m, as a mean over eight directions.

In today's woodland, 26 of the 357 points of the 1940s have a 2000s point within 50 m. About 7 would have one by chance. Of the 100 points that the report has there in the 2000s, 77 have no 1940s point nearby. If a model found those 77 in today's terrain, they would be scored as false detections against the 1940s points.

The surviving share may be too low in woodland. The report counted the 2000s in orthophotos taken from May to September. Its field visit went to one sheet and checked only small waters that were already mapped. A small water that trees have since grown over may still be there without a point. The report's points cannot tell such a water from one that is gone. Today's terrain model might.

The share of new points may be too high. According to the report (p. 44), small waters are considerably easier to find in the photographs of the 2000s than in those of the 1940s. Some of the new ones may therefore have been missed in the 1940s.

Protocol 2 assumed that both epochs were printed with the same offset. The cross-validation and the test therefore compared the points as printed. On the development sheets, 434 points survive as printed and 442 with the correction. Variant B failed two conditions that do not use survival, so the selection stands.

## Visibility of the missed points

The forest share is measured on today's land cover. Land that is forest now may have been open in the 1940s, so the share does not say what the photograph shows at a missed point. In the visibility check, Claude Opus 5.5 rated 150 missed points in the photograph itself. In today's woodland, it rated 6 of 50 as visible, in open land 14 of 50 and at forest edges 18 of 50 ([visibility_results.md](visibility_results.md)).
