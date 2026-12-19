# Model results: small waters in the 1940s photos

Run 2026-12-17 with `config/model.yaml` on a laptop CPU, following [model_protocol.md](model_protocol.md). Training: `pipeline/06_train.py`. Test: `pipeline/07_test.py`.

## Selection on validation

The best validation F1 came at epoch 27 with a threshold of 0.15: 431 detections, 445 report points, 240 matched. Precision 0.557, recall 0.539, F1 0.548. The figure is pooled over the four validation sheets, as the protocol says.

## Test, run once

A report point counts as found when a detection lies within 25 m of it, one detection per point. Test sheets use the frozen offset of (+15, -44) m.

| Sheet | Report count | Detections | Count error | Matched | Precision | Recall | F1 | Baseline detections | Baseline points found |
|---|---|---|---|---|---|---|---|---|---|
| 2D9h Tollarp | 67 | 75 | +12 % | 15 | 0.20 | 0.22 | 0.21 | 15 | 2 |
| 3D4g Vinslöv | 67 | 73 | +9 % | 16 | 0.22 | 0.24 | 0.23 | 5 | 3 |
| 3D6i Knislinge | 76 | 83 | +9 % | 17 | 0.20 | 0.22 | 0.21 | 21 | 3 |
| Pooled | 210 | 231 | +10 % | 48 | 0.21 | 0.23 | 0.22 | 41 | 8 |

Precision is a lower bound: a detection without a report point may be a small water the report does not have.

![Test sheet 2D9h with the report's points and the model's detections, and the share of report points found on each test sheet](img/test_results.png)

*Left: test sheet 2D9h (Tollarp, 5 × 5 km) with the report's 1940s points, found or missed, and the model's detections. Right: the share of report points found on each test sheet. The baseline was tuned on 2D9h and run once on 3D4g and 3D6i.*

## What the numbers show

The count per sheet comes within 9 to 12 % of the report on all three test sheets. This does not mean the model finds the report's small waters. Only about one detection in five lies on a report point. The count lands close because the chosen threshold gave about as many detections as report points on validation (431 against 445), which is where F1 tends to peak.

The baseline found 3 to 4 % of the report points per sheet; the model finds 22 to 24 %. The baseline could at most have reached the report points that had a dark candidate within 25 m: 18 to 23 per sheet. The model finds 15 to 17.

Test F1 is 0.22 and validation F1 was 0.55. The gap comes from the validation pool. Scored one by one at the chosen epoch and threshold, 2C8i gives 0.77 and the other three validation sheets 0.41, 0.11 and 0.04. 2C8i holds half of the validation points. The per-sheet breakdown was computed after the test run. It changes neither the selection nor the test figures.

The misses are not a position error. Widening the match radius from 25 to 60 m adds no match on 2D9h, one on 3D4g and two on 3D6i.

## What the photographs show

These notes come from looking at ten random detections without a report point, ten missed report points and ten matches on 2D9h and on 3D6i. Nothing in them was counted.

Nearly all matches are isolated dark clumps in open fields: the tree-ringed field pond described in [baseline_results.md](baseline_results.md).

Detections without a report point look much the same. They are small dark clumps in fields, along field edges and in farmyards. Some may be small waters missing from the report, others bushes or groups of trees. The photograph alone does not tell them apart.

Missed report points sit mostly in woodland, along forest edges, on wet ground and among buildings. Some are larger waters. The model mainly finds field ponds.

## Next

A second model gets its own protocol before it is trained. Two changes follow from this run. The epoch should be chosen on the mean of per-sheet F1, so that one dense sheet cannot decide it. The model could also get more than the photograph to go on, such as Lantmäteriet's elevation model.
