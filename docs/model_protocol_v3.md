# Model protocol 3: training on photographs from three periods

Written 2026-12-23, before any third model was trained and before any photograph of Halland was read. Of those photographs, only the catalogue entries had been seen. Configuration: `config/model_v3.yaml`.

## Question

Model 2 was trained on the 1940s photographs alone. On the 23 development sheets it finds 972 of the report's 2,004 small waters in the 1940s photographs (49 %). In the photographs from 1998 to 2002 it finds 265 of 1,082 (24 %). Results for all sheets are in [later_photos_results.md](later_photos_results.md).

This protocol asks two questions:

1. Does training on photographs from three periods improve the results in the later photographs without a loss in the 1940s ones?
2. Is the resulting model good enough to follow the change in the number of small waters?

The first question decides which model is selected. Being selected does not mean that a model is good enough to follow the change.

## Data

| Period | Photographs | Development sheets | Report points on them |
|---|---|---|---|
| 1940s | 1938 to 1947 | 23 | 2,004 |
| 1980s | 1985 | 12 | 413 |
| 2000s | 1998 to 2002 | 23 | 1,082 |

The photographs, offsets and masks are those of [protocol 2](model_protocol_v2.md) and of the [protocol for later photographs](later_photos_protocol.md). The folds are those of protocol 2. All photographs of a sheet belong to the same fold, so a model is never trained on report points from a sheet that it is scored on.

## Models

**A, 1940s photographs.** Model 2's recipe. It has already been cross-validated with three seeds.

**C, three periods.** The same network and training settings, trained on the photographs from all three periods. The letter B belongs to protocol 2's relief variant.

Chips are drawn as before. Half are centred near a report point. Every point has the same chance, whatever its period. The other half are drawn by first choosing a photograph and then a position in it. Between 46 and 50 % of C's chips come from the 1940s photographs, depending on the fold. The number of chips and epochs is unchanged, so C sees about half as many 1940s chips as A. A loss in the 1940s photographs could come from that. This protocol cannot separate the two causes.

Only this recipe is tried. Both models are cross-validated with the seeds 20261211, 20261212 and 20261213.

## Threshold

Each model and seed gets one threshold for all periods: the candidate with the highest mean of macro F1 in the 1940s photographs and macro F1 in the 2000s photographs. The candidates are those of protocol 2. On a tie the lower one is taken.

With one threshold per period, a change in the count could come from the thresholds. A single threshold does not rule this out, since the heatmap values may differ between periods. The change in the count is therefore also reported at the candidates just below and just above the chosen one.

## Selection

A's stored results give 0.15 for all three seeds under this rule. Its macro F1, as a mean over the seeds, is 0.362 in the 1940s photographs and 0.260 in the 2000s ones.

C is selected only if both conditions hold, as means over the three seeds:

1. Macro F1 in the 2000s photographs is above 0.2805. This is A's value plus a margin of 0.0204.
2. Macro F1 in the 1940s photographs is at least 0.3418. This is A's value minus 0.02.

The margin follows the rule set with the seed comparison ([model_results_v2.md](model_results_v2.md)): the larger of 0.02 and the largest difference between two of A's three seeds. That rule was set for the 1940s photographs. Here it is applied to the 2000s ones, where the seeds differ more.

In every other case A is kept. The results of both models are reported whatever the outcome.

An unchanged model would be expected to score 0.289 in the 2000s photographs of these sheets, or 0.250 with the adjustment for larger waters. The expected values are calculated as in the protocol for later photographs. C is reported against both values.

Also reported, without effect on the selection:

- a 95 % interval for the difference between C and A in each period, from drawing whole sheets 10,000 times
- the number of sheets where C has the higher F1
- recall on surviving and on vanished 1940s points, since C may shift towards waters that still exist
- the results in the photographs from 1985. No threshold or model is chosen on them. No claim is made for that period.

## Change over time

C is trained on the report's points from each period, so it can learn the average decline from its training sheets. The size of that effect can be estimated. The average change on the training folds, applied to the 1940s count of each held-out sheet, gives a total change of -45.9 %. The report has -46.0 % on the same sheets. A total change close to the report's is therefore reported beside this figure and never as a measured change.

C is said to follow the change on the development sheets only if it is selected and these three conditions hold, as means over the seeds:

1. The AUC between remaining and vanished 1940s points in the 2000s photographs has a 95 % interval above 0.5.
2. The difference between that AUC and the one in the 1940s photographs has an interval above 0.
3. Pooled recall in the 2000s photographs is between 0.8 and 1.25 times the recall in the 1940s ones. For A the ratio is 0.52.

The AUC is calculated as in the protocol for later photographs, within sheet and forest class. For each sheet, the change is reported as log((later detections + 0.5) / (earlier detections + 0.5)) with its Spearman correlation against the same measure of the report's counts. The correlation for A's first seed is 0.17.

## Test sheets in Skåne

All 30 sheets of the report have been used. A's results on the four test sheets of protocol 2 (1D8h, 1D9g, 2C0h, 2C1e) were known when this protocol was written. These sheets are not an independent test.

If C is selected, it is trained on all 23 development sheets with each of the three seeds. A is trained with the two seeds it lacks. Each final model uses the threshold chosen for its model and seed. Both are scored on the four sheets in all their photographs. The former test sheets 2D9h, 3D4g and 3D6i are scored as well and reported apart. The result is given for each sheet and seed. It does not change the selection. If C scores below A in either period, that is stated beside the selection.

If C is not selected, no final models are trained.

## Test in Halland

Länsstyrelsen i Hallands län counted marl pits on 73 map sheets of 5 × 5 km in aerial photographs from 1996. It compared them with its count from 1978, which was based on the economic map ([report 2000:17](https://www.lansstyrelsen.se/download/18.68fbc90d193243b379e495b7/1732529220087/2000:17%20-%20Milj%C3%B6%C3%B6vervakning%20i%20Hallands%20l%C3%A4n%201999.pdf), pages 9 to 11). The 1996 count is 2,602 and includes newly dug small waters comparable to marl pits. No model of this project has been run in Halland.

**Counts.** The report prints the counts for each sheet as bars in its figure 3. They were read from the vector graphics of the PDF. The sums equal the report's four totals: 3,699 in 1978, 2,602 in 1996, a decrease of 1,243 on some sheets and an increase of 146 on others. The counts are in `config/halland_counts.csv`.

**Photographs.** Lantmäteriet's historical orthophotos, black and white with 1 m pixels, one file per sheet: 1996 for 72 sheets and 1995 for 6B0g. They are prepared and checked as in the protocol for later photographs.

**Limits.** The report gives no positions. The test can show whether the model ranks the sheets as the county did. It cannot show that the model finds the same waters. The county counted marl pits and comparable waters, while the models look for small waters of every kind.

**Measure.** The test is run once if C is selected. Otherwise the 73 sheets stay unused. C and A are run with their three final models each. For each model, the number of detections per sheet is compared with the 1996 count by Spearman correlation, as a mean over the seeds. Only detections on land inside Halland count. Part of the land on 4C1e and 4C2e lies in Skåne. The report does not say whether that part was counted. The correlations without these two sheets are also reported.

**Readings.** Intervals are 95 %, from drawing whole sheets 10,000 times.

- C ranks the sheets better than A if the interval of the difference in correlation lies above 0.
- C follows the county's counts if the interval of its correlation lies above 0.31. The land area of a sheet inside Halland has a correlation of 0.31 with the count, without any photograph. With 73 sheets, C needs a correlation of about 0.5.

For comparison, model 2's detections have a correlation of 0.68 with the report's counts on the 30 sheets in Skåne in the 1940s photographs. In the 2000s ones it is 0.23.

The total number of detections is reported beside the county's total. A close total is not reported as the model finding the marl pits.

## Woodland

No source is added for woodland. This departs from the visibility check, which says that a third model needs another source there ([visibility_results.md](visibility_results.md)). This protocol changes one thing, the training photographs. The source for woodland remains open.

The woodland points still count in every score. On the development sheets, 357 of the 2,004 points from the 1940s lie in today's woodland (18 %). Recall is reported apart for open land, forest edge and woodland.

## Limits

- The report's later counts may be more complete than its 1940s count, which would affect the comparison between periods.
- The report counted the 1980s in infrared photographs from 1984 to 1988. The photographs used here are from 1985, so some labels for that period may be wrong.
- Precision is a lower bound: a detection without a report point may be a small water the report does not have.
- Three seeds give a rough scale for the effect of the seed.
- The four test sheets are open farmland, with 0 to 8 % forest. One of them, 2C0h, holds 174 of their 311 points from the 1940s.

## Running

Training runs at night on a Mac Studio (PyTorch, MPS). One fold takes about 14 minutes, so the cross-validation of C takes about three hours. The final models are five more runs. The device of every training run and prediction is logged.

The photographs stay on local machines. No crop of the later photographs or of those from Halland is published.
