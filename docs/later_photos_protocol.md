# Protocol: model 2 on later photographs

Written 2026-12-22 for issue #13, before any of the later photographs was read. Only their catalogue entries had been seen. Configuration: `config/later_photos.yaml`.

## Questions

The 2005 report counted small waters in photographs from three periods. On its 30 sheets it has 2,529 in the 1940s, 1,143 in the 1980s and 1,400 in the 2000s (table A.3). Model 2 was trained on the 1940s photographs alone. This test runs it unchanged on later photographs of the same sheets and asks two questions:

1. Does the model find the report's small waters in later photographs?
2. Does it tell the 1940s waters that remain from those that are gone?

## Photographs

The photographs are Lantmäteriet's historical orthophotos (Ortofoto Nedladdning). They are black and white, and each file covers one 5 × 5 km sheet of the grid that the report uses.

| Period | Flight year | Pixel | Sheets | Report count on these sheets | Role |
|---|---|---|---|---|---|
| 2000s | 1998 to 2002, one year per sheet | 1 m | 30 | 1,400 | Main test |
| 1980s | 1985 | 0.5 m | 17 | 553 | Secondary |

**2000s.** The report counted the 2000s in black-and-white orthophotos from 1998 to 2002 (p. 19). Lantmäteriet's catalogue has exactly one such orthophoto from those years for each of the 30 sheets. They are probably the photographs that the report used. The report does not give the year of each sheet, so this cannot be confirmed.

**1980s.** The report counted the 1980s in infrared photographs from 1984 to 1988 (p. 19; the data list on p. 54 says 1984 to 1986). It calls infrared photographs easier to interpret (p. 44). The 1985 orthophotos are other photographs, taken on 17 to 20 May according to the catalogue. They are missing for the 13 sheets in western Skåne (index squares 1C, 2C and 3C). Two of protocol 2's four test sheets, 2C0h and 2C1e, are among those 13.

The 17 sheets are not a random sample of the 30. On them, the report's count falls by 57 % from the 1940s to the 1980s and then rises by 27 % to the 2000s. On all 30 sheets it falls by 55 % and rises by 22 %.

Orthophotos from other years are not used. The report has no count for the years 1956 to 1978. The orthophotos from 1994 to 1997 and from 2004 lie outside the years of its photographs.

Each orthophoto is resampled from RT90 to the grid of the sheet's 1940s photograph, which has 1 m pixels in SWEREF 99 TM. The 1 m files are resampled bilinearly and the 0.5 m files by averaging. The 128 m margin around a sheet comes from the neighbouring orthophotos of the same period, from the nearest year and, on a tie, the earlier one. Where no neighbour exists, the margin is left empty. The model scales each chip to zero mean and unit variance, as in training. No other adjustment of contrast is made.

The code treats grey value 0 as missing photograph. Black water could have that value in the later files. The covered area is therefore taken from each file's extent and its own mark for missing data, and covered pixels with value 0 are set to 1. Report points outside the covered area are left out. The share of each sheet that is covered is reported.

**Added 2026-12-22, after the photographs had been read and before any prediction.** In the 2000s photographs of 1D8h and 3E0b, strips of the margin have grey level 0 without being marked as missing. They lie outside the sheets, where the neighbouring photographs end. The model would read them as black ground. A connected area of grey level 0 of at least 1 ha is therefore treated as missing photograph. No sheet has such an area inside it. Only the size and position of the areas with value 0 were examined.

## Model

Model 2 is variant A of [protocol 2](model_protocol_v2.md) at threshold 0.15. Detections are peaks at least 15 m apart. Nothing is trained or tuned on the later photographs.

A model may recognise a place that it was trained on, even in a later photograph. Each of the 23 development sheets is therefore predicted by the fold model that was trained without it. The four test sheets and the three former test sheets are predicted by the final model, which was trained on none of them.

The predictions run on the CPU of one laptop. The 1940s heatmaps used for comparison were made on a Mac Studio (MPS). On 2C1e the two devices differ by at most 0.0002 in the heatmap and give the same 93 detections.

## Positions

The report's points are read from a printed figure and must be shifted to fit a map. The shift used so far fits them to the 1940s photographs, whose own positions are less exact. For the later orthophotos, the shift is measured against today's water in Lantmäteriet's Topografi 10, on the 23 development sheets. Water surfaces of at most 5 ha are used, each represented by its centroid.

A printed point and a centroid form a pair when they are each other's nearest within 50 m. The points are moved by the pairs' median shift, starting from zero, until the shift stops changing.

| Report points | East | North | Pairs | Median distance after the shift |
|---|---|---|---|---|
| 1940s | +17.3 m | -47.5 m | 270 | 10.5 m |
| 1980s | +10.9 m | -30.1 m | 380 | 8.6 m |
| 2000s | +10.5 m | -31.7 m | 557 | 7.4 m |

These shifts are used on all 30 sheets. The preparation step measures them again and stops if they differ by more than 0.1 m.

## Question 1: does the model find the report's waters?

Detections are matched one to one to the report points of the same period within 25 m, as in protocol 2. Each sheet gets its detections, matched points, precision, recall and F1, and its number of unmatched detections per km². The main measure is macro F1 over the 30 sheets in the 2000s photographs.

**Expected value.** F1 depends on how many waters there are to find. In the later periods there are fewer. A model with unchanged recall and as many unmatched detections would still get a lower F1. The macro F1 is therefore compared with the value to expect if the model works as it did in the 1940s photographs. Each sheet keeps its number of unmatched detections from the 1940s and takes its number of report points from the later period. Recall is set in two ways:

| Recall in the later period | Expected macro F1, 2000s | Expected macro F1, 1980s |
|---|---|---|
| Each sheet's recall in the 1940s | 0.286 | 0.253 |
| The same, adjusted for larger waters | 0.247 | 0.228 |
| For comparison: observed in the 1940s on the same sheets | 0.364 | 0.336 |

The adjustment is needed because model 2 mostly finds the smallest waters. A 1940s point and a water surface in today's Topografi 10 are paired by the rule under Positions, here with surfaces of any size. The model found 100 of the 151 points paired with a surface below 0.1 ha and 31 of the 180 paired with a larger one. In the report, the share below 0.1 ha falls from 86 % in the 1940s to 72 % in the 1980s and 67 % in the 2000s (table 5, p. 42). With these shares, recall would be 0.84 times its 1940s value in the 2000s and 0.89 times in the 1980s. This is an approximation. It uses today's areas and the same factor for every sheet.

**Baseline.** The rule-based baseline ([protocol](baseline_protocol.md)) runs on the same later photographs with its parameters unchanged. Some of its limits are given in grey levels. Each photograph is therefore first scaled to the mean and standard deviation of the sheet's 1940s photograph. In the 1940s photographs, the baseline's macro F1 on the 30 sheets is 0.084.

| Outcome for the 2000s | Reading |
|---|---|
| The interval of model 2 minus the baseline does not lie above 0 | It is not shown that model 2 finds the report's waters better than a simple search for dark spots |
| Above the baseline, and the interval of macro F1 minus the adjusted expected value (0.247) lies below 0 | The model finds some of the waters, less well than in the 1940s photographs |
| Above the baseline, and the interval of macro F1 minus the unadjusted expected value (0.286) lies above 0 | The model finds them better than in the 1940s photographs, measured against this reference |
| Above the baseline, and neither of these | Neither a loss nor a gain is shown |

The expected values are computed again in every bootstrap sample. Recall is always given beside the reading.

Recall is also reported for two splits of the 2000s points. One is by whether a 1940s point lies within 50 m. With the shifts above, 877 of the 1,402 points extracted from the figure have none. The other is by the area of the water surface they are paired with today, below 0.1 ha or larger.

## Question 2: does it tell remaining waters from vanished ones?

A 1940s point survives when the report has a point of the later period within 50 m of it, after the shifts above. Of the 2,529 points, 530 survive to the 2000s. On the 17 sheets, 218 of the 1,295 points extracted from the figure survive to the 1980s.

Each 1940s point gets a score: the highest value of the later photograph's heatmap within 25 m of it. The main measure is the area under the ROC curve (AUC). It is the probability that a surviving point scores higher than a vanished one.

Only points on the same sheet and in the same forest class today are compared. The classes are open, edge and woodland, as in the [visibility check](visibility_protocol.md). Only 6 % of the 1940s points in today's woodland survive in the report, where trees may hide water. Without the classes, a model that falls silent under trees would seem to tell the two groups apart. A group with s surviving and v vanished points has the weight s · v / (s + v), so that no large group dominates.

Surviving waters may have been easier to see from the start. The same AUC is therefore computed from the 1940s heatmaps, which exist already. It is 0.47 (0.42 to 0.52) for survival to the 2000s and 0.48 (0.37 to 0.56) for survival to the 1980s on the 17 sheets. The model's scores in the 1940s photographs do not show which waters survive.

The later photographs are said to let the model tell remaining waters from vanished ones only if both of these hold for the 2000s:

1. The interval of the later AUC lies above 0.5.
2. The interval of the later AUC minus the 1940s AUC lies above 0.

Otherwise this is reported as not shown. The size of the AUC is read against two values from a simulation. If the model finds each later water with the recall it had in the 1940s, and its unmatched detections fall at random, the AUC is about 0.73. With recall adjusted for larger waters it is about 0.69. Perfect detection would give 0.94, since some surviving points have their later point more than 25 m away.

The shares of surviving and of vanished points with a detection within 25 m are reported too. In the 1940s photographs they are 247 of 529 and 1,009 of 1,996. Four of the 2,529 points lie outside the 1940s photographs.

## Change in the count

The report's count falls by 45 % from the 1940s to the 2000s. The model's detections should fall less, since its unmatched detections do not depend on how many waters are left. With each sheet's recall and unmatched detections as in the 1940s, the total would go from 2,929 to about 2,320, a fall of 21 %. With recall adjusted for larger waters the fall is 24 %. For the 1980s on the 17 sheets the same calculations give 23 and 25 %, where the report has 57 %.

The observed change is reported beside these figures. A change close to the report's is never presented as the model seeing the loss of small waters unless question 2 shows it.

## Uncertainty

Intervals are 95 % percentile intervals from 10,000 bootstrap samples in which whole sheets are drawn. Differences are computed within each sample. There is one main result per question, both for the 2000s. Everything for 1985 is secondary and is reported apart, with the same measures.

The 23 development sheets are also predicted in the 2000s photographs by the fold models of the two other training seeds, 20261212 and 20261213. Macro F1 and the later AUC over these sheets are reported for all three seeds.

## Limits

- The reference is a count by eye. When the report's four interpreters each counted the same sheet of the 2000s, the number of small waters differed from their mean by up to 14 % (p. 25).
- According to the report, small waters are considerably easier to find in its photographs of the 2000s than in those of the 1940s (p. 44). The later count may therefore be more complete, which can raise the model's scores. Some of the 2000s waters without a 1940s point may have been missed in the 1940s.
- Precision is a lower bound. A detection without a report point may be a small water that the report does not have.
- Survival is judged by position. A new water dug where an old one had been filled in counts as surviving.
- The threshold was chosen on the 1940s photographs of the development sheets, so the 1940s scores that are used for comparison may be slightly too high there.
- The report's photographs were taken from May to September. The catalogue gives only the year of the 1998 to 2002 orthophotos.

## Running

Before any prediction, the step checks every orthophoto. The file must have the sheet's extent and the pixel size in the table above. It must cover at least 95 % of the area that the sheet's 1940s photograph covers. The standard deviation of its grey levels must be at least 10. If a check fails, the step stops, and only that photograph is examined. A sheet whose file cannot be used is left out and reported.

The test then runs once. Each heatmap is saved as soon as it is computed. The results are written last. Once the result file exists, the step does nothing. No other photograph is inspected before the results are written. A second run is made only if a technical fault is found and documented, and the first result is then reported beside it.

About 3 GB is read from Lantmäteriet. The photographs stay on local machines. No crop of them is published.
