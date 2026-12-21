# Model protocol 2: small waters in the 1940s photos

Written 2026-12-17, before any second model was trained and before any elevation data was read. Configuration: `config/model_v2.yaml`.

## Why a second protocol

The first model was evaluated once on the test sheets 2D9h, 3D4g and 3D6i ([model_results.md](model_results.md)). Missed points on 2D9h and 3D6i were then inspected. What they showed shapes this protocol, so those three sheets are no longer an independent test set.

The first model selection also rested on four validation sheets. One of them, 2C8i, held half of the validation points and decided the choice.

## Sheets

| Set | Sheets |
|---|---|
| Test set, evaluated once | 1D8h, 1D9g, 2C0h, 2C1e |
| Secondary evaluation (former test set) | 2D9h, 3D4g, 3D6i |
| Development set, cross-validated | the other 23 sheets of the first protocol |

The new test sheets are the four panels on page 61 of the report that the first extraction missed. The frame on that page sits higher relative to its label than on the other pages. With the frame found, the counts are 32, 57, 174 and 48 points for the 1940s. They match table A.3 exactly for all three epochs. No photograph of these sheets has been inspected.

The new test sheets are open farmland. Forest covers 0 to 8 % of each of them today, against 34 to 52 % in the former test sheets and 31 % on average in the development set (Topografi 10, current land cover). The first model found mainly field ponds. On these four sheets alone, any such model would score higher than on the former test sheets. The first model and the baseline are therefore evaluated on them as well (see Test).

2C0h holds 174 of the 311 points in the test set.

## Offsets

The test sheets use the frozen offset of (+15, -44) m. Their offset is also measured as in the first protocol and logged. It changes nothing. Development sheets keep the offsets logged in `data/prepared/prepared.json`.

## Cross-validation

The 23 development sheets are split into four folds, stratified by point count. The sheets are sorted by their 1940s count in table A.3, largest first; ties go by sheet code. They are then assigned to the folds in serpentine order (1, 2, 3, 4, 4, 3, 2, 1, ...).

| Fold | Sheets | 1940s points |
|---|---|---|
| 1 | 2D0f, 2D3a, 2D7c, 3C4g, 3C8h | 507 |
| 2 | 1C8h, 1C8j, 2C6f, 2C8i, 2D0a, 3E0b | 514 |
| 3 | 2C2i, 2C5i, 2D4a, 2D5a, 3C6j, 4E0a | 486 |
| 4 | 2C8g, 2D0g, 2D4h, 3C6g, 3D4b, 3D4d | 501 |

For each fold, a model is trained on the other three folds and predicts the held-out sheets. So every development sheet gets an out-of-fold prediction.

No epoch is selected. Every run trains for 30 epochs and keeps the last one. On the first run, validation F1 stayed between 0.47 and 0.55 from epoch 13 on, and between 0.50 and 0.55 from epoch 19 on. The choice of epoch 27 there was noise.

## Variants

**A, image only.** The first model unchanged: the U-Net, chips, heatmap target, focal loss, sampling, augmentation and training settings of `config/model.yaml`.

**B, image and local relief.** A with a second input band derived from Lantmäteriet's digital terrain model (Markhöjdmodell, 1 m grid). The band is a high-pass filtered DTM: the elevation minus a copy smoothed with a Gaussian of sigma 25 m. This is a simplified local relief model, without the purged surface of Hesse (2010). A depression reads as a negative value. The DTM is resampled bilinearly to the image grid. Each chip is normalised per band in the same way as the image. Only this recipe is tried.

The DTM shows today's terrain. A pond that was filled in may still lie in a depression. A surviving pond shows as one too. The relief band could therefore bias the model towards waters that still exist. The project asks about the ones that are gone. The rules below guard against that bias.

## Surviving and vanished points

A 1940s point counts as surviving when the report has a 2000s point within 50 m of it. Any other 1940s point counts as vanished. Both come from the same printed figure, so the print offset cancels. On the 26 sheets, 21 % of the 1940s points survive by this rule (18 % within 30 m, 5 % within 15 m). A printed marker is about 33 m across, so 15 m is too tight.

Correction, 2026-12-21: the print offset does not cancel. The 2000s points lie about 17 m from the 1940s points for the same water. The effect is small and is reported in [model_results_v2.md](model_results_v2.md#survival-by-todays-forest). The rule above is the one that was used.

## Gating check for variant B

Before B is trained, the relief band is sampled at the vanished 1940s points of the 23 development sheets and at as many random points inside the same sheets (numpy seed 20261217). Each point takes the lowest band value within 15 m of it. B is trained only if the band separates vanished points from random points with an AUC of at least 0.60, the vanished points lying lower. Otherwise B is dropped before training. The result of the check is reported either way.

## Model selection

Detections are local maxima of the heatmap above a threshold, at least 15 m apart. A report point counts as found when a detection lies within 25 m of it, matched one to one. Points outside the sheet mask are left out.

For each variant, the threshold is the one in `config/model_v2.yaml` with the highest macro-averaged F1 over the 23 development sheets, computed on the out-of-fold predictions. Each sheet weighs the same. On a tie the lower threshold is taken.

B is selected over A only if all three of these hold, each variant at its own threshold:

1. B's macro-averaged F1 is at least 0.02 higher.
2. B has the higher F1 on at least 13 of the 23 sheets.
3. B's recall on vanished points, micro-averaged over the 23 sheets, is at most 2 percentage points lower than A's.

The selected variant is then retrained on all 23 development sheets with the same settings. The last epoch is kept.

## Test

Evaluated once. Three methods are run on the test set with the same matching:

| Method | Settings |
|---|---|
| Model 2 | the selected variant and threshold |
| Model 1 | epoch 27, threshold 0.15, as in [model_results.md](model_results.md) |
| Baseline | `config/baseline.yaml`, unchanged |

Reported per sheet: count against table A.3, detections, matched points, precision, recall, F1, and recall on surviving and on vanished points. The primary metric is the macro-averaged F1 over the four sheets. Micro-averaged (pooled) figures are reported beside it.

Model 2 is also evaluated once on the former test sheets. That result is reported as a secondary evaluation, separate from the test.

The count per sheet can come out close to the report even when few report points are found, as on the first run. A close count is never reported as the model finding the report's small waters.

Precision against the report is a lower bound: a detection without a report point may be a small water the report does not have.

## Also reported

For each development sheet, the out-of-fold F1 against its forest share today, with the Spearman correlation over the 23 sheets. This describes where the model works. Nothing is selected on it.

## Running

Training runs on a Mac Studio (PyTorch, MPS). The device of each run is logged. Runs on MPS are not bit-for-bit reproducible, so the final model and the test run on the same device. The training seed is 20261211, as in the first protocol.

The images and the DTM stay on local machines. The DTM is read only for windows around the sheets.

## References

Hesse, R. (2010). LiDAR-derived Local Relief Models: a new tool for archaeological prospection. *Archaeological Prospection* 17, 67-72. https://doi.org/10.1002/arp.374
