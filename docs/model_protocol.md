# Model protocol: small waters in the 1940s photos

Written 2026-12-11, before any model was trained.

## Labels

The 1940s points of figure A.1 in the 2005 report (`pipeline/02_extract_reference.py`), 26 sheets. Each point marks one small water; the report gives no outline, so the model predicts centres.

Test sheets use the frozen offset of (+15, -44) m from [baseline_protocol.md](baseline_protocol.md). Training and validation sheets use their own offset, measured the same way (nearest dark candidate within 40 m, median, iterated) when at least 10 pairs are found, and the frozen offset otherwise. Measured offsets are logged per sheet.

## Split

| Role | Sheets |
|---|---|
| Test, run once | 2D9h, 3D4g, 3D6i |
| Validation | 2C2i, 2C8i, 3E0b, 4E0a (drawn with numpy seed 20261211 from the 23 non-test sheets) |
| Training | the other 19 |

The test sheets are the baseline's three, so the two methods are compared on the same ground. 2D9h was the baseline's development sheet; the model never sees it.

## Model

A small U-Net on single-band chips of 256 × 256 px at 1 m, each chip normalised by its own mean and standard deviation. The target is a heatmap with a Gaussian of sigma 5 m at each point. The loss is the penalty-reduced focal loss used for centre detection, masked outside the sheet, where the report has no labels. Training chips are centred near a point (half) or drawn uniformly inside the sheet (half), with flips, rotations by 90 degrees and brightness and contrast jitter.

Prediction slides over the whole sheet with overlap. Detections are local maxima of the heatmap above a threshold, at least 15 m apart.

## Selection and test

The training epoch and the threshold are chosen on the validation sheets alone, by F1 with a match radius of 25 m. The test sheets are then run once with the chosen model and threshold, and the result is reported whatever it is.

Reported per test sheet: count against table A.3, report points found (recall), detections on a report point (precision), F1, and the baseline's figures on the same sheet. Precision against the report is a lower bound: a detection with no report point may be a small water the interpreters missed. A visual review of such detections may follow; it is reported separately and changes none of the numbers above.
