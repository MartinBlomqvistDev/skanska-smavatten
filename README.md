# Skånska småvatten

[![tests](https://github.com/MartinBlomqvistDev/skanska-smavatten/actions/workflows/tests.yml/badge.svg)](https://github.com/MartinBlomqvistDev/skanska-smavatten/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This project counts small waters by machine in Skåne's 1940s aerial photographs and checks the result point by point against the hand count in a 2005 report, *Skånska småvatten nu och då*. A researcher and three students at Lund University made the count. Länsstyrelsen i Skåne, the county administrative board, published the report.

The project has trained three models, all U-Nets that predict a heatmap of small-water centres. On four test sheets of open farmland, the second model finds 201 of the report's 311 points; its macro F1, the F1 score averaged over the sheets, is 0.449. The first model scores about the same there, at 0.441. A rule-based baseline finds 44 of the 311 points, with a macro F1 of 0.108. The first model was tested on three other sheets, which have more forest. On those, the second model finds 60 of their 210 points. What the first model missed on two of them shaped the rules for the second model, so all three are reported separately.

The third model was trained on photographs from the 1940s, 1985 and 1998 to 2002. In the 1940s photographs of the four test sheets its macro F1 is 0.458, about the same as the second model. These sheets are not an independent test of the third model, since the second model's results on them were known when the rules for the third model were written.

![A window of test sheet 2C0h in the 1940s photograph and in today's orthophoto, with the report's 1940s points and model 2's detections](docs/img/then_and_now.png)

*An 800 × 800 m window of test sheet 2C0h, near Alstad, in the 1940s photograph and in Lantmäteriet's orthophoto from April 2026. The circles are the report's 1940s small waters; model 2 found 5 of the 7. None of the seven has a 2000s point in the report. All five detections in the window lie on report points. Across the four test sheets, 299 of model 2's 500 detections were not matched to one. The window was chosen by a fixed rule, described in [docs/model_results_v2.md](docs/model_results_v2.md).*

Small waters are the marl pits, ponds, peat holes and wildlife ponds scattered through Skåne's farmland. The 2005 report says they support biodiversity by giving plants and animals places to live, feed and spread. It also says they remove nitrogen from the water that runs through them. The report's introduction describes how small waters and wetlands in southern Sweden disappeared through ditching and drainage to gain arable land as large-scale farming grew.

The report counted the small waters by hand in thirty map sheets of 5 × 5 km, the squares of the economic map grid (*rutor* in the report). Across them, its table A.3 shows the count falling from 2,529 in the 1940s to 1,143 in the 1980s, then rising to 1,400 by the 2000s.

The total area of the small waters did not follow the count. The report gives 340 ha in the 1940s, 309 ha in the 1980s and 372 ha in the 2000s. The loss sits in the smallest size class, which went from 2,180 waters to 826 and then 933. Many small waters disappeared, and fewer but larger ones came back.

The machine count uses Lund University's 1940s aerial photographs of Skåne, so that it can be repeated for the whole county.

## The map

![7,437 places on a map of Skåne, coloured by whether today's map shows water within 50 m](docs/img/county_map.png)

The map marks 7,437 places in Skåne where the models see a small water in the 1940s photographs. For 6,607 of them, today's map shows no water within 50 m. On the [map page](https://martinblomqvistdev.github.io/skanska-smavatten/), in Swedish, you can search for a village or a farm and see the places around it. The data are in [results/small_waters_1940s.geojson](results/small_waters_1940s.geojson).

On the four test sheets, 73 of 92 places lie on a small water in the report (79 %). The map is far from complete: it holds about one in five of the report's 1940s small waters, and few in woodland. How it was made, how it was checked and what it cannot say is in [docs/county_map.md](docs/county_map.md).

## Status

| Step | State |
|---|---|
| Reference: every small water in the 2005 report as a point | Done. 2,529 points for the 1940s, 1,144 for the 1980s and 1,402 for the 2000s in all 30 sheets |
| Rule-based baseline | Done. A null result, reported in [docs/baseline_results.md](docs/baseline_results.md) |
| First model | Done. Finds 22 to 24 % of the report's points on its three test sheets, against 3 to 4 % for the baseline. Reported in [docs/model_results.md](docs/model_results.md) |
| Second model | Done. Macro F1 0.449 on four new test sheets, against 0.441 for the first model and 0.108 for the baseline. Cross-validated on 23 sheets under a protocol written before training ([docs/model_protocol_v2.md](docs/model_protocol_v2.md)). A local relief band from Lantmäteriet's terrain model was tried and not selected. Reported in [docs/model_results_v2.md](docs/model_results_v2.md) |
| Missed points | Done. Checks whether the points the model misses can be seen in the 1940s photographs, under a protocol written before any rating ([docs/visibility_protocol.md](docs/visibility_protocol.md)). Claude Opus 5.5 rated 38 of 150 missed points as visible. In today's woodland it was 6 of 50, so a third model needs another source there. On 40 crops, the author and Claude agreed on visible or not for 26. Reported in [docs/visibility_results.md](docs/visibility_results.md) |
| Later photographs | Done. The second model ran unchanged on Lantmäteriet's orthophotos from 1998 to 2002 (all 30 sheets) and 1985 (17 sheets), under a protocol written before any of them was read ([docs/later_photos_protocol.md](docs/later_photos_protocol.md)). In the photographs from 1998 to 2002 it finds 317 of the report's 1,400 small waters (23 %). In the 1940s photographs of the same sheets it finds 49 %. The heatmap values tend to be higher at the 1940s waters that remain than at those that are gone (AUC 0.79). Reported in [docs/later_photos_results.md](docs/later_photos_results.md) |
| Third model | Done. Selected by cross-validation, under a protocol written before training ([docs/model_protocol_v3.md](docs/model_protocol_v3.md)). The same network is trained on photographs from the 1940s, 1985 and 1998 to 2002. In the photographs from 1998 to 2002 its macro F1 is 0.313, against 0.260 for the second model. In the 1940s photographs the two score about the same. It finds 47 % of the report's small waters in the 1940s photographs and 27 % in the later ones, so it cannot be used to follow the change in their number. Reported in [docs/model_results_v3.md](docs/model_results_v3.md). On the four test sheets its macro F1 is 0.458 in the 1940s photographs and 0.264 in those from 1998 to 2002, against 0.443 and 0.213 for the second model's recipe with the same three seeds. The test in Halland that the protocol planned was not run, for the reason given in the same document |
| Map of Skåne | Done. The surest detections of the final models in the 1940s photographs of the whole county, checked against the report on its 30 sheets. Described in [docs/county_map.md](docs/county_map.md) |

## Reference data

The report *Skånska småvatten nu och då* (Andersson, von Barth, Månsson and Broström, 2005) mapped the small waters in its sheets from aerial photographs of the 1940s, 1980s and 2000s. Table A.3 gives the counts and areas per sheet. In figure A.2, on pages 61 to 65, each sheet has a map panel with a symbol for every small water the report mapped. On pages 63 and 64 its caption reads figure A.1 (continued). The report's figure A1, on page 58, is a different figure: examples of how the photographs were interpreted.

The symbols in figure A.2 are glyphs of a marker font, so their positions can be read from the PDF. [02_extract_reference.py](pipeline/02_extract_reference.py) finds each panel's frame, maps the glyphs to the economic map grid (RT90) and converts them to SWEREF 99 TM. In 25 of the 30 sheets, the extracted counts equal table A.3 for all three epochs. In the other five they differ by one to three symbols at a panel edge.

The printed points sit about 15 m west and 44 m north of the same objects in Lund's photographs. That offset was fixed on one sheet and confirmed on two others. With it applied, the points land on open water, field islands, tree clumps around ponds and dark gaps in woodland.

## Results so far

The baseline looks for dark, smooth, compact objects with a sharp edge in open land. It was tuned on sheet 2D9h (Tollarp) and run once on two held-out sheets:

| Sheet | Report, 1940s | Baseline | Report points found |
|---|---|---|---|
| 2D9h Tollarp (development) | 67 | 15 | 2 |
| 3D4g Vinslöv | 67 | 5 | 3 |
| 3D6i Knislinge | 76 | 21 | 3 |

It fails because a field pond of the 1940s is usually ringed by trees. From above it looks like a tree clump without water. The protocol was written before the held-out run: [docs/baseline_protocol.md](docs/baseline_protocol.md).

The first model is a small U-Net that predicts a heatmap of small-water centres. It trains on 19 sheets and picks its epoch and threshold on 4 others. Run once on the three sheets above, its counts come within 9 to 12 % of the report's. Only about one detection in five lies on a report point:

| Sheet | Report, 1940s | Model | Report points found |
|---|---|---|---|
| 2D9h Tollarp | 67 | 75 | 15 |
| 3D4g Vinslöv | 67 | 73 | 16 |
| 3D6i Knislinge | 76 | 83 | 17 |

It finds isolated field ponds and misses most small waters in woodland, on wet ground and among buildings. The protocol was written before training: [docs/model_protocol.md](docs/model_protocol.md).

The second model was cross-validated on 23 sheets and tested once on four new sheets of open farmland, where forest covers 0 to 8 % of each:

| Sheet | Report, 1940s | Model 2 | Report points found |
|---|---|---|---|
| 1D8h Kåseberga | 32 | 62 | 21 |
| 1D9g Köpingebro | 57 | 102 | 31 |
| 2C0h Alstad | 174 | 243 | 123 |
| 2C1e Tygelsjö | 48 | 93 | 26 |

On these sheets the second model finds 65 % of the report's points, the first model 63 % and the baseline 14 %. Both models make more detections than the report counts. The three former test sheets are no longer independent and are reported as a secondary evaluation. Forest covers 34 to 52 % of each. There the second model finds 29 % of the points. Across the development sheets, each sheet's out-of-fold F1 falls as its forest share rises: the Spearman correlation is -0.72.

## Running it

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run python pipeline/01_fetch_imagery.py --config config/model.yaml
uv run python pipeline/02_extract_reference.py path/to/skanska_smavatten_nu_och_da.pdf
uv run python pipeline/03_baseline.py 2D9h 3D4g 3D6i --chips 60
uv run python pipeline/04_evaluate.py 2D9h 3D4g 3D6i
uv run python pipeline/03_baseline.py --model-config config/model.yaml --out out/candidates
uv run python pipeline/05_prepare_sheets.py
uv run python pipeline/06_train.py
uv run python pipeline/07_test.py
uv run --group figures python pipeline/08_figure.py
uv run pytest
```

Run the scripts from the repository root; their default paths are relative to it.

- Step 01 downloads Lund's tiles for all 26 sheets: 59 archives, about 5.6 GB.
- Step 02 reads the report PDF, linked under Sources.
- Steps 03 and 04 run the baseline on its three sheets and compare it with the report.
- The second run of step 03 finds dark candidates on the 23 training and validation sheets; step 05 measures each sheet's offset against them.
- Steps 05 to 07 prepare the sheets, train the model and run the test once. Training took 2.7 hours on a laptop CPU.
- Step 08 draws the figure of the first model's test in [docs/model_results.md](docs/model_results.md).

The second model follows [protocol 2](docs/model_protocol_v2.md). It adds the four test sheets and trains one cross-validation fold at a time:

```sh
uv run python pipeline/01_fetch_imagery.py --config config/model_v2.yaml
uv run python pipeline/03_baseline.py 1D8h 1D9g 2C0h 2C1e --out out/candidates
uv run python pipeline/05_prepare_sheets.py --config config/model_v2.yaml
uv run python pipeline/06_train.py --config config/model_v2.yaml --variant A --fold 1
uv run python pipeline/10_relief.py --config config/model_v2.yaml
uv run python pipeline/11_gating_check.py --config config/model_v2.yaml
uv run python pipeline/06_train.py --config config/model_v2.yaml --variant B --fold 1
uv run python pipeline/12_forest_share.py --config config/model_v2.yaml
uv run python pipeline/09_cross_validate.py --config config/model_v2.yaml --forest out/forest_share.csv
uv run python pipeline/06_train.py --config config/model_v2.yaml --variant A --fold final
uv run python pipeline/13_test.py --config config/model_v2.yaml
uv run --group figures python pipeline/14_then_and_now.py --config config/model_v2.yaml
```

- Step 01 adds the tiles for the four test sheets: 64 archives in all.
- Step 03 finds the dark candidates on the test sheets. Step 05 prepares the test sheets with the frozen offset and logs the offset measured against those candidates.
- Step 06 trains one fold per call; run it for folds 1 to 4. `--device` overrides the device in the configuration, and `--until` stops a run between epochs to resume later.
- Step 10 reads Lantmäteriet's terrain model over each sheet and writes the local relief band of variant B to `data/relief/`. It needs a Geotorget login with access to Markhöjdmodell Nedladdning, given as `LM_USER` and `LM_PASSWORD` in `.env`. The download for all 30 sheets is estimated at 2 GB.
- Step 11 runs the gating check for variant B on the development sheets and writes `out/model2/gating_check.json`. Variant B is trained only if the check passes; otherwise it is dropped. Step 06 then trains B for folds 1 to 4 with `--variant B`, reading the relief bands from `data/relief/`.
- Step 12 measures each sheet's forest share today in the land cover layer of Lantmäteriet's Topografi 10 (`data/topografi10/mark/mark_ln12.gpkg`). Step 09 reports each sheet's out-of-fold F1 against it.
- Step 09 scores the out-of-fold heatmaps of each trained variant and, once variant B is trained too, applies the selection rule.
- Step 06 with `--fold final` retrains the selected variant, A, on all 23 development sheets.
- Step 13 runs the test once: model 2, model 1 and the baseline on the four test sheets. Model 2 also runs on the three former test sheets, reported apart as the secondary evaluation. The models predict on the device the final model was trained on. The results go to `out/model2/test/test.json`; once that file exists, the step does nothing.
- Step 14 chooses a window of a test sheet by a fixed rule and draws it in the 1940s photograph and in today's orthophoto: the figure at the top. It reads Topografi 10's building and land cover layers (`data/topografi10/byggnadsverk/byggnadsverk_ln12.gpkg`, `data/topografi10/mark/mark_ln12.gpkg`). It reads the orthophoto window once into `data/orthophoto/`; that read needs access to Ortofoto Nedladdning on the same Geotorget login.

Two more training seeds show how much variant A's out-of-fold macro F1 moves when only the seed changes. Train folds 1 to 4 and run step 09 for each seed in `config/seed_spread.yaml`:

```sh
uv run python pipeline/06_train.py --config config/model_v2.yaml --fold 1 --seed 20261212
uv run python pipeline/09_cross_validate.py --config config/model_v2.yaml --seed 20261212
uv run python pipeline/19_seed_spread.py --config config/seed_spread.yaml
```

Each seed's output goes to `out/model2/seeds/<seed>/`. Step 19 compares the three seeds and writes `out/model2/seed_spread.json`. It also computes the margin in macro F1 by which a new model must beat the current one in the next protocol. The rule for that margin is in the configuration and was written before the runs. The three seeds' macro F1 runs from 0.357 to 0.366. The margin is therefore 0.02. Reported in [docs/model_results_v2.md](docs/model_results_v2.md).

The visibility check of the missed points follows [its own protocol](docs/visibility_protocol.md):

```sh
uv run python pipeline/15_visibility_sample.py --config config/visibility.yaml
uv run python pipeline/16_visibility_ratings.py prepare --root <folder outside the repository> --attempt 1
uv run python pipeline/16_visibility_ratings.py audit --plan <folder>/rating_plan.json --transcripts <transcript folder>
uv run python pipeline/17_visibility_summary.py --config config/visibility.yaml --plan <folder>/rating_plan.json
```

- Step 15 draws the 250 points from the development sheets, using the out-of-fold heatmaps in `out/model2/` and Topografi 10's land cover layer. It writes their crops of the 1940s photograph and the second rater's page to `out/visibility/`. The key and `sample.json` go to `out/visibility_key/`.
- Step 16 prepares Claude's ratings and checks them. `prepare` runs once the second rater's ratings are saved. It copies the crops in batches of 25 to new folders outside the repository and writes each batch's prompt to `rating_plan.json` there. A Claude Code subagent rates each batch. `audit` reads the transcripts of the workflow runs that rated crops, checks each rating agent against the protocol and writes the log of the attempts and Claude's ratings to `out/visibility_key/`. A batch whose first reply is not valid gets a second attempt, prepared with `--attempt 2 --batches <batch>`.
- Step 17 reads the key, Claude's ratings in `out/visibility_key/` and the second rater's ratings in `out/visibility/`. It stops while the second rater's ratings are missing. It writes the counts per group by forest class, setting and rating batch, the validity bar, the reading per forest class and the agreement between the raters to `out/visibility_key/summary.json`. The key without positions goes to `key_public.csv` in the same folder.

The ratings, the log of the attempts, the summary and the key without positions are committed in [docs/visibility/](docs/visibility/). The result is in [docs/visibility_results.md](docs/visibility_results.md).

How many of the 1940s points have a 2000s point nearby, and how many of the 2000s points have no 1940s point nearby, by today's forest:

```sh
uv run python pipeline/18_woodland_survival.py --config config/visibility.yaml
```

The step compares the report's own points on the development sheets and writes `out/survival/woodland_survival.json`. The table is in [docs/model_results_v2.md](docs/model_results_v2.md#survival-by-todays-forest).

The test on later photographs follows [its own protocol](docs/later_photos_protocol.md):

```sh
uv run python pipeline/20_later_photos.py --config config/later_photos.yaml
uv run python pipeline/21_later_test.py --config config/later_photos.yaml
```

- Step 20 reads Lantmäteriet's orthophotos from 1998 to 2002 and from 1985 over each sheet, resamples them to the grid of the 1940s photograph and checks them. The files in `data/later_photos/` take about 5 GB. It needs access to Ortofoto Nedladdning on the Geotorget login. If the connection breaks, run the step again: sheets already read are kept.
- Step 21 runs the test once: model 2 and the baseline on the later photographs, compared with the report's later counts and with model 2's results in the 1940s photographs. It reads Topografi 10's land cover layer and the outputs of steps 05, 06 and 13. The results go to `out/later/results.json`; once that file exists, the step does nothing. A copy is committed in [docs/later_photos/](docs/later_photos/). The result is in [docs/later_photos_results.md](docs/later_photos_results.md).

The third model follows [protocol 3](docs/model_protocol_v3.md). Train folds 1 to 4 with each of the three seeds in `config/model_v3.yaml`:

```sh
uv run python pipeline/22_train_periods.py --fold 1 --seed 20261211
```

Step 22 needs the photographs from steps 05 and 20. All photographs of a held-out sheet are held out together. Each run goes to `out/model3/C/<seed>/fold<k>/` with the heatmaps of its held-out photographs, one folder per period. When the twelve runs are finished, compare the third model with the second:

```sh
uv run python pipeline/24_compare_periods.py --config config/model_v3.yaml
```

Step 24 scores both models on the held-out photographs, applies the protocol's rule for selecting between them and writes `out/model3/comparison.json`. It needs the outputs of steps 06 and 21 for the second model with all three seeds. It stops if the limits in the configuration do not follow from the second model's own results.

If the third model is selected, train it on all 23 development sheets with each of the three seeds, and the second model with the two seeds it lacks:

```sh
uv run python pipeline/22_train_periods.py --fold final --seed 20261211
uv run python pipeline/06_train.py --config config/model_v2.yaml --variant A --fold final --seed 20261212
```

Score the final models on the seven test sheets in Skåne:

```sh
uv run python pipeline/25_test_skane.py --config config/model_v3.yaml
```

Step 25 runs once and writes `out/model3/test_skane.json`. A's earlier results on these sheets were known when the protocol was written, so they are not an independent test.

The test in Halland was not run. Its first step reads Lantmäteriet's orthophotos over the 73 sheets that the county counted:

```sh
uv run python pipeline/23_halland_photos.py --config config/model_v3.yaml
```

Step 23 reads about 1.7 GB with the same Geotorget login as step 20 and writes about 5.5 GB to `data/halland/`. It resamples each photograph to a 1 m grid and logs the share of the sheet it covers.

Search the 1940s photographs of all of Skåne, and put the places together as a map:

```sh
uv run python pipeline/01_fetch_imagery.py --sheet-list config/skane_sheets.csv
uv run python pipeline/28_search_county.py --config config/county_map.yaml
uv run python pipeline/29_county_map.py --config config/county_map.yaml
uv run python pipeline/30_check_county_map.py --config config/county_map.yaml
uv run python pipeline/31_draw_county_map.py --out docs/img/county_map.png
```

The photographs are 151 archives, about 12 GB. Step 28 needs the six final models and the held-out heatmaps of the cross-validation. It takes about 12 seconds a sheet on a Mac Studio M1, and there are 536 sheets. Step 29 adds today's land cover from Topografi 10 and writes the map to `out/county_map/`. Step 30 compares it with the report, and step 31 draws the figure. The files in `results/` and `docs/county_map/` are copies of the output.

Write the data files of the [map page](https://martinblomqvistdev.github.io/skanska-smavatten/) and open the page locally:

```sh
uv run python pipeline/32_build_map_page.py
uv run python -m http.server --directory site
```

Step 32 reads the map in `results/` and the place names in Topografi 10's text layer (`data/topografi10/text/text_ln12.gpkg`). It writes `site/places.json` and `site/names.json`. GitHub Actions publishes `site/` to GitHub Pages when it changes on `main`.

| Path | Contents |
|---|---|
| `pipeline/` | Numbered pipeline steps; the commands above give the order to run them |
| `src/skanska_smavatten/geo.py` | Economic map sheet grid (RT90) and transforms to SWEREF 99 TM |
| `src/skanska_smavatten/imagery.py` | Lund tile index, download and mosaicking |
| `src/skanska_smavatten/reference.py` | Figure A.2 extraction and the frozen offset |
| `src/skanska_smavatten/baseline.py` | Rule-based detector |
| `src/skanska_smavatten/evaluation.py` | Sheet-level and point-level comparison with the report |
| `src/skanska_smavatten/sheets.py` | Per-sheet image, mask and label points for training |
| `src/skanska_smavatten/model.py` | Heatmap targets, U-Net, loss, prediction and matching |
| `src/skanska_smavatten/training.py` | Chip sampling, cross-validation folds, device choice and resumable training runs |
| `src/skanska_smavatten/crossval.py` | Out-of-fold scoring, surviving and vanished points, threshold choice and the selection rule of protocol 2 |
| `src/skanska_smavatten/heldout.py` | Scoring of the protocol 2 test sheets: each method per sheet beside table A.3, with macro F1 and pooled figures |
| `src/skanska_smavatten/crop.py` | The fixed rule that picks the window in the figure at the top |
| `src/skanska_smavatten/landcover.py` | Forest and water today, and buildings, from Topografi 10 |
| `results/` | The map of small waters in the 1940s, as GeoJSON and CSV |
| `site/` | The map page: HTML, CSS and JavaScript with Leaflet, and its data files |
| `src/skanska_smavatten/county_map.py` | The mean of the six final models, places in SWEREF 99 TM and today's land cover at each place |
| `src/skanska_smavatten/place_names.py` | Towns, villages and farms from Topografi 10's text layer, for the search on the map page |
| `src/skanska_smavatten/orthophoto.py` | Today's orthophoto, read over a window from Lantmäteriet's image catalogue |
| `src/skanska_smavatten/later_photos.py` | The later orthophotos: item choice, reading, resampling and checks |
| `src/skanska_smavatten/later_scoring.py` | Measures, expected values and reading rules of the test on later photographs |
| `src/skanska_smavatten/periods.py` | The prepared photographs of each period, and the checks before one is used |
| `src/skanska_smavatten/comparison.py` | The comparison of the second and third model: common threshold, selection rule and measures of the change over time |
| `src/skanska_smavatten/relief.py` | Lantmäteriet's terrain model read over each sheet, and the local relief band |
| `src/skanska_smavatten/visibility.py` | Sample, crops, reading and agreement measures of the visibility check |
| `src/skanska_smavatten/rating.py` | Rating batches and prompts, and the transcript checks of the visibility check |
| `config/` | Baseline thresholds, model settings and splits, the rules and rater instruction of the visibility check, the settings of the test on later photographs, the settings of the third model, the settings and sheets of the map of Skåne, the report's table A.3 and the county's counts in Halland |
| `docs/` | Protocols (each written before its run), results, the description of the map, the ratings of the visibility check in `docs/visibility/`, the estimates of the test on later photographs in `docs/later_photos/` and the figures in `docs/img/` |

Imagery, the report PDF and all outputs stay outside the repository (`data/`, `out/`). The map in `results/` and the map page's data in `site/` are committed, and in `docs/` the figures, the ratings of the visibility check and the results as numbers. Lantmäteriet lifted all restrictions on the use and distribution of the 1940s photographs in 2014. Lantmäteriet's orthophotos and terrain model stay on local machines. The one crop published from them is the orthophoto in the figure at the top, under CC BY 4.0: fields and a woodland edge, with no building on today's map. Each figure prints its credit.

## Sources

- Aerial photographs of Skåne, 1938-1947, 1 m per pixel. Production: Lantmäteriet. Scanning, rectifying and Internet distribution: GIS Centre, Lund University. https://www.gis.lu.se/gis-centre/geographical-data/skane-above-aerial-photographs-1940s-internet
- Topografi 10 Nedladdning, vektor: land cover (mark), building (byggnadsverk) and text layers for Skåne county, downloaded 2026-12-11. © Lantmäteriet, CC BY 4.0. Processed here into each sheet's forest share today, the building check of step 14, the land cover and water today at each place on the map, and the place names on the map page. https://geotorget.lantmateriet.se/geodataprodukter/topografi-10-nedladdning-vektor
- Andersson J., von Barth P., Månsson J. and Broström A. (2005). *Skånska småvatten nu och då: förändringsinventering med hjälp av flygbilder från 1940-, 1980- och 2000-talet.* Länsstyrelsen i Skåne län. ISBN 91-85363-80-4. https://www.lansstyrelsen.se/download/18.68fbc90d193243b379e48965/1732527263807/Sk%C3%A5nska%20sm%C3%A5vatten%20nu%20och%20d%C3%A5.pdf
- Markhöjdmodell Nedladdning, terrain model on a 1 m grid. © Lantmäteriet, CC BY 4.0. https://geotorget.lantmateriet.se/geodataprodukter/markhojdmodell-nedladdning-api
- Ortofoto Nedladdning, orthophoto of April 2026 at 0.16 m (item o61475_3875_25_mr26), read 2026-12-19 and resampled to 0.5 m. © Lantmäteriet, CC BY 4.0. https://geotorget.lantmateriet.se/geodataprodukter/ortofoto-nedladdning-api
- Ortofoto Nedladdning, historical orthophotos in black and white from 1985 (0.5 m) and from 1998 to 2002 (1 m), read 2026-12-22 for the test on later photographs. © Lantmäteriet, CC BY 4.0. https://geotorget.lantmateriet.se/geodataprodukter/ortofoto-nedladdning-api
- Ortofoto Nedladdning, historical orthophotos in black and white from 1995 and 1996 (1 m) over Halland, read 2026-12-23 for the planned test there, which was not run. © Lantmäteriet, CC BY 4.0. https://geotorget.lantmateriet.se/geodataprodukter/ortofoto-nedladdning-api
- Länsstyrelsen i Hallands län (2000). *Miljöövervakning i Hallands län 1999.* Report 2000:17, pages 9 to 12: counts of marl pits on 73 map sheets in 1978 and 1996, for the third model's protocol. https://www.lansstyrelsen.se/download/18.68fbc90d193243b379e495b7/1732529220087/2000:17%20-%20Milj%C3%B6%C3%B6vervakning%20i%20Hallands%20l%C3%A4n%201999.pdf

## License

Code: MIT, see [LICENSE](LICENSE). The map in `results/` and `site/places.json`: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The place names in `site/names.json`: © Lantmäteriet, processed, CC BY 4.0. The font in `site/fonts/`: [SIL Open Font License](site/fonts/OFL.txt). The photographs and the report keep their own terms.
