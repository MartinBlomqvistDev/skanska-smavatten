# Visibility check of missed points: results

Rated on 2026-12-22 for issue #32, following [visibility_protocol.md](visibility_protocol.md). The rules did not change after the first crop was rated.

## Result

Claude rated 38 of the 150 missed points as visible in the 1940s photograph (25 %, 95 % interval 19 to 33 %). The protocol gives each class of today's forest its own reading:

| Today's forest | Missed points visible | 95 % interval | Found points visible | Random points visible | Reading |
|---|---|---|---|---|---|
| Open | 14 of 50 (28 %) | 17 to 42 % | 14 of 17 | 0 of 17 | Both, tentative |
| Edge | 18 of 50 (36 %) | 24 to 50 % | 14 of 17 | 0 of 17 | Both, tentative |
| Woodland | 6 of 50 (12 %) | 6 to 24 % | 12 of 16 | 0 of 16 | Another source, firm |

In today's woodland, the photograph alone cannot be the route. A third model needs another source there, such as older maps or the terrain model. In open land and at forest edges, it needs both: more out of the photograph, and another source.

The check passed its validity bar with nothing to spare. At least 80 % of the found points had to be rated visible, and exactly 40 of 50 were. With 39, the check would not have been used. The woodland reading is just as close to its limit. It got 6 visible points; with 7 it would be tentative.

## Ratings

| Group | Points | Visible | Possible | Not visible |
|---|---|---|---|---|
| Missed, open | 50 | 14 | 34 | 2 |
| Missed, edge | 50 | 18 | 25 | 7 |
| Missed, woodland | 50 | 6 | 34 | 10 |
| Missed, all | 150 | 38 | 93 | 19 |
| Found | 50 | 40 | 9 | 1 |
| Random | 50 | 0 | 0 | 50 |

Most missed points were rated possible: something inside the ring could be a small water or something else. No random point got that rating. At 131 of the 150 missed points, the photograph therefore shows at least something that could be a small water. Only "visible" counts in the readings.

The missed points by their setting in the 1940s photograph, as Claude rated it:

| Setting | Points | Visible | Possible | Not visible |
|---|---|---|---|---|
| Open field | 61 | 25 | 35 | 1 |
| Woodland edge | 39 | 7 | 21 | 11 |
| Woodland canopy | 23 | 1 | 16 | 6 |
| Farmyard | 17 | 1 | 15 | 1 |
| Wet ground | 9 | 3 | 6 | 0 |
| Open water | 1 | 1 | 0 | 0 |

Of the 50 missed points in today's woodland, Claude placed 19 under canopy, 15 at a woodland edge and 10 in an open field. The other six were placed on wet ground, in a farmyard or in open water.

Two missed points, both in woodland and both rated possible, have a detection within 25 m that was matched to another report point. Without them, 6 of 48 missed points in woodland are visible. The share of missed points rated visible varies between 13 and 41 % over the ten batches. No batch was left out.

## Agreement between the raters

The author rated 40 of the crops before the first batch was sent to Claude.

| Compared | Equal ratings | Cohen's kappa |
|---|---|---|
| Visible, possible or not visible | 18 of 40 | 0.18 |
| Visible against the other two | 26 of 40 | 0.30 |
| Setting | 20 of 40 | 0.33 |

The agreement is low. On visibility, the author rated 19 crops higher than Claude and 3 lower. The comparison by group below was added after the ratings and is not part of the protocol:

| Group | Crops rated by both | Visible, author | Visible, Claude |
|---|---|---|---|
| Missed | 25 | 13 | 7 |
| Found | 7 | 7 | 5 |
| Random | 8 | 0 | 0 |

Neither rater called a random point visible. Of the 25 missed points, the author rated 13 as visible and Claude 7. How many missed points can be seen therefore depends on where a rater draws the line between possible and visible. The readings above use Claude's ratings, as the protocol sets out.

## Limits

- The random points are arbitrary places, and often nothing in the ring stands out. They do not show how often Claude would rate a tree clump without water as visible.
- The report's points lie on the objects its authors mapped, so something often stands out in the middle of the ring. That may have led the raters to rate the missed and found points higher.
- Claude rated each crop once. Whether it would give the same ratings again was not measured.
- The intervals treat the points as independent. The points lie clustered on 23 sheets.

## How the ratings were made

Ten agents on Claude Opus 5.5 rated 25 crops each, in Claude Code 2.1.354. All ten replies were valid on the first attempt, so every crop has a rating.

The protocol describes four trials of the setup. A fifth ran after the author's ratings and before the first batch. One agent rated three synthetic images and passed every check. No crop was used.

After the ratings, the crops were searched for anything besides the photograph that could reveal a point's group. All 250 have the same size and format and carry no metadata.

[docs/visibility/](visibility/) holds the data:

| File | Contents |
|---|---|
| `ratings_claude.csv` | Claude's ratings of the 250 crops |
| `ratings_second_rater.csv` | The author's ratings of 40 crops |
| `key_public.csv` | Each crop's sheet, group and forest class, without its position |
| `rating_log.csv` | One row per rating agent, with the checks of its reply |
| `summary.json` | Every count, share, interval, reading and kappa from `pipeline/17_visibility_summary.py` |

## Next

The protocol for a third model has to name the source it adds in woodland. Protocol 2 already tried a local relief band from today's terrain model, which gave no gain ([model_results_v2.md](model_results_v2.md)). Older maps have not been tried.
