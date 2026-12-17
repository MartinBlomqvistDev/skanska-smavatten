# Baseline protocol: small waters in the 1940s photos

Written 2026-12-11, before the baseline was run on any square.

## Data

- Images: Lund University GIS Centre, aerial photographs of Skåne from the 1940s, 1 m per pixel, SWEREF 99 TM. Production: Lantmäteriet. Scanning, rectifying and distribution: GIS Centre, Lund University.
- Reference: Länsstyrelsen i Skåne (2005), *Skånska småvatten nu och då*, table A.3: number and total area of small waters per 5 × 5 km square for the 1940s, 1980s and 2000s, digitised by hand from 1939-1947 orthophotos. A small water is a hollow that holds water all year, from 9 m² to 50 ha.
- Squares (economic map sheets in RT90):

| Square | Place | Role | Count 1940s | Area 1940s (m²) |
|---|---|---|---|---|
| 2D9h | Tollarp, Östra Sönnarslöv | development | 67 | 52 687 |
| 3D4g | Vinslöv | held out | 67 | 12 298 |
| 3D6i | Knislinge | held out | 76 | 124 542 |

## Rules

1. All parameters are chosen on 2D9h only, by looking at the images and at the detections there. The count in the reference for 2D9h may be compared during development.
2. 3D4g and 3D6i are run once, with the parameters frozen in a committed config, and the result is reported whatever it is. No parameter changes after that run.
3. The comparison is at square level: count and total area against table A.3. It is not object precision or recall; the reference polygons are not available.
4. The reference has its own noise: four interpreters differed by 0 to 12 % in count on a 1940s square. A difference inside that range is not distinguished from interpreter variation.
5. Detections are counted inside the RT90 square, by centroid.
6. The minimum detected area is 25 m², not 9 m². Objects below 25 m² are reported as missing by design.
7. Results are reported per size class, using the report's seven classes.

## Reference positions (added 2026-12-11, before any held-out run)

The pond positions come from figure A.1 of the report, extracted by `pipeline/02_extract_reference.py`. The figure's counts equal table A.3 exactly for all three squares above.

On 2D9h the printed points sit systematically off the dark objects in the photos. Matching each point to the nearest dark candidate within 40 m and taking the median, iterated, gives an offset of +14.9 m east and -44.4 m north (20 of 67 points matched; median absolute deviation 3 m east, 5 m north). The offset is frozen at (+15, -44) m and applied unchanged to 3D4g and 3D6i. The offset measured the same way on those squares is reported as a check, never used.

A detection matches a reference point when they lie within 25 m of each other after the offset. Object-level results are reported alongside the square-level counts.

## Frozen configuration (2026-12-11)

`config/baseline.yaml` with sha256 prefix `97b7e3093c30ae69` is the configuration run once on 3D4g and 3D6i. Development on 2D9h already showed that no feature in it separates candidates near reference points from the rest (medians and quartiles overlap on all nine features), so the held-out run documents the baseline rather than tests a working method.

## Rerun of 3D4g (2026-12-11)

The first run of 3D4g lacked the tile column west of the sheet, so the outermost 66 m of the margin had no image. After all tiles were downloaded the same frozen configuration was run again: the count is unchanged (5), the detected area goes from 333 to 341 m², the ceiling from 20 to 21 reference points and the measured offset from (8.4, -42.2) to (8.5, -42.1) m. The rerun is the reported result.
