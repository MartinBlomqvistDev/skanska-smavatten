# Det förlorade landskapet

This project counts ponds, marl pits and other small waters in Lund University's 1940s aerial photographs of Skåne, to measure how many the landscape held then and how many are left. Every result is checked against the hand count Länsstyrelsen i Skåne published in 2005.

## Status

| Step | State |
|---|---|
| Reference: every small water in the 2005 report as a point | Done. 2,218 points for the 1940s, 967 for the 1980s and 1,198 for the 2000s in 26 of the report's 30 squares |
| Rule-based baseline | Done. A null result, reported in [docs/baseline_results.md](docs/baseline_results.md) |
| Learned model trained on the reference points | In progress |

## Reference data

Länsstyrelsen's report *Skånska småvatten nu och då* (Andersson, von Barth, Månsson and Broström, 2005) mapped every small water in thirty 5 × 5 km squares by hand, from orthophotos of the 1940s, 1980s and 2000s. Its table A.3 gives the counts and areas per square. Its figure A.1 draws each small water as a symbol in a map panel per square.

The symbols in figure A.1 are glyphs of a marker font, so their positions can be read from the PDF. [02_extract_reference.py](02_extract_reference.py) finds each panel's frame, maps the glyphs to the economic map grid (RT90) and converts them to SWEREF 99 TM. In 21 of the 26 squares it finds, the extracted counts equal table A.3 for all three epochs; in the other five they differ by one to three symbols at a panel edge.

The printed points sit about 15 m west and 44 m north of the same objects in Lund's photographs. That offset was fixed on one square and confirmed on two others; with it applied, the points land on open water, field islands, tree clumps around ponds and dark gaps in woodland.

## Results so far

The baseline looks for dark, smooth, compact objects with a sharp edge in open land. It was tuned on sheet 2D9h (Tollarp) and run once on two held-out sheets:

| Sheet | Report, 1940s | Baseline | Report points found |
|---|---|---|---|
| 2D9h Tollarp (development) | 67 | 15 | 2 |
| 3D4g Vinslöv | 67 | 5 | 3 |
| 3D6i Knislinge | 76 | 21 | 3 |

It fails because a field pond of the 1940s is usually ringed by trees and looks from above like a tree clump without water. The protocol was written before the held-out run: [docs/baseline_protocol.md](docs/baseline_protocol.md).

## Running it

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run python 01_fetch_imagery.py 2D9h 3D4g 3D6i
uv run python 02_extract_reference.py path/to/skanska_smavatten_nu_och_da.pdf
uv run python 03_baseline.py 2D9h --chips 60
uv run python 04_evaluate.py 2D9h
uv run pytest
```

| Path | Contents |
|---|---|
| `lost_landscape/geo.py` | Economic map sheet grid (RT90) and transforms to SWEREF 99 TM |
| `lost_landscape/imagery.py` | Lund tile index, download and mosaicking |
| `lost_landscape/reference.py` | Figure A.1 extraction and the frozen offset |
| `lost_landscape/baseline.py` | Rule-based detector |
| `lost_landscape/evaluation.py` | Square-level and point-level comparison with the report |
| `config/` | Baseline thresholds and the report's table A.3 values for the evaluated sheets |

Imagery, the report PDF and all outputs stay outside the repository (`data/`, `out/`).

## Sources

- Aerial photographs of Skåne, 1938-1947, 1 m per pixel. Production: Lantmäteriet. Scanning, rectifying and Internet distribution: GIS Centre, Lund University. https://www.gis.lu.se/gis-centre/geographical-data/skane-above-aerial-photographs-1940s-internet
- Andersson J., von Barth P., Månsson J. and Broström A. (2005). *Skånska småvatten nu och då: förändringsinventering med hjälp av flygbilder från 1940-, 1980- och 2000-talet.* Länsstyrelsen i Skåne län. ISBN 91-85363-80-4. https://www.lansstyrelsen.se/download/18.68fbc90d193243b379e48965/1732527263807/Sk%C3%A5nska%20sm%C3%A5vatten%20nu%20och%20d%C3%A5.pdf
