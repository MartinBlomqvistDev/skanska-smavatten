# A map of small waters in the 1940s

The map marks 7,437 places in Skåne where the models see a small water in the aerial photographs from 1938 to 1947. For 6,607 of them, today's map shows no water within 50 m.

![The 7,437 places on a map of Skåne, coloured by whether today's map shows water within 50 m](img/county_map.png)

The [map page](https://martinblomqvistdev.github.io/skanska-smavatten/), in Swedish, has a search for towns, villages and farms. The places are in [results/small_waters_1940s.geojson](../results/small_waters_1940s.geojson), which GitHub also shows as a map. The same places with SWEREF 99 TM coordinates are in [results/small_waters_1940s.csv](../results/small_waters_1940s.csv).

## Before using it

- **It is far from complete.** On the report's 30 sheets it marks 551 places, where the report has 2,525 small waters. An empty area on the map does not mean that there were none.
- **Some places are wrong.** On the four test sheets, 73 of 92 places lie on a small water in the report.
- **"No water on today's map" does not prove that a water is gone.** Today's map leaves out many small waters.

## How it was made

The 1940s photographs cover 11,275 of Skåne's 11,349 km² of land. The six final models of [protocol 3](model_protocol_v3.md) searched all of it: models A and C, with three seeds each. A place on the map is a peak above 0.25 in the mean of their six heatmaps, at least 15 m from the next one. The threshold is higher than the 0.15 used in the evaluation of the models. It gives fewer places, and more of them are right.

The threshold was chosen on the 23 development sheets. It was fixed before the final models had been run on the test sheets, together with a condition: the map would be made only if at least 70 % of the places on the four test sheets matched the report. The result was 79 %. This rule was not published in advance.

The final models were trained on the development sheets. There the map uses the mean of the held-out heatmaps from the cross-validation instead, so the number of places on those sheets is not directly comparable with the rest.

## Checked against the report

A place matches when it lies within 25 m of one of the report's 1940s points, one to one.

| Sheets | Places | On a point in the report | Share | The report's points | Share found |
|---|---|---|---|---|---|
| 1D8h | 5 | 4 | 80 % | 32 | 13 % |
| 1D9g | 12 | 10 | 83 % | 57 | 18 % |
| 2C0h | 57 | 43 | 75 % | 174 | 25 % |
| 2C1e | 18 | 16 | 89 % | 48 | 33 % |
| **The four test sheets** | **92** | **73** | **79 %** | **311** | **23 %** |
| The three former test sheets | 19 | 10 | 53 % | 210 | 5 % |
| The 23 development sheets | 440 | 372 | 85 % | 2,004 | 19 % |

The test sheets are open farmland. The former test sheets have more woodland, and there the map finds very little. The threshold was chosen on the development sheets, so the share there is likely to be a little too high.

A place without a point in the report can still be a small water that the report does not have. It can also be something else, such as a clump of trees or a building.

## Water on today's map

Today's map is the land cover layer of Lantmäteriet's Topografi 10. It leaves out many small waters: of the 1,400 that the report counted in the 2000s, 831 (59 %) have water within 50 m on that map.

The report's own count from the 2000s gives a better answer on its 30 sheets. The map has 492 places there without water on today's map:

| In the report | Places | Share |
|---|---|---|
| A small water in the 1940s, and none within 50 m in the 2000s | 349 | 71 % |
| A small water within 50 m in the 2000s | 59 | 12 % |
| No small water in either period | 84 | 17 % |

About seven in ten are therefore small waters that the report shows as gone. Outside the 30 sheets there is no such count to compare with.

## Limits

- The number of places cannot be compared between areas. Besides the number of small waters, it depends on how clear the photographs are and on how much woodland there is.
- The photographs are joined along the edges of the map sheets, and a water on the joint is often missed. Within 15 m of an edge there are 32 places, where an even spread would give 89.
- Five sheets with 15 km² of land in all have no photographs: four along the county border in the north-east and one on the coast in the north-west. On the sheets next to those four, the photographs cover about half.
- A place is the centre of what the model saw. Its position follows the rectified photographs, and its accuracy has not been measured.
- The score is the mean heatmap value. It is not a probability.

## Columns

| Name | Meaning |
|---|---|
| `sheet` | The economic map sheet, 5 × 5 km |
| `score` | The mean heatmap value, above 0.25 |
| `land_cover_today` | Today's land cover class at the place in Topografi 10, in Swedish: Åker is arable land and Öppen mark other open land |
| `water_on_todays_map` | Whether Topografi 10 has water within 50 m |
| `easting`, `northing` | SWEREF 99 TM, in metres (CSV only) |

## Steps

`pipeline/28_search_county.py` searches the photographs, `pipeline/29_county_map.py` puts the places together, `pipeline/30_check_county_map.py` makes the comparison with the report, and `pipeline/31_draw_county_map.py` draws the figure. `pipeline/32_build_map_page.py` writes the data files of the map page. The figures in this document are in [county_map/summary.json](county_map/summary.json) and [county_map/check.json](county_map/check.json).

## Terms

The places are free to use under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); credit "Skånska småvatten, Martin Blomqvist". Sources: aerial photographs 1938 to 1947, Lantmäteriet and the GIS Centre, Lund University. Land cover and water today: Topografi 10 Nedladdning, vektor, © Lantmäteriet, processed, CC BY 4.0.
