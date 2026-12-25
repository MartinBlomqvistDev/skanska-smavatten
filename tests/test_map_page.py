import csv
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]


def _thousands(number: int) -> str:
    return f"{number:,}".replace(",", " ")


def test_the_page_shows_the_published_map_and_its_counts() -> None:
    with (ROOT / "results/small_waters_1940s.csv").open(encoding="utf-8") as fh:
        water = [row["water_on_todays_map"] == "True" for row in csv.DictReader(fh)]
    places = json.loads((ROOT / "site/places.json").read_text(encoding="utf-8"))
    page = (ROOT / "site/index.html").read_text(encoding="utf-8").replace("\u00a0", " ")
    assert [bool(place[2]) for place in places] == water
    assert f"{_thousands(len(water))} platser" in page
    assert f"Vatten på dagens karta ({_thousands(sum(water))})" in page
    assert f"Inget vatten på dagens karta ({_thousands(len(water) - sum(water))})" in page
