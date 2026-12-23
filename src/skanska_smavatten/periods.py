"""Prepared photographs of the report's sheets from the 1940s, 1985 and 1998 to 2002 (docs/model_protocol_v3.md).

A photograph is named by its period ("1940", "1980" or "2000", as in the report) and its sheet
code. The 1940s photographs are those of protocol 2; the later ones, with their own report
points and masks, come from pipeline/20_later_photos.py.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from skanska_smavatten.sheets import SheetData, load_sheet

FIRST_PERIOD = "1940"


@dataclass(frozen=True)
class Photographs:
    """Where the prepared photographs lie, and which sheets each later period covers.

    Attributes:
        prepared: Directory with one <sheet>.npz per 1940s photograph.
        later: Directory of the later photographs: <period>.json and prepared/<period>/<sheet>.npz.
        settings: The configuration of the later photographs, config/later_photos.yaml.
    """

    prepared: Path
    later: Path
    settings: dict

    def sheets(self, period: str, codes: list[str]) -> list[str]:
        """The given sheets that have a photograph from a period, in the order given."""
        if period == FIRST_PERIOD:
            return list(codes)
        missing = self.settings["photographs"][period].get("missing_squares", [])
        return [code for code in codes if code[:2] not in missing]

    def path(self, period: str, code: str) -> Path:
        """The file of one prepared photograph."""
        return (self.prepared if period == FIRST_PERIOD else self.later / "prepared" / period) / f"{code}.npz"

    def load(self, period: str, code: str) -> SheetData:
        """Reads one photograph with the report's points of its period.

        A later photograph must have passed the checks of pipeline/20_later_photos.py and hold
        points with the shift that the configuration sets for its period.

        Raises:
            SystemExit: If the photograph is missing, failed a check, or is of another sheet or period.
        """
        path = self.path(period, code)
        if not path.exists():
            raise SystemExit(f"{path.as_posix()} is missing")
        data = load_sheet(path)
        if data.sheet != code:
            raise SystemExit(f"{path.as_posix()} holds sheet {data.sheet}")
        if period != FIRST_PERIOD:
            log = json.loads((self.later / f"{period}.json").read_text(encoding="utf-8"))["sheets"]
            if code not in log or log[code]["faults"]:
                raise SystemExit(f"the {period}s photograph of {code} has not passed the checks of step 20")
            if not np.allclose(data.offset_m, self.settings["print_offset_m"][period]):
                raise SystemExit(f"{path.as_posix()} has points shifted by {data.offset_m}, not those of the {period}s")
        return data
