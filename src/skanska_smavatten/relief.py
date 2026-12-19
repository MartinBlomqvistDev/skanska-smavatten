"""Local relief from Lantmäteriet's terrain model (Markhöjdmodell), on a sheet's image grid.

The terrain model is published as 10 x 10 km cloud-optimised GeoTIFFs at 1 m in the collection
dtm-cog of Lantmäteriet's STAC API for height data. Horizontal coordinates are SWEREF 99 TM and
heights are in RH 2000 (EPSG:5845). Only the window over a grid is read from each file, with HTTP
range requests. Item search is open; reading the files needs a Geotorget login with access to
Markhöjdmodell Nedladdning, sent as HTTP Basic auth.

The relief band of protocol 2, variant B, is the elevation minus a copy smoothed with a Gaussian:
a depression reads as a negative value.
"""

import json
import math
import os
import urllib.parse
import urllib.request
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.enums import MaskFlags
from rasterio.io import DatasetReader
from rasterio.windows import Window
from scipy.ndimage import gaussian_filter

from skanska_smavatten.geo import SWEREF99TM, WGS84
from skanska_smavatten.imagery import USER_AGENT
from skanska_smavatten.sheets import world_to_pixels

STAC_URL = "https://api.lantmateriet.se/stac-hojd/v1"
COLLECTION = "dtm-cog"
CRS_CODES = ("EPSG:5845", "EPSG:3006")  # SWEREF 99 TM + RH 2000, or SWEREF 99 TM alone
MIN_WEIGHT = 0.999  # share of a resampled pixel's bilinear weight that must fall on valid data


@dataclass(frozen=True)
class ReliefData:
    """The relief band of one sheet, on the sheet's image grid.

    Attributes:
        sheet: Economic map sheet code.
        relief: float32 elevation minus its Gaussian-smoothed copy, in metres; 0 where invalid.
            Same shape as the sheet's image.
        valid: True where the terrain model has data. Boolean, same shape as relief.
        transform: Pixel to SWEREF 99 TM affine transform, equal to the sheet's.
        sigma_m: Gaussian sigma of the smoothing, in metres.
        items: Ids of the STAC items the band was read from.
    """

    sheet: str
    relief: np.ndarray
    valid: np.ndarray
    transform: Affine
    sigma_m: float
    items: tuple[str, ...]


def grid_bounds(shape: tuple[int, int], transform: Affine) -> tuple[float, float, float, float]:
    """Outer edges of a north-up grid.

    Args:
        shape: (rows, cols) of the grid.
        transform: Pixel to world affine transform, without rotation.

    Returns:
        (west, south, east, north) in the transform's units.
    """
    rows, cols = shape
    return transform.c, transform.f + rows * transform.e, transform.c + cols * transform.a, transform.f


def read_credentials(env_file: Path) -> tuple[str, str]:
    """Lantmäteriet's Basic auth user and password, from the environment or an .env file.

    LM_USER and LM_PASSWORD in the environment take precedence over the file. The file holds
    KEY=VALUE lines; blank lines and lines starting with # are skipped, and quotes around a
    value are removed. The values are never printed.

    Args:
        env_file: Path to the .env file; it may be missing if the environment holds both.

    Returns:
        (user, password).

    Raises:
        KeyError: If either value is found in neither place.
    """
    values: dict[str, str] = {}
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():  # a BOM would hide the first key
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip("'\"")
    values.update({k: os.environ[k] for k in ("LM_USER", "LM_PASSWORD") if k in os.environ})
    missing = [k for k in ("LM_USER", "LM_PASSWORD") if not values.get(k)]
    if missing:
        raise KeyError(f"Set {' and '.join(missing)} in {env_file} or in the environment")
    return values["LM_USER"], values["LM_PASSWORD"]


def gdal_options(user: str, password: str) -> dict[str, str]:
    """GDAL configuration for reading Lantmäteriet's cloud-optimised GeoTIFFs over HTTP, for rasterio.Env.

    The options live only in this process. Directory listing is turned off so that opening a
    file costs one request, and consecutive ranges are merged.

    Args:
        user: Geotorget user name.
        password: Geotorget password.

    Returns:
        GDAL configuration options as keyword arguments for rasterio.Env.
    """
    return {
        "GDAL_HTTP_AUTH": "BASIC",
        "GDAL_HTTP_USERPWD": f"{user}:{password}",
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        "GDAL_HTTP_MAX_RETRY": "3",
        "GDAL_HTTP_RETRY_DELAY": "2",
    }


def _get_json(url: str) -> dict:
    """Fetches a URL with the project's user agent and parses the JSON body."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def item_bbox(item: dict) -> tuple[float, float, float, float] | None:
    """The SWEREF 99 TM extent of a STAC item, from proj:bbox on its data asset or properties.

    Args:
        item: A STAC item as parsed JSON.

    Returns:
        (west, south, east, north) in metres, or None when the item does not give one. A
        three-dimensional proj:bbox (west, south, bottom, east, north, top) is reduced to two.

    Raises:
        ValueError: If proj:bbox holds neither four nor six numbers.
    """
    for source in (item.get("assets", {}).get("data", {}), item.get("properties", {})):
        if "proj:bbox" in source:
            box = [float(v) for v in source["proj:bbox"]]
            if len(box) == 6:
                box = [box[0], box[1], box[3], box[4]]
            if len(box) != 4:
                raise ValueError(f"Item {item.get('id')} has a proj:bbox of {len(box)} numbers")
            return box[0], box[1], box[2], box[3]
    return None


def item_crs(item: dict) -> str | None:
    """The coordinate system of a STAC item, from proj:code or proj:epsg on its data asset or properties.

    Args:
        item: A STAC item as parsed JSON.

    Returns:
        The code as 'EPSG:<number>' or as given in proj:code, or None when the item gives none.
    """
    for source in (item.get("assets", {}).get("data", {}), item.get("properties", {})):
        if source.get("proj:code"):
            return str(source["proj:code"])
        if source.get("proj:epsg") is not None:
            return f"EPSG:{int(source['proj:epsg'])}"
    return None


def items_covering(features: list[dict], bounds: tuple[float, float, float, float]) -> list[dict]:
    """The items whose SWEREF 99 TM extent overlaps bounds, sorted by id.

    Items without a projected extent are kept, since they cannot be ruled out.

    Args:
        features: STAC items as parsed JSON.
        bounds: (west, south, east, north) in SWEREF 99 TM metres.

    Returns:
        The overlapping items, each once, sorted by id.

    Raises:
        ValueError: If an item is in another coordinate system than SWEREF 99 TM.
    """
    w, s, e, n = bounds
    keep: dict[str, dict] = {}
    for item in features:
        code = item_crs(item)
        if code is not None and code not in CRS_CODES:
            raise ValueError(f"Item {item['id']} is in {code}, not SWEREF 99 TM")
        box = item_bbox(item)
        if box is None or (box[0] < e and box[2] > w and box[1] < n and box[3] > s):
            keep[item["id"]] = item
    return [keep[k] for k in sorted(keep)]


def search_features(bounds: tuple[float, float, float, float], stac_url: str, collection: str | None = None) -> list[dict]:
    """All STAC items whose WGS84 footprint meets a SWEREF 99 TM box, as the API returns them.

    The search takes a WGS84 box; the SWEREF 99 TM box is converted with densified edges.
    Result pages are followed. Nothing is filtered on the items' own extents.

    Args:
        bounds: (west, south, east, north) in SWEREF 99 TM metres.
        stac_url: Root of the STAC API.
        collection: Collection to search, or None for every collection.

    Returns:
        The items in the order the API returns them.
    """
    lon0, lat0, lon1, lat1 = Transformer.from_crs(SWEREF99TM, WGS84, always_xy=True).transform_bounds(
        *bounds, densify_pts=21
    )
    params = {"bbox": f"{lon0},{lat0},{lon1},{lat1}", "limit": 100}
    if collection is not None:
        params = {"collections": collection, **params}
    url: str | None = f"{stac_url}/search?{urllib.parse.urlencode(params)}"
    features: list[dict] = []
    while url:
        page = _get_json(url)
        features.extend(page.get("features", []))
        url = next((link["href"] for link in page.get("links", []) if link.get("rel") == "next"), None)
    return features


def search_items(
    bounds: tuple[float, float, float, float], stac_url: str = STAC_URL, collection: str = COLLECTION
) -> list[dict]:
    """Finds the terrain model items covering a SWEREF 99 TM box.

    The result of search_features is filtered on each item's own SWEREF 99 TM extent.

    Args:
        bounds: (west, south, east, north) in SWEREF 99 TM metres.
        stac_url: Root of the STAC API.
        collection: Collection to search.

    Returns:
        The items overlapping bounds, sorted by id.
    """
    return items_covering(search_features(bounds, stac_url, collection), bounds)


def source_mask(src: DatasetReader, window: Window, data: np.ndarray) -> np.ndarray:
    """Where the first band of a raster has data, over a window already read.

    A mask derived from the nodata value is computed from the data in hand, which is what GDAL's
    nodata mask gives without reading the blocks a second time. An internal mask or an alpha
    band is read with read_masks.

    Args:
        src: Open raster.
        window: Window of the first band that data holds.
        data: The band's values over the window, as read.

    Returns:
        Boolean array of data's shape, True where the raster has data.
    """
    flags = src.mask_flag_enums[0]
    if MaskFlags.all_valid in flags:
        return np.ones(data.shape, bool)
    if MaskFlags.nodata in flags and src.nodata is not None:
        return data != np.float32(src.nodata)
    return src.read_masks(1, window=window) > 0


def mosaic_onto_grid(
    sources: Iterable[DatasetReader], shape: tuple[int, int], transform: Affine
) -> tuple[np.ndarray, np.ndarray]:
    """Resamples the first band of one or more rasters bilinearly onto a target grid.

    The sources must share one pixel grid, as the terrain model's tiles do. Each source is read
    only over the window the target needs. The windows are mosaicked on the source grid first,
    so that target pixels at a tile edge interpolate across it. A target pixel is valid when the
    valid source pixels around it carry at least MIN_WEIGHT of its bilinear weight; its value
    is then the weighted mean of those pixels. Nodata, pixels outside a raster's own mask or
    alpha band, and non-finite values are invalid.

    Args:
        sources: Open rasters; an overlap is taken from the first source that has data there.
        shape: (rows, cols) of the target grid.
        transform: Pixel to world affine transform of the target grid, north-up and in the
            sources' coordinate system.

    Returns:
        float32 values (0 where invalid) and a boolean validity mask, both of the given shape.

    Raises:
        ValueError: If the target grid is rotated or the sources do not share a pixel grid.
    """
    if transform.b != 0 or transform.d != 0 or transform.a <= 0 or transform.e >= 0:
        raise ValueError("The target grid must be north-up without rotation")
    sources = list(sources)
    if not sources:
        return np.zeros(shape, np.float32), np.zeros(shape, bool)
    ref = sources[0].transform
    res_x, res_y = ref.a, -ref.e
    for src in sources:
        t = src.transform
        cx, cy = (t.c - ref.c) / res_x, (ref.f - t.f) / res_y
        if t.b or t.d or t.a != res_x or -t.e != res_y or abs(cx - round(cx)) > 1e-6 or abs(cy - round(cy)) > 1e-6:
            raise ValueError("The sources do not share one north-up pixel grid")

    rows, cols = shape
    # Target pixel centres in the first source's pixel coordinates, with source centres at integers.
    # Both grids are north-up, so target columns map to source columns and rows to rows on their own.
    xs = transform.c + (np.arange(cols) + 0.5) * transform.a
    ys = transform.f + (np.arange(rows) + 0.5) * transform.e
    u = world_to_pixels(np.column_stack([xs, np.full(cols, ref.f)]), ref)[:, 1]
    v = world_to_pixels(np.column_stack([np.full(rows, ref.c), ys]), ref)[:, 0]
    j0, i0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    wx, wy = (u - j0).astype(np.float32), (v - i0).astype(np.float32)
    c_lo, c_hi, r_lo, r_hi = int(j0.min()), int(j0.max()) + 2, int(i0.min()), int(i0.max()) + 2

    buf = np.zeros((r_hi - r_lo, c_hi - c_lo), np.float32)
    ok = np.zeros(buf.shape, bool)
    for src in sources:
        tc = round((src.transform.c - ref.c) / res_x)
        tr = round((ref.f - src.transform.f) / res_y)
        a0, a1 = max(c_lo, tc), min(c_hi, tc + src.width)
        b0, b1 = max(r_lo, tr), min(r_hi, tr + src.height)
        if a0 >= a1 or b0 >= b1:
            continue
        window = Window(a0 - tc, b0 - tr, a1 - a0, b1 - b0)
        data = src.read(1, window=window, out_dtype="float32")
        good = np.isfinite(data) & source_mask(src, window, data)
        sub = (slice(b0 - r_lo, b1 - r_lo), slice(a0 - c_lo, a1 - c_lo))
        take = good & ~ok[sub]
        buf[sub][take] = data[take]
        ok[sub] |= take

    jj, ii = j0 - c_lo, i0 - r_lo

    def bilinear(a: np.ndarray) -> np.ndarray:
        """Interpolates a source-grid array at the target centres, columns first."""
        across = a[:, jj] * (1 - wx) + a[:, jj + 1] * wx
        return across[ii, :] * (1 - wy)[:, None] + across[ii + 1, :] * wy[:, None]

    weight = bilinear(ok.astype(np.float32))
    total = bilinear(np.where(ok, buf, np.float32(0)))
    valid = weight >= MIN_WEIGHT
    values = np.zeros(shape, np.float32)
    values[valid] = total[valid] / weight[valid]
    return values, valid


def read_dtm(hrefs: list[str], shape: tuple[int, int], transform: Affine) -> tuple[np.ndarray, np.ndarray]:
    """Reads the terrain model over a SWEREF 99 TM grid from cloud-optimised GeoTIFFs over HTTP.

    Call it inside rasterio.Env(**gdal_options(user, password)).

    Args:
        hrefs: URLs of the tiles, as given by the data assets of search_items.
        shape: (rows, cols) of the target grid.
        transform: Pixel to SWEREF 99 TM affine transform of the target grid.

    Returns:
        float32 elevations in metres (0 where invalid) and a boolean validity mask.
    """
    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(f"/vsicurl/{href}")) for href in hrefs]
        return mosaic_onto_grid(sources, shape, transform)


def high_pass(elevation: np.ndarray, valid: np.ndarray, sigma_px: float) -> np.ndarray:
    """Elevation minus its Gaussian-smoothed copy, with nodata left out of the smoothing.

    The smoothing is a normalised convolution: the Gaussian of the valid elevations divided by
    the Gaussian of the validity mask. Near the sea, a lake without data or the grid edge, the
    smoothed surface is therefore the weighted mean of the valid pixels only, and no fill value
    pulls it up or down. Elevations are centred on their valid mean before the float32
    convolution, which keeps its rounding error far below a millimetre.

    Args:
        elevation: Elevations in metres; values where valid is False are ignored.
        valid: Boolean mask of valid elevations, same shape.
        sigma_px: Gaussian sigma in pixels.

    Returns:
        float32 relief in metres, negative in depressions; 0 where valid is False.
    """
    if not valid.any():
        return np.zeros(elevation.shape, np.float32)
    centred = np.where(valid, elevation - np.float32(elevation[valid].mean()), np.float32(0)).astype(np.float32)
    weight = gaussian_filter(valid.astype(np.float32), sigma_px, mode="constant")
    smooth = gaussian_filter(centred, sigma_px, mode="constant")
    return np.where(valid, centred - smooth / np.where(valid, weight, np.float32(1)), np.float32(0)).astype(np.float32)


def relief_for_grid(
    shape: tuple[int, int], transform: Affine, sigma_m: float, stac_url: str = STAC_URL
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Searches, reads and high-pass filters the terrain model over one grid.

    Call it inside rasterio.Env(**gdal_options(user, password)).

    Args:
        shape: (rows, cols) of the grid.
        transform: Pixel to SWEREF 99 TM affine transform of the grid, north-up.
        sigma_m: Gaussian sigma of the smoothing, in metres.
        stac_url: Root of the STAC API.

    Returns:
        The relief (float32, 0 where invalid), its validity mask, and the ids of the items read.

    Raises:
        ValueError: If no item covers the grid.
    """
    items = search_items(grid_bounds(shape, transform), stac_url)
    if not items:
        raise ValueError(f"No {COLLECTION} item covers {grid_bounds(shape, transform)}")
    elevation, valid = read_dtm([item["assets"]["data"]["href"] for item in items], shape, transform)
    sigma_px = sigma_m / transform.a
    return high_pass(elevation, valid, sigma_px), valid, tuple(item["id"] for item in items)


def lowest_within(band: np.ndarray, valid: np.ndarray, points: np.ndarray, radius_px: float) -> np.ndarray:
    """For each point, the lowest valid band value at pixel centres within a radius of it.

    Args:
        band: 2-D array of values.
        valid: Boolean mask of the same shape; other pixels are ignored.
        points: (n, 2) array of (row, col) pixel coordinates, with pixel centres at integers.
        radius_px: Radius in pixels; a pixel counts when the distance from the point to its
            centre is at most this.

    Returns:
        (n,) float64 array; NaN for a point with no valid pixel within the radius.
    """
    rows, cols = band.shape
    out = np.full(len(points), np.nan)
    for k, (pr, pc) in enumerate(np.asarray(points, dtype=float)):
        r0, r1 = max(math.ceil(pr - radius_px), 0), min(math.floor(pr + radius_px) + 1, rows)
        c0, c1 = max(math.ceil(pc - radius_px), 0), min(math.floor(pc + radius_px) + 1, cols)
        if r0 >= r1 or c0 >= c1:
            continue
        ii, jj = np.mgrid[r0:r1, c0:c1]
        near = ((ii - pr) ** 2 + (jj - pc) ** 2 <= radius_px**2) & valid[r0:r1, c0:c1]
        if near.any():
            out[k] = float(band[r0:r1, c0:c1][near].min())
    return out


def save_relief(data: ReliefData, path: Path) -> None:
    """Writes a relief band to an uncompressed .npz file that load_relief reads back.

    The file is written under a temporary name next to path and then renamed, so an
    interrupted write never leaves a partial file at path.

    Args:
        data: Relief band to write.
        path: Output file, written under exactly this name; missing parent directories are
            created.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    try:
        with partial.open("wb") as fh:
            np.savez(
                fh,
                relief=data.relief.astype(np.float32),
                valid=data.valid,
                transform=np.array(data.transform)[:6],
                sigma_m=np.array(data.sigma_m),
                items=np.array(data.items, dtype=str),
                sheet=np.array(data.sheet),
            )
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def load_relief(path: Path) -> ReliefData:
    """Reads a relief band written by save_relief.

    Args:
        path: The .npz file.

    Returns:
        The relief band as it was saved.
    """
    z = np.load(path)
    return ReliefData(
        sheet=str(z["sheet"]),
        relief=z["relief"],
        valid=z["valid"],
        transform=Affine(*z["transform"]),
        sigma_m=float(z["sigma_m"]),
        items=tuple(str(i) for i in z["items"]),
    )
