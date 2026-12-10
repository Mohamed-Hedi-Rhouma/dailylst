#!/usr/bin/env python
"""Download ECOSTRESS lst of the test aois, clear morning passes only, on their 30 m landsat grid.

Run:     python -m dailylst.data.download_ecostress
Output:  <OUT_DIR>/test/<aoi>/<pass>/ecostress.tif, <OUT_DIR>/test/<aoi>/metadata.json
"""

import json                                      # metadata file
import logging                                   # structured logging
from collections import defaultdict              # tiles grouped by acquisition
from concurrent.futures import ThreadPoolExecutor  # aois in parallel
from datetime import datetime, timezone          # utc time of the acquisition
from pathlib import Path                         # file paths

import ee                                        # earth engine api

from dailylst.data.earth_engine import Aoi, Grid, aoi_grid, day_mosaic, download_image, init_earth_engine, read_aois
from dailylst.data.sensors import LANDSAT_LST, METADATA_FILE

logger = logging.getLogger(__name__)

# =============================================================================
# Config
# =============================================================================
ROOT = "/home/mrhouma/Documents/dailylst/dailylst"   # the repo
AOI_DIR = f"{ROOT}/src/dailylst/data/aois"        # train/ and test/ aoi files
OUT_DIR = "ecostress_lst"   # download root
EE_PROJECT = "get-eo-data-500210"                # earth engine cloud project
SPLIT = "test"                                   # aois/test/ folder
VAL_TILES = ("22NBL", "30NUM", "30SWG", "31TCJ", "31UES", "32TPT", "32UMU", "33VWJ", "34TFQ")   # used to pick best.ckpt
LOCAL_HOURS = (9.0, 12.0)                        # local solar time window, landsat passes around 10:30
MIN_CLEAR = 0.7                                  # min share of the aoi with a clear land lst
DRY_RUN = False                                  # True: only count, no download
NB_WORKERS = 4                                   # aois in parallel

# Earth Engine names
COLLECTION = "NASA/ECOSTRESS/L2T_LSTE/V2"        # 70 m tiles, lst in kelvin
VALUE_BANDS = ("LST", "LST_err", "view_zenith")  # bilinear to 30 m
MASK_BANDS = ("cloud", "water", "QC")            # nearest, bit flags
FILL = -9999.0                                   # no data in the tif
CHECK_SCALE_M = 70                               # pixel size for the clear share
SAME_PASS_MS = 5 * 60 * 1000                     # tiles less than 5 minutes apart are one acquisition


# =============================================================================
# Acquisitions
# =============================================================================
def aoi_tiles(aoi: Aoi) -> ee.ImageCollection:
    """Every ecostress tile over the aoi, in its dates."""
    return ee.ImageCollection(COLLECTION).filterBounds(aoi.region()).filterDate(aoi.start_date, aoi.end_date)


def clear_land(image: ee.Image) -> ee.Image:
    """1 where clear land lst, 0 elsewhere."""
    has_lst = image.select("LST").mask().gt(0)
    no_cloud = image.select("cloud").bitwiseAnd(1).eq(0)
    no_water = image.select("water").bitwiseAnd(1).eq(0)
    return has_lst.And(no_cloud).And(no_water).unmask(0).rename("clear")


def clear_share(image: ee.Image, aoi: Aoi) -> ee.Number:
    """Share of the aoi with a clear land lst."""
    stats = clear_land(image).reduceRegion(ee.Reducer.mean(), aoi.region(), CHECK_SCALE_M, crs=aoi.crs, maxPixels=1e8)
    return stats.get("clear")


def aoi_longitude(aoi: Aoi) -> float:
    """Longitude of the aoi center, for the local solar time."""
    return aoi.region().centroid(1).transform("EPSG:4326", 1).coordinates().get(0).getInfo()


def group_tiles(rows: list, longitude: float) -> dict[str, dict]:
    """Tiles of the same pass grouped, keyed by utc time like '2022-05-19T10-24'."""
    passes = defaultdict(list)
    for tile_id, time_ms in sorted(rows, key=lambda row: row[1]):
        last = passes[max(passes)] if passes else None
        if last and time_ms - last[0][1] <= SAME_PASS_MS:
            last.append((tile_id, time_ms))
        else:
            passes[time_ms].append((tile_id, time_ms))
    acquisitions = {}
    for start_ms, tiles in passes.items():
        when = datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc)
        local_hour = (when.hour + when.minute / 60 + longitude / 15) % 24       # local solar time
        acquisitions[when.strftime("%Y-%m-%dT%H-%M")] = {
            "time_utc": when.isoformat(),
            "local_hour": round(local_hour, 2),
            "tiles": [tile_id for tile_id, _ in tiles],
        }
    return acquisitions


def morning(acquisitions: dict[str, dict]) -> dict[str, dict]:
    """Only the acquisitions inside LOCAL_HOURS."""
    low, high = LOCAL_HOURS
    return {key: a for key, a in acquisitions.items() if low <= a["local_hour"] <= high}


def acquisition_mosaic(tiles: ee.ImageCollection) -> ee.Image:
    """Tiles of one pass as one image: values bilinear, masks nearest."""
    values = day_mosaic(tiles, "bilinear").select(list(VALUE_BANDS))
    masks = day_mosaic(tiles, "nearest").select(list(MASK_BANDS))
    return values.addBands(masks)


def to_file(mosaic: ee.Image) -> ee.Image:
    """Float bands, FILL where no data."""
    return mosaic.toFloat().unmask(FILL, False)


# =============================================================================
# Download
# =============================================================================
def write_metadata(aoi: Aoi, grid: Grid, longitude: float, nb_all: int, acquisitions: dict, path: Path) -> None:
    """Aoi, grid, filters and every kept acquisition."""
    metadata = {
        "name": aoi.name,
        "split": aoi.split,
        "sensor": "ecostress",
        "collection": COLLECTION,
        "bands": [band.lower() for band in VALUE_BANDS + MASK_BANDS],
        "fill": FILL,
        "crs": grid.crs,
        "transform": list(grid.transform),
        "width": grid.width,
        "height": grid.height,
        "start_date": aoi.start_date,
        "end_date": aoi.end_date,
        "longitude": round(longitude, 4),
        "local_hours": list(LOCAL_HOURS),
        "min_clear": MIN_CLEAR,
        "nb_acquisitions_all": nb_all,
        "acquisitions": acquisitions,
    }
    path.write_text(json.dumps(metadata, indent=2))


def download_aoi(aoi: Aoi, out_dir: Path) -> None:
    """Clear morning acquisitions of one aoi, then its metadata.json."""
    aoi_dir = out_dir / aoi.split / aoi.name
    aoi_dir.mkdir(parents=True, exist_ok=True)
    grid = aoi_grid(aoi, LANDSAT_LST)                       # the 30 m grid of the landsat targets
    longitude = aoi_longitude(aoi)
    tiles = aoi_tiles(aoi)
    rows = tiles.reduceColumns(ee.Reducer.toList(2), ["system:index", "system:time_start"]).get("list").getInfo()
    every = group_tiles(rows, longitude)
    candidates = morning(every)

    kept = {}
    for key, acquisition in candidates.items():
        mosaic = acquisition_mosaic(tiles.filter(ee.Filter.inList("system:index", acquisition["tiles"])))
        acquisition["clear"] = round(clear_share(mosaic, aoi).getInfo() or 0.0, 3)
        if acquisition["clear"] < MIN_CLEAR:
            continue
        if not DRY_RUN:
            (aoi_dir / key).mkdir(exist_ok=True)
        acquisition["downloaded"] = False if DRY_RUN else download_image(to_file(mosaic), grid, aoi_dir / key / "ecostress.tif")
        kept[key] = acquisition

    write_metadata(aoi, grid, longitude, len(every), kept, aoi_dir / METADATA_FILE)
    logger.info("%s: %d acquisitions, %d in the morning, %d clear%s",
                aoi.name, len(every), len(candidates), len(kept), " (dry run)" if DRY_RUN else "")


def safe_download_aoi(aoi: Aoi, out_dir: Path) -> None:
    """download_aoi that logs an error instead of stopping the other aois."""
    try:
        download_aoi(aoi, out_dir)
    except Exception as e:
        logger.error("%s failed: %s", aoi.name, e)


# =============================================================================
# Main
# =============================================================================
def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    init_earth_engine(EE_PROJECT)
    aois = [aoi for aoi in read_aois(AOI_DIR) if aoi.split == SPLIT and aoi.name[:5] not in VAL_TILES]
    out_dir = Path(OUT_DIR)
    logger.info("%d %s aois -> %s | local %.1f-%.1f h | clear >= %.0f%% | %s",
                len(aois), SPLIT, out_dir, *LOCAL_HOURS, 100 * MIN_CLEAR, "dry run" if DRY_RUN else "download")

    with ThreadPoolExecutor(max_workers=NB_WORKERS) as pool:
        for aoi in aois:
            pool.submit(safe_download_aoi, aoi, out_dir)
    logger.info("all aois done")


if __name__ == "__main__":
    main()