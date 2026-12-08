"""Export date-matched Sentinel-2 + Landsat 8/9 stacks for the Kathmandu Valley (Google Earth Engine).

Run from the project root, after ee.Authenticate() in the same Colab session:
    python scripts/gee_export.py --start 2022-12-01 --end 2023-02-28 --max-scenes 3 \
        --existing /content/drive/MyDrive/lst_nepal_raw
Nothing is exported unless you add --export (without it, it only lists scenes).

Exported band order (11 bands, float32, nodata = -9999):
    B2, B3, B4, B8, B11, B12, NDVI, NDBI, MNDWI, elevation, LST_K
The first 10 are model inputs; the last (LST_K, Kelvin) is the target.
"""
import argparse
import os

import ee

PROJECT = "uhi-research-2025"
BBOX = [85.20, 27.55, 85.55, 27.85]   # west, south, east, north
MAX_DAY_GAP = 2        # max days between Landsat and Sentinel-2 scenes
MIN_VALID = 0.70       # min fraction of the area with cloud-free LST
DRIVE_FOLDER = "lst_nepal_raw"
CRS = "EPSG:32645"     # UTM zone 45N (Kathmandu)

S2_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]


def mask_landsat_lst(img):
    """LST in Kelvin, with cloud, cirrus, shadow and dilated cloud masked."""
    qa = img.select("QA_PIXEL")
    clear = qa.bitwiseAnd(0b11110).eq(0)
    lst = img.select("ST_B10").multiply(0.00341802).add(149.0).rename("LST_K")
    return lst.updateMask(clear)


def mask_s2(img):
    """Surface reflectance (0-1), masking bad pixels using the SCL layer."""
    scl = img.select("SCL")
    bad = scl.eq(1).Or(scl.eq(3)).Or(scl.eq(8)).Or(scl.eq(9)).Or(scl.eq(10))
    return img.select(S2_BANDS).multiply(0.0001).updateMask(bad.Not())


def add_indices(img):
    ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndbi = img.normalizedDifference(["B11", "B8"]).rename("NDBI")
    mndwi = img.normalizedDifference(["B3", "B11"]).rename("MNDWI")
    return img.addBands([ndvi, ndbi, mndwi])


def main(a):
    ee.Initialize(project=PROJECT)
    aoi = ee.Geometry.Rectangle(BBOX)
    existing = os.listdir(a.existing) if a.existing and os.path.isdir(a.existing) else []
    print(f"{len(existing)} files already in {a.existing}" if a.existing else "no --existing folder given")

    landsat = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
        .filterBounds(aoi)
        .filterDate(a.start, a.end)
        .filter(ee.Filter.lt("CLOUD_COVER", a.max_cloud))
        .sort("system:time_start")
    )
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
    )
    dem = ee.Image("USGS/SRTMGL1_003").select("elevation").resample("bilinear")

    rows = (
        landsat.reduceColumns(ee.Reducer.toList(2), ["system:index", "system:time_start"])
        .get("list")
        .getInfo()
    )
    print(f"{len(rows)} Landsat candidates between {a.start} and {a.end} (cloud < {a.max_cloud}%)\n")

    selected = []
    for idx, t in rows:
        t0 = ee.Date(t)
        date = t0.format("YYYY-MM-dd").getInfo()
        if any(idx in f for f in existing):
            print(f"{date}  {idx}  already exported -> skip")
            continue
        win = s2.filterDate(t0.advance(-MAX_DAY_GAP, "day"), t0.advance(MAX_DAY_GAP + 1, "day"))
        n_s2 = win.size().getInfo()
        if n_s2 == 0:
            print(f"{date}  {idx}  no Sentinel-2 within {MAX_DAY_GAP} days -> skip")
            continue
        img = ee.Image(landsat.filter(ee.Filter.eq("system:index", idx)).first())
        lst = mask_landsat_lst(img)
        valid = lst.mask().reduceRegion(ee.Reducer.mean(), aoi, 90, maxPixels=1e9).get("LST_K").getInfo() or 0
        keep = valid >= MIN_VALID
        print(f"{date}  {idx}  S2 scenes: {n_s2}  valid LST: {valid:.0%}  -> {'KEEP' if keep else 'skip'}")
        if keep:
            selected.append((idx, date, win, lst))

    if len(selected) > a.max_scenes:      # spread the picks evenly across the window
        step = (len(selected) - 1) / max(a.max_scenes - 1, 1)
        selected = [selected[round(i * step)] for i in range(a.max_scenes)]
    print(f"\n{len(selected)} scene(s) selected:")
    for idx, date, _, _ in selected:
        print(f"  {date}  {idx}")

    if not a.export:
        print("\nDry run, nothing exported. Add --export to start the exports.")
        return

    for idx, date, win, lst in selected:
        comp = add_indices(win.map(mask_s2).median())
        stack = comp.addBands(dem).addBands(lst.resample("bilinear")).unmask(-9999).float()
        task = ee.batch.Export.image.toDrive(
            image=stack,
            description=f"kathmandu_{date}",
            folder=DRIVE_FOLDER,
            fileNamePrefix=f"kathmandu_{date}_{idx}",
            region=aoi,
            scale=10,
            crs=CRS,
            maxPixels=1e9,
            fileFormat="GeoTIFF",
        )
        task.start()
        print(f"started export: {date} {idx}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="e.g. 2022-12-01")
    ap.add_argument("--end", required=True, help="e.g. 2023-02-28")
    ap.add_argument("--max-scenes", type=int, default=3)
    ap.add_argument("--max-cloud", type=int, default=20, help="scene-level cloud %% filter")
    ap.add_argument("--existing", default=None, help="Drive folder with already exported tifs (to skip them)")
    ap.add_argument("--export", action="store_true", help="actually start the exports")
    main(ap.parse_args())