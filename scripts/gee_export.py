"""Export date-matched Sentinel-2 + Landsat 8/9 pairs for the Kathmandu Valley from Google Earth Engine.

Skeleton only: fill in the TODOs, then run locally after `earthengine authenticate`.
"""
import ee

BBOX = [85.20, 27.55, 85.55, 27.85]      # west, south, east, north (refine as needed)
START, END = "2022-11-01", "2023-03-31"  # TODO: choose low-cloud season(s)
MAX_DAY_GAP = 2                          # max days between Sentinel-2 and Landsat scene
DRIVE_FOLDER = "lst_downscaling_nepal"


def main() -> None:
    ee.Initialize()
    aoi = ee.Geometry.Rectangle(BBOX)

    # TODO 1: Landsat 8/9 Collection 2 Level 2 (LANDSAT/LC08/C02/T1_L2, LANDSAT/LC09/C02/T1_L2)
    #         cloud-mask with QA_PIXEL, compute LST from ST_B10 (scale 0.00341802, offset 149.0, Kelvin)
    # TODO 2: Sentinel-2 surface reflectance (COPERNICUS/S2_SR_HARMONIZED), cloud-mask,
    #         compute NDVI, NDBI, MNDWI
    # TODO 3: match scenes within MAX_DAY_GAP days
    # TODO 4: add DEM (e.g. USGS/SRTMGL1_003) and export aligned GeoTIFFs to Drive
    raise NotImplementedError("Fill in the GEE steps above.")


if __name__ == "__main__":
    main()