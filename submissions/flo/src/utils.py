import rasterio
from rasterio.enums import Resampling
import numpy as np
import torch
from src.config import (
    S1_CLIP_MIN,
    S1_CLIP_MAX,
    S1_SCALE_OFFSET,
    S1_SCALE_DIVISOR
)

def preprocess_sar(tile_path):
    """
    Loads and normalizes Sentinel-1 SAR tiles to match the exact
    preprocessing used during training on Sen1Floods11.
    """
    with rasterio.open(tile_path) as src:
        # Read VV and VH bands (Bands 1 and 2)
        # Use 512x512 to match training resolution (NOT 224x224)
        arr = src.read(
            [1, 2],
            out_shape=(2, 512, 512),
            resampling=Resampling.bilinear
        ).astype(np.float32)

        # Extract Lat/Lon from metadata for the final JSON downlink payload
        bounds = src.bounds
        center_lat = (bounds.top + bounds.bottom) / 2
        center_lon = (bounds.left + bounds.right) / 2

    # FIX: Clean NaN/Inf BEFORE normalization — Sen1Floods11 has nodata pixels
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    # --- ORBITAL NORMALIZATION ---
    # Clip-and-Scale: converts raw dB values into [0, 1] range
    arr = np.clip(arr, S1_CLIP_MIN, S1_CLIP_MAX)
    arr = (arr + S1_SCALE_OFFSET) / S1_SCALE_DIVISOR

    # Convert to PyTorch tensor [Batch=1, Channels=2, H=512, W=512]
    tensor = torch.from_numpy(arr).unsqueeze(0)

    return tensor, (center_lat, center_lon)


def calculate_area(flood_mask):
    """
    Converts the binary prediction mask into real-world square meters.
    Sentinel-1 at 10m resolution: 1 pixel = 100 sqm.
    """
    flooded_pixels = np.sum(flood_mask == 1)
    area_sqm = float(flooded_pixels * 100)
    return area_sqm
def get_affected_population(lat, lon, area_sqm, pd_path="data/gha_pd_2020_1km.tif"):
    """
    Calculates estimated people affected based on Population Density (people/sqkm).
    """
    try:
        with rasterio.open(pd_path) as src:
            # Sample the value at the specific Lat/Lon
            # Note: rasterio expects (longitude, latitude) for the sample method
            coords = [(lon, lat)]
            sample = list(src.sample(coords))
            
            # extract the density value (people per sq km)
            density = float(sample[0][0])
            
            if density < 0: # Handle nodata values
                return 0
            
            # Convert area from sqm to sqkm
            area_sqkm = area_sqm / 1_000_000.0
            
            # Calculate total affected
            total_affected = area_sqkm * density
            
            return int(round(total_affected))
    except Exception as e:
        # If file isn't found or coords are out of bounds
        return 0