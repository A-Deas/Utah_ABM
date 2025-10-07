import pandas as pd
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from shapely.geometry import Polygon
from pathlib import Path
import pickle
import h3


# Constants
PLACES_SHP_PATH = "Shapefiles/cb_2019_49_place_500k/cb_2019_49_place_500k.shp"
UTAH_SHP_PATH = "Shapefiles/tl_2019_49_tract/tl_2019_49_tract.shp"
PM_DATA_PATH = "PM2.5/conus_pm25_2019_filtered.parquet"

def h3_to_polygon(hex_id):
    coords = h3.cell_to_boundary(hex_id)
    swapped = [(lon, lat) for lat, lon in coords]
    if swapped[0] != swapped[-1]:
        swapped.append(swapped[0])
    return Polygon(swapped)

def generate_utah_level8_hexes(bbox, resolution=8):
    minx, miny, maxx, maxy = bbox
    lat_lng_pairs = [
        (lat, lon)
        for lat in np.arange(miny, maxy, 0.005)
        for lon in np.arange(minx, maxx, 0.005)]
    hexes = set(h3.latlng_to_cell(lat, lon, resolution) for lat, lon in lat_lng_pairs)
    print(f"Generated {len(hexes)} hexes for Utah.")
    return hexes

def build_h3_gdf(hexes):
    return gpd.GeoDataFrame(
        {'h3_index': list(hexes)},
        geometry=[h3_to_polygon(h) for h in hexes],
        crs="EPSG:4326")

def load_pm25_data(hexes):
    df = pd.read_parquet(PM_DATA_PATH)
    df = df.rename(columns={"h3_polyfill": "hex_id", "value": "pm2.5 value"})
    df = df[df["hex_id"].isin(hexes)].copy()
    return df[["hex_id", "day", "pm2.5 value"]]

def construct_utah_hex_map(hex_gdf, pm_df, utah_boundary, places):
    cmap = plt.colormaps.get_cmap('RdYlBu_r')

    # === 1. Compute weekly average per hex ===
    weekly_avg_df = (
        pm_df.groupby("hex_id", as_index=False)["pm2.5 value"]
        .mean()
        .rename(columns={"pm2.5 value": "weekly_avg_pm25"})
    )

    # === 2. Merge averages into hex grid ===
    hex_gdf = hex_gdf.merge(weekly_avg_df, left_on="h3_index", right_on="hex_id", how="left")

    global_min = hex_gdf["weekly_avg_pm25"].min()
    global_max = hex_gdf["weekly_avg_pm25"].max()

    print(f"\nGlobal min = {global_min}")
    print(f"Global max = {global_max}")

    # === 3. Plot ===
    fig, ax = plt.subplots(figsize=(8, 8))

    # Utah state boundary
    utah_boundary.plot(ax=ax, color="lightgrey", edgecolor="black", linewidth=0.5)

    # Hexes colored by PM2.5
    hex_gdf.plot(
        ax=ax,
        column="weekly_avg_pm25",
        cmap=cmap,
        linewidth=0.05,
        edgecolor="white",
        alpha=0.8,
        legend=False,
        vmin=global_min,
        vmax=global_max,
        missing_kwds={"color": "lightgrey", "label": "No Data"}
    )

    # Overlay places as outlines
    places.boundary.plot(ax=ax, color="grey", linewidth=0.5, alpha=0.5)

    # Add colorbar
    sm = ScalarMappable(norm=mcolors.Normalize(vmin=global_min, vmax=global_max), cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, orientation='horizontal', fraction=0.046, pad=0.04)
    cbar.set_label('Weekly avg PM2.5 (µg/m³)', fontsize=10, weight='bold')

    # Set the colorbar ticks
    n_ticks = 5
    tick_values = np.linspace(global_min, global_max, n_ticks)
    cbar.set_ticks(tick_values)
    cbar.set_ticklabels([f"{val:.2f}" for val in tick_values])
    cbar.ax.tick_params(labelsize=8)

    ax.set_title("Utah — Average Weekly PM2.5 Heatmap", fontsize=14, weight='bold')
    ax.axis('off')
    plt.tight_layout()

    # Save if desired
    plt.savefig("Plots/Heat Maps/full_utah_heat_map.png", dpi=300, bbox_inches="tight")
    plt.show()

def main():
    places = gpd.read_file(PLACES_SHP_PATH).to_crs("EPSG:4326")
    utah = gpd.read_file(UTAH_SHP_PATH).to_crs("EPSG:4326")

    utah_boundary = utah.dissolve()  
    utah_bbox = utah_boundary.total_bounds

    hexes = generate_utah_level8_hexes(utah_bbox)
    pm_df = load_pm25_data(hexes)

    hex_gdf = build_h3_gdf(hexes)
    hex_gdf = gpd.overlay(hex_gdf, utah_boundary, how="intersection")

    construct_utah_hex_map(hex_gdf, pm_df, utah_boundary, places)

if __name__ == "__main__":
    main()
