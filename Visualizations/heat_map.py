import geopandas as gpd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable

# -------------------------------
# Load the Utah block group shapefile
# -------------------------------
def load_shapefile():
    path = '/Users/p5d/Documents/Python/ABM Practice/Utah/tl_2019_49_tract/tl_2019_49_tract.shp'
    gdf = gpd.read_file(path)
    gdf['GEOID'] = gdf['GEOID'].astype(str)
    return gdf

# -------------------------------
# Load the PM2.5 data and clean it
# -------------------------------
def load_pm25_data():
    path = '/Users/p5d/Documents/Python/ABM Practice/Utah/pm25_2019_avg_block_group.csv'
    df = pd.read_csv(path)
    df = df.rename(columns={
        "fips": "GEOID",
        "pm25_yearly_average(ug/m3)": "pm2.5 value"
    })
    df['GEOID'] = df['GEOID'].astype(str)
    df['pm2.5 value'] = df['pm2.5 value'].astype(float)
    return df[['GEOID', 'pm2.5 value']]

# -------------------------------
# Your custom reversed RdYlBu colormap
# -------------------------------
def custom_colormap():
    css_RdYlBu_colors = [
        (165/255, 0/255, 38/255),
        (215/255, 48/255, 39/255),
        (244/255, 109/255, 67/255),
        (253/255, 174/255, 97/255),
        (254/255, 224/255, 144/255),
        (255/255, 255/255, 191/255),
        (224/255, 243/255, 248/255),
        (171/255, 217/255, 233/255),
        (116/255, 173/255, 209/255),
        (69/255, 117/255, 180/255),
        (49/255, 54/255, 149/255)
    ]
    cmap = mcolors.LinearSegmentedColormap.from_list("customRdYlBu", css_RdYlBu_colors, N=256)
    return cmap.reversed()

# -------------------------------
# Plotting function
# -------------------------------
def plot_pm25_map(gdf):
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.set_title("2019 PM2.5 Levels by Census Tract in Utah", fontsize=14, weight='bold')

    # Get value range for colormap normalization
    vmin = gdf['pm2.5 value'].min()
    vmax = gdf['pm2.5 value'].max()
    cmap = custom_colormap()

    # Plot filled polygons
    gdf.plot(color='lightgray', edgecolor='black', linewidth=0.2, ax=ax) # light grey map for slides

    # gdf.plot(column='pm2.5 value',
    #          cmap=cmap,
    #          linewidth=0.1,
    #          edgecolor='black',
    #          ax=ax,
    #          legend=False,
    #          vmin=vmin,
    #          vmax=vmax,
    #          missing_kwds={'color': 'lightgrey', 'label': 'No Data'})

    # Add colorbar with correct value range
    sm = ScalarMappable(norm=mcolors.Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, orientation='vertical', fraction=0.046, pad=0.04)
    cbar.set_label('PM2.5 (µg/m³)', fontsize=10, weight='bold')
    cbar.ax.tick_params(labelsize=8)

    # Evenly spaced tick labels
    num_ticks = 7
    ticks = np.linspace(vmin, vmax, num_ticks)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f'{tick:.2f}' for tick in ticks])

    # Clean up plot
    ax.axis('off')
    ax.set_aspect('auto')

    plt.tight_layout()
    plt.savefig("/Users/p5d/Desktop/Temp Images/utah_heat_map.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

# -------------------------------
# Main execution
# -------------------------------
def main():
    shape = load_shapefile()
    data = load_pm25_data()
    merged = shape.merge(data, on='GEOID', how='left')
    plot_pm25_map(merged)

if __name__ == "__main__":
    main()
