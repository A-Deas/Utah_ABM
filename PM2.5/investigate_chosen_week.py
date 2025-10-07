import pyarrow.dataset as ds
import pandas as pd
import pickle
from datetime import timedelta

YEAR = 2019
file = f'PM2.5/conus_pm25_{YEAR}_filtered.parquet'
dataset = ds.dataset(file, format="parquet")

# Load hexes by place in Utah
with open('Hexes by Place/hexes_by_place.pkl', "rb") as f:
    hexes_by_place_dict = pickle.load(f)

# Load full PM2.5 dataset and compute daily timestamps
df = dataset.to_table().to_pandas().astype({'h3_polyfill': str, 'day': int, 'value': float})
df["month"] = 11 # need to put month back in
df["date"] = pd.to_datetime({"year": YEAR, "month": df["month"], "day": df["day"]})

# Compute average weekly PM2.5 for each place
weekly_pm25_by_place = {}

for place, hexes in hexes_by_place_dict.items():
    print(f"Working on {place}...")
    place_df = df[df["h3_polyfill"].isin(hexes)]
    if place_df.empty:
        continue

    # Average across all hexes per date
    daily_avg = place_df.groupby("date")["value"].mean()
    
    # Weekly average PM2.5 over the whole week
    weekly_avg = daily_avg.mean()
    weekly_pm25_by_place[place] = weekly_avg

# Create sorted list of places by weekly PM2.5
sorted_places = sorted(weekly_pm25_by_place.items(), key=lambda x: x[1])

# Print results
print("\nTop 10 Places with Lowest PM2.5:")
for place, val in sorted_places[:10]:
    print(f"{place}: {val:.2f}")

print("\nTop 10 Places with Highest PM2.5:")
for place, val in sorted_places[-10:][::-1]:
    print(f"{place}: {val:.2f}")

# Get 10 middle places (roughly centered)
mid_start = len(sorted_places) // 2 - 5
mid_places = sorted_places[mid_start:mid_start + 10]

print("\nTop 10 Places with Medium PM2.5:")
for place, val in mid_places:
    print(f"{place}: {val:.2f}")
