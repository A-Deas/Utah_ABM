import pyarrow.dataset as ds
import pandas as pd

YEAR = 2019
file = f'PM2.5/conus_pm25_{YEAR}_full_dataset.parquet'

# Load the full dataset
dataset = ds.dataset(file, format="parquet")

# Filter to January 1st through 7th, 2018
filter_week = dataset.to_table(
    filter=(
        (ds.field("year") == YEAR) & # 2019
        (ds.field("month") == 11) & # November
        (ds.field("day") >= 4) & # Monday 
        (ds.field("day") <= 10) # through Sunday
    ),
    columns=["h3_polyfill", "day", "value"]
)

# Convert to pandas DataFrame
df = filter_week.to_pandas()
df = df.astype({'h3_polyfill': str, 'day': int, 'value': float})

# Save to a new file
df.to_parquet(f'PM2.5/conus_pm25_{YEAR}_filtered.parquet', index=False)