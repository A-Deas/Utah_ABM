import pyarrow.dataset as ds
import pandas as pd

# Load the full dataset
dataset = ds.dataset('PM2.5/conus_pm25_2018_full_dataset.parquet', format="parquet")

# Filter to January 1st through 7th, 2018
january_week = dataset.to_table(
    filter=(
        (ds.field("year") == 2018) &
        (ds.field("month") == 1) &
        (ds.field("day") >= 1) & (ds.field("day") <= 7)
    ),
    columns=["h3_polyfill", "day", "value"]
)

# Convert to pandas DataFrame
df = january_week.to_pandas()
df = df.astype({'h3_polyfill': str, 'day': int, 'value': float})

# Save to a new file
df.to_parquet('PM2.5/conus_pm25_2018_filtered.parquet', index=False)