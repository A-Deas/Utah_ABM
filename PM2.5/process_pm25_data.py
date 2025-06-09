import pyarrow.dataset as ds
import pandas as pd

# Load the dataset
dataset = ds.dataset('PM2.5/conus_pm25_2018_full_dataset.parquet', format="parquet")

# Filter to specified date(s) (just January 1st 2018 for now)
january_1 = dataset.to_table(
    filter=(ds.field("year") == 2018) & (ds.field("month") == 1) & (ds.field("day") == 1),
    columns=["h3_polyfill", "value"]
)

# Convert to pandas DataFrame
df = january_1.to_pandas()

# Cast types
df = df.astype({'h3_polyfill': str, 'value': float})

# Save to a new Parquet file
df.to_parquet('PM2.5/conus_pm25_2018_filtered.parquet', index=False)
