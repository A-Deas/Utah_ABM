import pyarrow.dataset as ds
import pandas as pd
import pickle
from datetime import timedelta

YEAR = 2019
file = f'PM2.5/conus_pm25_{YEAR}_full_dataset.parquet'
dataset = ds.dataset(file, format="parquet")

# Efficient row count using scanner
num_rows = sum(fragment.count_rows() for fragment in dataset.get_fragments())
print(f"Total number of rows in full parquet file: {num_rows}")

# Load hexes used in the simulation
with open('Hexes by Place/hexes_by_place.pkl', "rb") as f:
    hexes_by_place_dict = pickle.load(f)

# Flatten the hexes across all places into a set
hexes_of_interest = set()
for hexes in hexes_by_place_dict.values():
    hexes_of_interest.update(hexes)

# Initialize tracking variables
top_value_rows = None
top_spike_rows = None
prev_month_data = pd.DataFrame()
all_values = []

# Process one month at a time
for month in range(1, 13):
    print(f"Processing month {month}...")

    # Only grab rows where h3_polyfill is in our set
    table = dataset.to_table(
        filter=(
            (ds.field("year") == YEAR) &
            (ds.field("month") == month) &
            (ds.field("h3_polyfill").isin(hexes_of_interest))
        ),
        columns=["h3_polyfill", "month", "day", "value"]
    )

    df = table.to_pandas().astype({'h3_polyfill': str, 'month': int, 'day': int, 'value': float})
    df["date"] = pd.to_datetime({"year": YEAR, "month": df["month"], "day": df["day"]})
    all_values.extend(df["value"].tolist())


    # Append previous month's last day(s) if available (for correct diff)
    combined = pd.concat([prev_month_data, df])
    combined.sort_values(["h3_polyfill", "date"], inplace=True)
    combined["value_diff"] = combined.groupby("h3_polyfill")["value"].diff(periods=7)

    # Update max value
    current_top_val_rows = combined.nlargest(3, "value")
    if top_value_rows is None:
        top_value_rows = current_top_val_rows
    else:
        top_value_rows = pd.concat([top_value_rows, current_top_val_rows])
        top_value_rows = (
            top_value_rows
            .sort_values("value", ascending=False)
            .drop_duplicates("date")
            .head(3)
        )

    # Update max spike
    current_top_spike_rows = combined.nlargest(3, "value_diff")
    if top_spike_rows is None:
        top_spike_rows = current_top_spike_rows
    else:
        top_spike_rows = pd.concat([top_spike_rows, current_top_spike_rows])
        top_spike_rows = (
            top_spike_rows
            .sort_values("value_diff", ascending=False)
            .drop_duplicates("date")
            .head(3)
        )

    # Save last day per hex for next diff calculation
    prev_month_data = df.groupby("h3_polyfill").tail(1)

# Generate the reverse hex-to-place lookup
reverse_lookup = {}
for place, hexes in hexes_by_place_dict.items():
    for h in hexes:
        reverse_lookup[h] = place

# Print results
print("\n--------------- Top 3 PM2.5 Value Across Year ---------------")
print(top_value_rows[["date", "h3_polyfill", "value"]])

print("\n--------------- Top 3 PM2.5 Daily Spike Across Year ---------------")
print(top_spike_rows[["date", "h3_polyfill", "value_diff"]])

# Loop over the top 3 max PM2.5 value rows
for i, row in top_spike_rows.iterrows(): # CHOOSE SPIKE OR VALUE 
    spike_date = row["date"]
    spike_hex = row["h3_polyfill"]
    spike_place = reverse_lookup.get(spike_hex, "Unknown")

    # Define ±7 day window
    start_date = spike_date - timedelta(days=7)
    end_date = spike_date + timedelta(days=7)

    # Load data for the hex and date range's months
    window_table = dataset.to_table(
        filter=(
            (ds.field("year") == YEAR) &
            (ds.field("h3_polyfill") == spike_hex) &
            (ds.field("month") >= start_date.month) & (ds.field("month") <= end_date.month)
        ),
        columns=["h3_polyfill", "month", "day", "value"]
    )

    # Convert to DataFrame
    window_df = window_table.to_pandas()
    window_df["date"] = pd.to_datetime({"year": YEAR, "month": window_df["month"], "day": window_df["day"]})
    window_df = window_df.astype({"h3_polyfill": str, "value": float})

    # Add place info manually
    window_df["place"] = window_df["h3_polyfill"].map(reverse_lookup)

    # Filter to precise date range
    window_df = window_df[(window_df["date"] >= start_date) & (window_df["date"] <= end_date)]
    window_df.sort_values("date", inplace=True)

    # Print results
    print(f"\n--------------- PM2.5 values for hex {spike_hex} from {start_date.date()} to {end_date.date()} (Spike: {spike_date.date()}) ---------------")
    print(window_df[["date", "value", "place"]])

# Print the average and minimum values for the whole year
annual_avg = sum(all_values) / len(all_values)
annual_min = min(all_values)

print("\n--------------- Yearly PM2.5 Summary (Simulation Hexes Only) ---------------")
print(f"Average PM2.5: {annual_avg:.3f} µg/m³")
print(f"Minimum PM2.5: {annual_min:.3f} µg/m³")

