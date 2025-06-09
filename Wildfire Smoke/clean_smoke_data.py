import pandas as pd

""" Filter the full USA file """
# # Load the big file
# df = pd.read_parquet("./smoke2019_hex8_usa.parquet")

# # Filter to Utah entries
# df_utah = df[(df["GEOID"] == "49") | (df["NAME"] == "Utah")]

# # Sort by hex8, then date
# df_utah_sorted = df_utah.sort_values(by=["hex8", "date"])

# # Save to a new Parquet file
# df_utah_sorted.to_parquet("./smoke2019_hex8_utah.parquet", index=False)

# print(f"Saved filtered and sorted data with {len(df_utah_sorted):,} rows.")

""" Filter the Utah file """
# Load the Utah-filtered file
df = pd.read_parquet("./smoke2019_hex8_utah.parquet")

# Ensure 'date' is datetime type (in case it's a string)
df["date"] = pd.to_datetime(df["date"])

# Get the first date per hex
first_date_idx = df.groupby("hex8")["date"].idxmin()
filtered_df = df.loc[first_date_idx]

# Sort by hex8 
filtered_df = filtered_df.sort_values(by="hex8")

# Save to a new Parquet file
filtered_df.to_parquet("./smoke2019_hex8_utah.parquet", index=False)

print(f"Saved filtered and sorted data with {len(filtered_df):,} rows.")