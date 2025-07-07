import pandas as pd
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
# from pathlib import Path
# import geopandas as gpd
# import pyarrow.dataset as ds
# import pandas as pd
# import pickle
# import pickletools
# import numpy

import pickle

# # Load the dictionary
# with open("hexes_by_place.pkl", "rb") as f:
#     hexes_by_place = pickle.load(f)

# # Print all place names
# print("Place names in hexes_by_place:")
# for place in sorted(hexes_by_place.keys()):
#     print(f"- {place}")

# Replace this path with the actual path to your shapefile (.shp)
# shapefile_path = "/Users/p5d/Documents/Python/Utah ABM/cb_2019_49_place_500k/cb_2019_49_place_500k.shp"

# # Load the shapefile
# gdf = gpd.read_file(shapefile_path)

# # Print column names
# print("Columns in shapefile:")
# print(gdf.columns)
# print(gdf.head())

# Load the full dataset
# dataset = ds.dataset('PM2.5/conus_pm25_2018_full_dataset.parquet', format="parquet")

# # Filter to January 1st through 7th, 2018
# january_week = dataset.to_table(
#     filter=(
#         (ds.field("year") == 2018) &
#         (ds.field("month") == 1) &
#         (ds.field("day") >= 1) & (ds.field("day") <= 7)
#     ),
#     columns=["h3_polyfill", "day", "value"]
# )

# # Convert to pandas DataFrame
# df = january_week.to_pandas()

# # Make sure the hex is string and value is float (just to be safe)
# df = df.astype({'h3_polyfill': str, 'day': int, 'value': float})
# print("Min pm2.5 value:", df["value"].min())
# print("Max pm2.5 value:", df["value"].max())



# pd.set_option('display.width', 1000)
# import pyarrow.parquet as pq
# Open parquet file as a pyarrow table
# parquet_file = pq.ParquetFile('./pm25_2018.parquet')
# Read in batches (let's say 100,000 rows per batch)
# for batch in parquet_file.iter_batches(batch_size=100_000):
#     df_batch = batch.to_pandas()
#     print(df_batch.head())
    # break  # Just look at the first batch


# folder_path = Path("./Fixed Activities")

# # List to store (filename, count of unique agent types)
# file_agent_counts = []

# # Loop through all parquet files in the folder
# for file in folder_path.glob("*.parquet"):
#     df = pd.read_parquet(file)
#     unique_agent_types = df["nhts_role"].dropna().unique()
#     count = len(unique_agent_types)
#     file_agent_counts.append((file.name, count))

# # Sort by count in descending order
# file_agent_counts.sort(key=lambda x: x[1], reverse=True)

# # Print top 4 files
# print("Top 4 files with the most unique agent types:")
# for file_name, count in file_agent_counts[:4]:
#     print(f"{file_name}: {count} unique agent types")



# Folder containing your amenity CSV files
# folder_path = Path("./Fixed Activities")

# # Set to store all unique amenities
# unique_agent_types = set()
# unique_activities = set()

# # Loop through all parquet files in the folder
# for file in folder_path.glob("*.parquet"):
#     df = pd.read_parquet(file)

#     # Add non-nulls to each set
#     unique_agent_types.update(df["nhts_role"].dropna().unique())
#     unique_activities.update(df["act"].dropna().unique())

# # Convert to sorted list for readability
# unique_agent_types_list = sorted(unique_agent_types)
# unique_activities_list = sorted(unique_activities)

# # Print the results
# # print(f"Total unique agent types found: {len(unique_agent_types_list)}")
# # for agent_type in unique_agent_types_list:
# #     print(agent_type)

# print(f"Total unique activities found {len(unique_activities_list)}")
# for act in unique_activities_list:
#     print(act)


# # Folder containing your amenity CSV files
# folder_path = Path("./AmenitiesData")

# # Set to store all unique amenities
# unique_amenities = set()

# # Loop through all CSV files in the folder
# for file in folder_path.glob("*.csv"):
#     df = pd.read_csv(file)

#     # Add non-null amenities to the set
#     unique_amenities.update(df["amenity"].dropna().unique())

# # Convert to sorted list for readability
# unique_amenities_list = sorted(unique_amenities)

# # Print the results
# print(f"Total unique amenities found: {len(unique_amenities_list)}")
# for amenity in unique_amenities_list:
#     print(amenity)


# pd.set_option('display.width', 1000)
# df = pd.read_parquet('./smoke2019_hex8_utah.parquet')
# print(df.head())
# print(len(df))
# print("Min smoke_hex value:", df["smoke_hex"].min())
# print("Max smoke_hex value:", df["smoke_hex"].max())
# print(df)

# pd.set_option('display.width', 1000)
# df = pd.read_parquet('Synthetic Population/acts_cohort_1__1_fmt.parquet')
# print(df.head())
# print(len(df))
# print(df)

pd.set_option('display.width', 1000)
df = pd.read_parquet('Output/alpine/alpine_final_debug1.parquet')
print(df.head())
print(len(df))
print(df)

# pd.set_option('display.width', 1000)
# df = pd.read_parquet('Output/saratoga_springs_agents.parquet')
# print(df.head())
# print(len(df))
# print(df)

# pd.set_option('display.width', 1000)
# df = pd.read_parquet('Activity Schedules/utah_acts_full_week_8826b26b29fffff.parquet')
# print(df.head())
# print(len(df))
# print(df)

# pd.set_option('display.width', 1000)
# df = pd.read_parquet('Activity Schedules/utah_acts_full_week_8828b6a94dfffff.parquet')
# print(df.head())
# print(len(df))
# print(df)

# pd.set_option('display.width', 1000)
# df = pd.read_parquet('Activity Schedules/utah_acts_full_week_8829984923fffff.parquet')
# print(df.head())
# print(len(df))
# print(df)

# df = pd.read_feather('/Users/p5d/ORNL Dropbox/Andrew Deas/Data/UrbanPop_example_data_BG/utah_full_week_v250423/synthetic_population/49_UT/syp_49007.feather')
# # print(df.head())
# # print(len(df))
# print(df)

# gdf = gpd.read_file('/Users/p5d/ORNL Dropbox/Andrew Deas/Data/UrbanPop_example_data_BG/utah_full_week_v250423/synthetic_population/49_UT/syp_49001_00000.gpkg')
# print(gdf.head())
# print(gdf)

""" pickle """
# with open('moe_fit_rates_49.pkl', 'rb') as f:
#     obj = pickle.load(f)

# print(type(obj))  

# if isinstance(obj, dict):
#     print(obj.keys())

# if hasattr(obj, 'head'):
#     print(obj.head())

# for key in obj.keys():
#     print(f"Key: {key}")
#     print(f"Value type: {type(obj[key])}")
#     print(f"Value preview: {obj[key]}")
#     print('-' * 40)

""" Check the feather files """
# from pathlib import Path

# folder_path = '/Users/p5d/ORNL Dropbox/Andrew Deas/Data/UrbanPop_example_data_BG/utah_full_week_v250423/synthetic_population/49_UT/'
# folder = Path(folder_path)
# feather_files = list(folder.glob("syp_*.feather"))
# print(f'Number of feather files is {len(feather_files)}')

# feather_files = sorted(folder.glob("syp_*.feather"))
# total = 0
# for file in feather_files:
#     df = pd.read_feather(file)
#     total += len(df)
# print(f'Total number of agents in the simulation is {total}')

