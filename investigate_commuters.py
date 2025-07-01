import pandas as pd
import numpy as np
from pathlib import Path
import h3
from math import radians, cos, sin, sqrt, atan2
from collections import Counter
from scipy.stats import entropy
import pickle

HEXES_BY_PLACE_PATH = "hexes_by_place.pkl"
PLACES_OF_INTEREST = [
    "Salt Lake City", "Saratoga Springs", "Park City",
    "Vernal", "St. George", "Logan"
]

def reverse_hex_lookup():
    with open(HEXES_BY_PLACE_PATH, "rb") as f:
        hexes_by_place_dict = pickle.load(f)

    reverse_lookup = {}
    for place, hexes in hexes_by_place_dict.items():
        for h in hexes:
            reverse_lookup[h] = place
    return reverse_lookup

def haversine(lat1, lon1, lat2, lon2):
    # Radius of Earth in kilometers
    R = 6371.0  # km
    phi1 = radians(lat1)
    phi2 = radians(lat2)
    delta_phi = radians(lat2 - lat1)
    delta_lambda = radians(lon2 - lon1)

    a = sin(delta_phi / 2.0)**2 + cos(phi1) * cos(phi2) * sin(delta_lambda / 2.0)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return R * c

def find_necessary_files():
    print("Finding necessary files...")
    with open("files_by_place.pkl", "rb") as f:
        files_by_place_dict = pickle.load(f)

    files = set() # initialize list of files
    for place in PLACES_OF_INTEREST:
        place_files = files_by_place_dict.get(place)
        files.update(place_files)  # avoid duplicates
    print(f"Necessary files found. Number of files needed is {len(files)}.")
    return list(files)

def load_agents_from_files(files):
    print("\nLoading agents from necessary files...")
    with open("hexes_by_place.pkl", "rb") as f: # load the hexes by place dict so that we can sure we only take agents from the locations that we want
        hexes_by_place_dict = pickle.load(f)

    agents_by_place = {place: [] for place in PLACES_OF_INTEREST}

    count = 0
    for file in files:
        count += 1
        print(f"Loading agents from file {count}...")
        df = pd.read_parquet(file)
        agents = [df.iloc[i:i+168] for i in range(0, len(df), 168)]

        for place in PLACES_OF_INTEREST:
            place_hexes = hexes_by_place_dict.get(place, set())
            for agent in agents:
                h3_home = agent.iloc[0]['h3_home']
                if h3_home in place_hexes:
                    agents_by_place[place].append(agent)
    print("Agents loaded.")
    return agents_by_place

def find_commuters(agents_by_place, reverse_lookup):
    count = 0

    for home_place, agents in agents_by_place.items():
        print(f"Searching over {home_place}...")
        for agent in agents:
            if agent.iloc[0]['nhts_role'] == 'wrk_only':
                work_hexes = agent[agent['act'] == 'work_emp']['h3_act'].unique()
                work_hex = work_hexes[0]

                work_place = reverse_lookup.get(work_hex, "Unknown")

                if work_place != home_place:
                    count += 1
                    print(f"Agent lives in {home_place} but works in {work_place}.")
    
    print(f"Total number of commuters is {count}.")

def find_long_commuters(agents_by_place, reverse_lookup):
    count = 0

    for home_place, agents in agents_by_place.items():
        print(f"Searching over {home_place}...")
        for agent in agents:
            if agent.iloc[0]['nhts_role'] == 'wrk_only':
                work_hexes = agent[agent['act'] == 'work_emp']['h3_act'].unique()
                work_hex = work_hexes[0]
                home_hex = agent.iloc[0]['h3_home']

                work_place = reverse_lookup.get(work_hex, "Unknown")

                # Get coordinates from H3 hex
                work_lat, work_lon = h3.cell_to_latlng(work_hex)
                home_lat, home_lon = h3.cell_to_latlng(home_hex)

                # Calculate distance
                distance = haversine(home_lat, home_lon, work_lat, work_lon)

                # Only print long commuters
                if distance >= 56.3:  # measure in km ~35 miles
                    count += 1
                    work_place = reverse_lookup.get(work_hex, "Unknown")
                    home_place_check = reverse_lookup.get(home_hex, "Unknown")
                    print(f"Agent lives in {home_place_check} but works in {work_place} — {distance:.2f} km.")
    
    print(f"\nTotal number of long commuters (≥ 56.3 km): {count}")

def main():
    reverse_lookup = reverse_hex_lookup()
    
    # files = find_necessary_files()
    # agents_by_place = load_agents_from_files(files)

    # with open("agents_by_place.pkl", "wb") as f:
    #     pickle.dump(agents_by_place, f)
    # print("Saved agents_by_place dictionary.")

    with open("agents_by_place.pkl", "rb") as f:
        agents_by_place = pickle.load(f)

    # find_commuters(agents_by_place, reverse_lookup)
    find_long_commuters(agents_by_place, reverse_lookup)

if __name__ == "__main__":
    main()