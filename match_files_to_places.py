import pandas as pd
from pathlib import Path
import pickle
from collections import defaultdict

POPULATION_FOLDER = "Synthetic Population" 
HEXES_BY_PLACE_PATH = "hexes_by_place.pkl"

def match_files_to_places():
    with open(HEXES_BY_PLACE_PATH, 'rb') as f: # Load the hexes_by_place pickle dictionary
        hexes_by_place = pickle.load(f)

    files_by_place = defaultdict(set) # initialize a dictionary to match file paths to places

    files = sorted(Path(POPULATION_FOLDER).glob("*.parquet"))
    count = 0

    for file_path in files:
        print(f"Checking: {file_path.name}")
        try:
            df = pd.read_parquet(file_path, columns=["h3_home"])
            count += 1
        except Exception as e: # sanity check
            print(f"🚨 Something went wrong with {file_path.name}: {e} 🚨")
            continue

        hexes_in_file = set(df["h3_home"].dropna().unique()) # get all the home hex locations found in this file

        for place, hexes_for_place in hexes_by_place.items():
            if hexes_in_file & hexes_for_place:  # if the hexes in this file match the hexes for this place
                files_by_place[place].add(str(file_path)) # add this file path to the list for this place
    print(f"\nNumber of files processed: {count}") # count the total number of files used to construct the synthetic population
    return files_by_place

def print_results(result):
    print("\n-------------------- Synthetic Population Files by Utah Place --------------------")
    for place in sorted(result):
        files = result[place]
        files_list = list(files)
        print(f"{place}: {len(files_list)} file(s)")
        print(f"  {files_list[:3]}{' ...' if len(files_list) > 3 else ''}")

def main():
    result = match_files_to_places()

    with open("files_by_place.pkl", "wb") as f: # Save the result to a pickle file for later use
        pickle.dump(result, f)

    print_results(result) # print results or comment out

if __name__ == "__main__":
    main()