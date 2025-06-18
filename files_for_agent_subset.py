import pandas as pd
from pathlib import Path

POPULATION_FOLDER = "Synthetic Population" 

def load_agent_subset():
    subset_pids = set(pd.read_csv("subset_of_agents_for_analysis.csv")['p_id'])
    return subset_pids

def find_files(subset_pids):
    files = sorted(Path(POPULATION_FOLDER).glob("*.parquet"))
    count = 0

    simulation_files = set()
    for file_path in files:
        df = pd.read_parquet(file_path, columns=["p_id"])
        count += 1

        pids_in_file = set(df["p_id"].dropna().unique())

        for agent_pid in pids_in_file:
            if agent_pid in subset_pids:  
                simulation_files.add(str(file_path)) # this is the relative path so it will work perfectly on the HPC system
    print(f"Total number of files is: {count}")
    print(f"The number of files we need to load this subset of agents is {len(simulation_files)}")
    return simulation_files

def save_files_as_list(simulation_files):
    df = pd.DataFrame({'file_path': sorted(simulation_files)})
    df.to_csv("subset_simulation_files.csv", index=False)
    print("Saved file list.")

def main():
    subset_pids = load_agent_subset()
    simulation_files = find_files(subset_pids)
    save_files_as_list(simulation_files)

if __name__ == "__main__":
    main()