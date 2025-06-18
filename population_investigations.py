import pandas as pd
import numpy as np
from pathlib import Path
import h3
from math import radians, cos, sin, sqrt, atan2
from collections import Counter
from scipy.stats import entropy
import pickle

PLACES_OF_INTEREST = [
    "Salt Lake City", "Saratoga Springs", "Park City",
    "Vernal", "St. George", "Logan"
]

AGENT_TYPES = [
    "wrk__student", "wrk_only", "unemp__seeking_work",
    "student__age_under05", "student__age05_09", "student__age10_15", "student__lf_elig",
    "youth__age_under05", "youth__age05_09", "youth__age10_15",
    "childcare", "homemaker", "retired", "other"
]

TARGET_DAY = "mon"

def get_logger(filename, log_dir="Logs/Agent Analysis"):
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(log_dir) / filename
    file = open(log_path, "w")  # Overwrites on each run
    return file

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

def find_similar_agents_across_places(agents_by_place, target_day=TARGET_DAY, threshold=20):
    print("\nFinding similar agents...")
    results = []

    agent_type_count = 0
    for agent_type in AGENT_TYPES:
        agent_type_count += 1
        print(f"\nWorking on agent type {agent_type_count}: {agent_type}...")
        for target_place, target_agents in agents_by_place.items():
            # Find the first agent of the current type in this place
            target_agent = None
            for agent in target_agents:
                if agent.iloc[0]['nhts_role'] == agent_type:
                    target_agent = agent
                    print(f"✅ Agent of type '{agent_type}' found in {target_place}.")
                    break

            if target_agent is None:
                print(f"❌ No agent of type '{agent_type}' found in {target_place}")
                continue

            target_schedule = target_agent[target_agent['day'] == target_day]['act'].tolist()
            target_pid = target_agent.iloc[0]['p_id']
            target_agent_type = agent_type

            matched_agents = []

            for other_place, candidate_agents in agents_by_place.items():
                print(f"Looking for similar agents in location {other_place}...")
                if other_place == target_place:
                    continue

                for agent in candidate_agents:

                    day_schedule = agent[agent['day'] == target_day]['act'].tolist()
                    if len(day_schedule) != len(target_schedule):
                        print(f"  ⚠️ Schedule mismatch for agent in {other_place}")
                        continue

                    matches = sum(a1 == a2 for a1, a2 in zip(target_schedule, day_schedule))
                    if matches >= threshold:
                        matched_agents.append((
                            agent.iloc[0]['p_id'],
                            agent.iloc[0]['nhts_role'],
                            other_place,
                            matches  # keep match count for sorting
                        ))

            # Sort all matches by match count, highest first
            matched_agents.sort(key=lambda x: x[3], reverse=True)

            # Step 1: Get one match per unique place
            seen_places = set()
            unique_place_matches = []
            remaining_matches = []

            for match in matched_agents:
                pid, role, place, _ = match
                if place not in seen_places:
                    unique_place_matches.append((pid, role, place))
                    seen_places.add(place)
                else:
                    remaining_matches.append((pid, role, place))

            # Step 2: If we have fewer than 5, fill in from the rest
            top_matches = unique_place_matches
            if len(top_matches) < 5:
                needed = 5 - len(top_matches)
                top_matches += remaining_matches[:needed]

            results.append({
                'target_pid': target_pid,
                'target_agent_type': target_agent_type,
                'target_place': target_place,
                'matches': top_matches  # list of (pid, agent_type, place)
            })
    print("All similar agents found.")
    return results

def print_similar_agent_results(results, file=None):
    def write(line=""):
        print(line) if file is None else print(line, file=file)

    write("\n-------------------- Similar Agent Matches Across Places --------------------\n")
    for result in results:
        write(f"🎯 Target Agent: {result['target_pid']} ({result['target_agent_type']}) from {result['target_place']}")
        if result['matches']:
            for match_pid, match_type, match_place in result['matches']:
                write(f"    🔹 Match: {match_pid} ({match_type}) from {match_place}")
        else:
            write("    ❌ No matches found.")
        write("-" * 75)

def extract_unique_agents(results, agents_by_place):
    unique_pids = set()
    
    # Step 1: Collect all unique p_ids
    for result in results:
        unique_pids.add(result['target_pid'])  # Target
        for match in result['matches']:        # Matches
            pid, _, _ = match
            unique_pids.add(pid)
    
    print(f"\n🔎 We have produced a subset of {len(unique_pids)} unique agents to analyze.")

    # Save this subset so we can use it during the simulation
    unique_pids_df = pd.DataFrame({'p_id': list(unique_pids)})
    unique_pids_df.to_csv("subset_of_agents_for_analysis.csv", index=False)
    print("✅ Saved the subset of agents for analysis.")

    # Step 2: Extract their full agent data from agents_by_place
    print("Extracting their data for further investigation...")
    extracted_agents = []
    for _, agents in agents_by_place.items():
        for agent in agents:
            pid = agent.iloc[0]['p_id']
            if pid in unique_pids:
                extracted_agents.append(agent)
    print("Data extracted.")
    return extracted_agents

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0  # Earth's radius in km
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return R * c

def find_long_commuters(agents, min_distance_km=15):
    long_commuters = [] # initializing list

    for agent in agents:
        if agent.iloc[0]['nhts_role'] != 'work_emp': # for now, only interested in long distance work commutes
            continue

        work_rows = agent[agent['act'] == 'work_emp'] # get the rows from the agent dataframe for which work is the activity
        if work_rows.empty:
            print("🚨 Something is wrong! Worker agent doesn't have any work rows. 🚨") # sanity check
            continue

        h3_home = agent.iloc[0]['h3_home'] # can use any row in agent's dataframe to grab home location
        h3_work = work_rows.iloc[0]['h3_act'] # can use any row in work_rows to get agent's work location

        if pd.isna(h3_home) or pd.isna(h3_work): # sanity check
            print("🚨 Something is wrong! Either home or work location is missing. 🚨")
            continue

        lat1, lon1 = h3.h3_to_geo(h3_home) # convert h3 cell to lat, lon coordinates for the haversine function
        lat2, lon2 = h3.h3_to_geo(h3_work) # convert h3 cell to lat, lon coordinates for the haversine function
        distance = haversine(lat1, lon1, lat2, lon2) # compute distance between work and home

        if distance >= min_distance_km:
            pid = agent.iloc[0]['p_id'] # can use any row in agent's dataframe to get their p_id
            long_commuters.append((pid, distance))
    return long_commuters # a list of tuples

def find_agents_with_active_lifestyles(agents, min_non_home_hours=60):
    active_agents = [] # initialize the list
    for agent in agents:
        non_home_hours = sum(agent['act'] != 'home') # count how many activities they have away from home
        if non_home_hours >= min_non_home_hours:
            pid = agent.iloc[0]['p_id'] # can use any row of agent's dataframe to get their p_id
            active_agents.append((pid, non_home_hours))
    return active_agents # a list of tuples

def compute_agent_entropy(agent_df):
    entropies = [] # initialize a list
    for day in agent_df['day'].unique(): # for each day of the week
        day_df = agent_df[agent_df['day'] == day] # get the agent's DAILY dataframe
        act_counts = Counter(day_df['act']) # count the number of UNIQUE activities for this day
        total = sum(act_counts.values()) # count the TOTAL number of activities for this day
        probs = [count / total for count in act_counts.values()] 
        entropies.append(entropy(probs))  # Natural log by default
    return np.mean(entropies)

def find_agents_with_high_entropy(agents, threshold=.5):
    high_entropy_agents = []
    for agent in agents:
        ent = compute_agent_entropy(agent)
        if ent >= threshold:
            pid = agent.iloc[0]['p_id']
            high_entropy_agents.append((pid, ent))
    return high_entropy_agents

def analyze_agents_further(extracted_agents, distance_threshold=15, entropy_threshold=.5):
    total_results = {
        'long_commutes': [],
        'active_agents': [],
        'chaotic_schedules': []
    }
    commuters = find_long_commuters(agents=extracted_agents, min_distance_km=distance_threshold)
    total_results['long_commutes'].extend([pid for pid in commuters])

    active = find_agents_with_active_lifestyles(agents=extracted_agents, min_non_home_hours=60)
    total_results['active_agents'].extend([pid for pid in active])

    chaotic = find_agents_with_high_entropy(agents=extracted_agents, threshold=entropy_threshold)
    total_results['chaotic_schedules'].extend([pid for pid in chaotic])

    return total_results

def print_analysis_results(total_results, file=None):
    def write(line=""):
        print(line) if file is None else print(line, file=file)

    write("\n-------------------- Long-Distance Commuters (≥ threshold km) --------------------")
    for pid in total_results['long_commutes']:
        write(f"🔹 {pid}")

    write("\n-------------------- Agents with ≥60 Hours of Non-Home Activity --------------------")
    for pid in total_results['active_agents']:
        write(f"🔹 {pid}")

    write("\n-------------------- Agents with High Schedule Entropy (≥ threshold) --------------------")
    for pid in total_results['chaotic_schedules']:
        write(f"🔹 {pid}")



def main():
    files = find_necessary_files()
    agents_by_place = load_agents_from_files(files)

    # Find similar agents
    results = find_similar_agents_across_places(agents_by_place, target_day="mon", threshold=20)

    # Save results
    similar_agents_file = get_logger("similar_agents_results.txt")
    print_similar_agent_results(results, file=similar_agents_file)
    similar_agents_file.close()

    # Analyze agents further
    extracted_agents = extract_unique_agents(results, agents_by_place)
    total_results = analyze_agents_further(extracted_agents, distance_threshold=15, entropy_threshold=.5)

    # Save results
    further_analysis_file = get_logger("further_analysis_results.txt")
    print_analysis_results(total_results, file=further_analysis_file)
    further_analysis_file.close()


if __name__ == "__main__":
    main()

