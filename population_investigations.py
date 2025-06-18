import pandas as pd
import numpy as np
from pathlib import Path
import h3
from math import radians, cos, sin, sqrt, atan2
from collections import Counter
from scipy.stats import entropy

# Rough approximation for main hexes — can expand with real shapefiles later
PLACE_HEX_DICT = {
    'saratoga_springs': {'8826824801fffff', '8826824803fffff'},  # Approximate
    'park_city': {'8826824d59fffff', '8826824d5bfffff'}           # Approximate
}

# Read a single parquet file and split into agent-level sub-dataframes
def load_agents_from_parquet(file_path):
    df = pd.read_parquet(file_path)
    agents = [df.iloc[i:i+168] for i in range(0, len(df), 168)]
    return agents

def find_similar_agents(agents, target_index=0, target_day="mon", threshold=20):
    target_agent = agents[target_index]
    target_day_schedule = target_agent[target_agent['day'] == target_day]['act'].tolist() # take activities from target day

    similar_agents = [] # initializing list

    for i, agent in enumerate(agents):
        if i == target_index:
            continue
        day_schedule = agent[agent['day'] == target_day]['act'].tolist() # get non-target agent's schedule for comparison
        if len(day_schedule) != len(target_day_schedule): # sanity check
            print("🚨 Something is wrong! Agent schedules don't match. 🚨")
            continue
        matches = sum([a1 == a2 for a1, a2 in zip(day_schedule, target_day_schedule)]) # count how many activities match
        if matches >= threshold:
            pid = agent.iloc[0]['p_id'] # can grab agent's p_id from any row in their dataframe
            similar_agents.append((pid, matches))
    return similar_agents # a list of tuples

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0  # Earth's radius in km
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    return R * c

def find_long_commuters(agents, min_distance_km=30):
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

def find_agents_in_place(agents, place_name):
    place_hexes = PLACE_HEX_DICT.get(place_name.lower())
    if place_hexes is None: # sanity check
        print("🚨 Something is wrong! A place is missing its hexes. 🚨")
    
    matched_agents = [] # initialize the list
    for agent in agents:
        h3_home = agent.iloc[0]['h3_home'] # can get home location for any row in agent's dataframe
        if h3_home in place_hexes: # check if agent's home is located in this place
            pid = agent.iloc[0]['p_id'] # can grab agent's p_id from any row of their dataframe
            matched_agents.append(pid)
    return matched_agents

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

def find_agents_with_high_entropy(agents, threshold=1.5):
    high_entropy_agents = []
    for agent in agents:
        ent = compute_agent_entropy(agent)
        if ent >= threshold:
            pid = agent.iloc[0]['p_id']
            high_entropy_agents.append((pid, ent))
    return high_entropy_agents

def analyze_agents_across_files(folder_path, num_files=3, distance_threshold=30, entropy_threshold=1.5):
    folder = Path(folder_path) # path to the synthetic population
    total_results = {
        'similar_schedules': [],
        'long_commutes': [],
        'saratoga_springs_residents': [],
        'park_city_residents': [],
        'active_agents': [],
        'chaotic_schedules': []
    }

    files = list(folder.glob("*.parquet"))[:num_files]

    for file in files:
        print(f"Processing: {file.name}")
        agents = load_agents_from_parquet(file)

        # Pick the first agent as the baseline for "similar" comparison
        similar = find_similar_agents(agents, target_index=0, target_day="mon", threshold=20)
        total_results['similar_schedules'].extend([pid for pid in similar])

        commuters = find_long_commuters(agents, min_distance_km=distance_threshold)
        total_results['long_commutes'].extend([pid for pid in commuters])

        ss_agents = find_agents_in_place(agents, 'saratoga_springs')
        total_results['saratoga_springs_residents'].extend([pid for pid in ss_agents])

        pc_agents = find_agents_in_place(agents, 'park_city')
        total_results['park_city_residents'].extend([pid for pid in pc_agents])

        active = find_agents_with_active_lifestyles(agents, min_non_home_hours=60)
        total_results['active_agents'].extend([pid for pid in active])

        chaotic = find_agents_with_high_entropy(agents, threshold=entropy_threshold)
        total_results['chaotic_schedules'].extend([pid for pid in chaotic])

    return total_results

def print_analysis_results(total_results, max_print=10):
    print("\n---------- Agents with Similar Monday Schedules ----------")
    print(total_results['similar_schedules'][:max_print])

    print("\n---------- Long-Distance Commuters (≥ threshold km) ----------")
    print(total_results['long_commutes'][:max_print])

    print("\n---------- Residents of Saratoga Springs ----------")
    print(total_results['saratoga_springs_residents'][:max_print])

    print("\n---------- Residents of Park City ----------")
    print(total_results['park_city_residents'][:max_print])

    print("\n---------- Agents with ≥60 Hours of Non-Home Activity ----------")
    print(total_results['active_agents'][:max_print])

    print("\n---------- Agents with High Schedule Entropy (≥ threshold) ----------")
    print(total_results['chaotic_schedules'][:max_print])

def main():
    results = analyze_agents_across_files("Synthetic Population", num_files=30)
    print_analysis_results(results)

if __name__ == "__main__":
    main()

