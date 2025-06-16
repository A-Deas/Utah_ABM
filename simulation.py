from repast4py import context as ctx, core, space, schedule, logging, random
from repast4py.space import ContinuousPoint as cpt, DiscretePoint as dpt, BorderType, OccupancyType, BoundingBox
from repast4py.parameters import create_args_parser, init_params
from mpi4py import MPI
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from typing import Tuple
from scipy.spatial import cKDTree
from pathlib import Path
import time
import random as pyrandom # so we don't confuse with repast4py's random
import h3
import pickle
import csv

AGENT_TYPES = ["wrk__student", "wrk_only", "unemp__seeking_work",
               "student__age_under05", "student__age05_09", "student__age10_15", "student__lf_elig",
               "youth__age_under05", "youth__age05_09", "youth__age10_15",
               "childcare", "homemaker", "retired", "other"
               ]
AGENTS_TO_LOG = ['2016000219640-2679302', '2016000219640-2679402', '2016000219640-2679502', '2016000219640-2679602', '2016000219640-2679702']

def load_pm25_lookup(pollution_file):
    df = pd.read_parquet(pollution_file)
    df = df.astype({'h3_polyfill': str, 'day': int, 'value': float})
    
    # Create a nested dictionary: {day: {hex: pm_value, hex: pm_value, ...} }
    lookup = {
        day: day_df.set_index('h3_polyfill')['value'].to_dict()
        for day, day_df in df.groupby('day')
    }

    return lookup

# def load_pm25_lookup(pollution_file):
#     df = pd.read_parquet(pollution_file)
#     df = df.astype({'h3_polyfill': str}) 
#     df = df.astype({'value': float}) 
#     lookup = df.set_index('h3_polyfill')['value'].to_dict()
#     return lookup

def load_act_amn_dict():
    with open("Amenities/activity_amenities_dictionary.pkl", "rb") as f:
        act_amn_dict = pickle.load(f)
    return act_amn_dict

def load_hex_amn_dict():
    with open("Amenities/hex_amenities_dictionary.pkl", "rb") as f:
        hex_amn_dict = pickle.load(f)
    return hex_amn_dict

class Person(core.Agent):
    def __init__(self, id: int, rank: int, schedule_df: pd.DataFrame):
        super().__init__(id, rank)

        # Constants defining the agents
        self.urban_pop_id = schedule_df.iloc[0].p_id
        self.age = schedule_df.iloc[0].age
        self.sex = schedule_df.iloc[0].sex
        self.nhts_role = schedule_df.iloc[0].nhts_role

        # Define custom order
        day_order = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
        hour_order = [f"{str(h).zfill(2)}-{str((h+1)).zfill(2)}" for h in range(24)]

        # Convert columns to ordered categorical
        schedule_df["day"] = pd.Categorical(schedule_df["day"], categories=day_order, ordered=True)
        schedule_df["hour"] = pd.Categorical(schedule_df["hour"], categories=hour_order, ordered=True)

        # Sort by day then hour
        self.schedule = schedule_df.sort_values(by=["day", "hour"]).reset_index(drop=True)

        self.hourly_exposure = []

    def step(self, tick, lookup_table, act_amn_dict, hex_amn_dict):
        """ Advance agent one tick and log hourly exposure with context """

        day_order = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
        hour_order = [f"{str(h).zfill(2)}-{str((h+1)).zfill(2)}" for h in range(24)]

        day_index = (tick // 24) % 7
        hour_index = tick % 24

        lookup_day = day_index + 1  # because days numbered from 1 to 7

        day_str = day_order[day_index]
        hour_str = hour_order[hour_index]

        match = self.schedule[
            (self.schedule["day"] == day_str) &
            (self.schedule["hour"] == hour_str)
        ]

        match_idx = match.index[0]
        act_row = self.schedule.loc[match_idx]
        act_type = act_row.act
        agent_type = act_row.nhts_role

        h3_act_hex = act_row.h3_act

        if h3_act_hex is None:
            prev_tick = max(tick - 1, 0)
            prev_day_index = (prev_tick // 24) % 7
            prev_hour_index = prev_tick % 24
            prev_day_str = day_order[prev_day_index]
            prev_hour_str = hour_order[prev_hour_index]

            prev_match = self.schedule[
                (self.schedule["day"] == prev_day_str) &
                (self.schedule["hour"] == prev_hour_str)
            ]


            prev_hex = prev_match.iloc[0].h3_act

            # Find nearby hexes within ~18km (adjust ring level as needed)
            disk_size = 3 # 22 # check your math notes
            neighbors = h3.grid_disk(prev_hex, disk_size) # returns all hexagons within k = disc_size
                                                          # rings from the central hexagon. The max distance
                                                          # from the center to any hexagon in the disk is roughly
                                                          # k times the edge length
            
            # Only keep hexes in Utah (those with data)
            valid_neighbors = [hex for hex in neighbors if hex in lookup_table.get(lookup_day)]

            # Only keep hexes which contain possible amenities for the current activity
            activity_amenities = act_amn_dict.get(act_type, []) # list of possible amenities for this activity

            filtered_neighbors = []
            for hex in valid_neighbors:
                amenities = hex_amn_dict.get(hex, []) # list of amenities for this hex
                if any(a in amenities for a in activity_amenities):
                    filtered_neighbors.append(hex)

            # If any hexes matched, randomly choose one of them. Otherwise, fall back to full valid_neighbors set.
            if filtered_neighbors:
                h3_act_hex = pyrandom.choice(filtered_neighbors)
            else:
                h3_act_hex = pyrandom.choice(valid_neighbors) 

            # Save back to schedule for future steps
            self.schedule.at[match_idx, "h3_act"] = h3_act_hex

        # Get corresponding pollution value at that hex
        # pm_val = lookup_table.get(h3_act_hex)

        pm_val = lookup_table.get(lookup_day).get(h3_act_hex)

        entry = {
            "agent_type": agent_type,
            "tick": tick,
            "day": day_str,
            "hour": hour_str,
            "activity": act_type,
            "h3_act_loc": h3_act_hex,
            "pm2.5": pm_val
        }

        # self.hourly_exposure.append(entry)

        if self.urban_pop_id in AGENTS_TO_LOG:  
            role_dir = Path("Output") / agent_type
            role_dir.mkdir(parents=True, exist_ok=True)
            output_file = role_dir / f"{self.urban_pop_id}_hourly_exposure.csv"

            # At tick 0, open in write mode to overwrite any old file, else just append each entry
            if tick == 0:
                with open(output_file, mode="w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=entry.keys())
                    writer.writeheader()
                    writer.writerow(entry)
            else:
                with open(output_file, mode="a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=entry.keys())
                    writer.writerow(entry)


def load_agents_by_file_partition(folder_path: str, context, rank: int, comm_size: int):
    folder = Path(folder_path)

    #activity_files = sorted(folder.glob("*.parquet"))[:1] # full list of files sorted in ascending order  
    activity_files = [folder / "acts_cohort_49__2_fmt.parquet"] # use one specific file for testing debugging

    # Each rank gets a round-robin slice of the files
    assigned_files = activity_files[rank::comm_size] # Python slice: start at index=rank and take every comm_size file from the list

    total_loaded = 0
    agent_id = 0

    for file in assigned_files:
        df = pd.read_parquet(file)

        # Group the DataFrame by p_id
        grouped = df.groupby("p_id", observed=False) # creates a groupby object that assigns the entire 168 row dataframe to each agent via AND INCLUDING their p_id
                                                     # This really just slices the list in each parquet file into 168 row chunks 
                                                     # The columns of this dataframe are exactly the same as the original parquet file

        for pid, schedule_df in grouped: # schedule_df is the name we are giving to the dataframe assigned to each agent
            agent = Person(agent_id, rank, schedule_df)
            context.add(agent)
            agent_id += 1
            total_loaded += 1

    print(f"[Rank {rank}] Loaded {total_loaded} agents from {len(assigned_files)} files", flush=True)

class ActivitiesModel:

    def __init__(self, comm, params):
        self.comm = comm
        self.rank = self.comm.Get_rank()
        self.context = ctx.SharedContext(comm)
        self.params = params

        self.runner = schedule.init_schedule_runner(comm)
        self.runner.schedule_repeating_event(at=0, interval=1, evt=self.step)
        # self.runner.schedule_repeating_event(1, 1, self.log_agents)
        self.runner.schedule_stop(params['stop.at'])
        # self.runner.schedule_end_event(self.at_end)

        # Geographic bounds
        self.min_lon = params['min_lon']
        self.max_lon = params['max_lon']
        self.min_lat = params['min_lat']
        self.max_lat = params['max_lat']

        box = BoundingBox(self.min_lon, self.max_lon - self.min_lon, self.min_lat, self.max_lat - self.min_lat, 0, 0)
        self.space = space.SharedCSpace('space', bounds=box, borders=BorderType.Sticky, occupancy=OccupancyType.Multiple, buffer_size=2, comm=comm, tree_threshold=100)
        self.context.add_projection(self.space)

        self.pm_lookup = load_pm25_lookup(params['pollution_file'])
        self.act_amn_lookup = load_act_amn_dict()
        self.hex_amn_lookup = load_hex_amn_dict()

        # self.agent_logs = []

        """""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
        Load the agents into the simulation
        """""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""""
        load_agents_by_file_partition(
            folder_path=self.params['activity_schedules_folder'],
            context=self.context,
            rank=self.rank,
            comm_size=self.comm.Get_size())

    def step(self):
        current_tick = self.runner.schedule.tick
        for agent in self.context.agents():
            agent.step(current_tick, self.pm_lookup, self.act_amn_lookup, self.hex_amn_lookup)

        if self.rank == 0:
            if current_tick == 0:
                self._start_time = time.time()
            elif (current_tick + 1) % 24 == 0:
                elapsed = time.time() - self._start_time
                formatted = time.strftime('%H:%M:%S', time.gmtime(elapsed))
                print(f"[Tick {current_tick}] Elapsed time: {formatted}", flush=True)

    def run(self):
        self.runner.execute()

    # def at_end(self):        
    #     base_dir = Path("Output")
    #     agent_count = 0  # Counter to track how many agents we've saved

    #     for agent in self.context.agents():
    #         role = agent.nhts_role
    #         role_dir = base_dir / role
    #         role_dir.mkdir(parents=True, exist_ok=True)

    #         hourly_df = pd.DataFrame(agent.hourly_exposure)
    #         output_file = role_dir / f"{agent.urban_pop_id}_hourly_exposure.csv"
    #         hourly_df.to_csv(output_file, index=False)

    #         print(f"[Rank {self.rank}] Logged agent {agent.urban_pop_id} ({role}) to file.", flush=True)
    #         agent_count += 1

    #         if agent_count >= 5:
    #             break

    # def at_end(self):        
    #     saved_roles = set()  # Tracks which roles we've already logged
    #     base_dir = Path("Output/Hourly")

    #     for agent in self.context.agents():
    #         role = agent.nhts_role

    #         if role not in saved_roles:
    #             role_dir = base_dir / role
    #             role_dir.mkdir(parents=True, exist_ok=True)

    #             hourly_df = pd.DataFrame(agent.hourly_exposure)
    #             output_file = role_dir / f"{agent.urban_pop_id}_hourly_exposure.csv"
    #             hourly_df.to_csv(output_file, index=False)

    #             print(f"[Rank {self.rank}] Logged agent {agent.urban_pop_id} ({role}) to file.", flush=True)
    #             saved_roles.add(role)

    #         # Stop early if we've logged one of each agent type
    #         if saved_roles == AGENT_TYPES:
    #             break

def run(params):
    model = ActivitiesModel(MPI.COMM_WORLD, params)
    model.run()

if __name__ == "__main__":
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    main_start_time = time.time()

    parser = create_args_parser()
    args = parser.parse_args()
    params = init_params(args.parameters_file, args.parameters)
    run(params)

    main_end_time = time.time()
    main_elapsed = main_end_time - main_start_time
    main_formatted = time.strftime('%H:%M:%S', time.gmtime(main_elapsed))

    if rank == 0:
        print(f"Total simulation runtime: {main_formatted}")