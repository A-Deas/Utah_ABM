import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import to_rgb
from colorsys import rgb_to_hls, hls_to_rgb
from pathlib import Path
import matplotlib.patches as patches

YOUTH_AGE10_15 = [('2015001247823-796304', 'youth__age10_15', 'Logan'), ('2018HU1030245-2047905', 'youth__age10_15', 'Saratoga Springs'), ('2015001080642-209305', 'youth__age10_15', 'Salt Lake City'), ('2015001296186-6559403', 'youth__age10_15', 'St. George'), ('2017000552403-4774302', 'unemp__seeking_work', 'Vernal'), ('2018HU1030245-2047306', 'youth__age10_15', 'Saratoga Springs')]
YOUTH_AGE05_09 = [('2015001029583-1143004', 'youth__age05_09', 'Saratoga Springs'), ('2019HU0721597-4543501', 'retired', 'Salt Lake City'), ('2018HU0702908-2005402', 'retired', 'St. George'), ('2015001426280-1497501', 'other', 'Logan'), ('2016000542909-7891503', 'homemaker', 'Park City'), ('2019HU1347287-5105602', 'homemaker', 'Vernal')]
YOUTH_UNDER05 = [('2016001257916-4754903', 'youth__age_under05', 'Salt Lake City'), ('2018HU1357049-1491005', 'youth__age_under05', 'St. George'), ('2016000011016-2548603', 'youth__age_under05', 'Logan'), ('2017000454983-2843103', 'youth__age_under05', 'Saratoga Springs'), ('2018HU1159542-8120404', 'youth__age_under05', 'Park City'), ('2018HU0533191-5304206', 'youth__age_under05', 'Vernal')]
SET_7_RETIRED = [('2016001216893-6562401', 'retired', 'Park City'), ('2017000980438-723001', 'retired', 'St. George'), ('2019HU0022790-143602', 'retired', 'Salt Lake City'), ('2015000051000-1505701', 'homemaker', 'Saratoga Springs'), ('2015001363088-4620701', 'retired', 'Vernal'), ('2017001032822-1526906', 'youth__age_under05', 'Logan')]
STUDENT_LF_ELIG = [('2015000552796-4278801', 'student__lf_elig', 'Vernal'), ('2018GQ0131772-1372501', 'student__lf_elig', 'Salt Lake City'), ('2015001053951-2213103', 'student__lf_elig', 'Saratoga Springs'), ('2016000692538-7526301', 'student__lf_elig', 'Park City'), ('2015000257785-6769304', 'student__lf_elig', 'St. George'), ('2018HU0493532-1536603', 'student__lf_elig', 'Logan')]
AGE10_15 = [('2016000433888-857003', 'student__age10_15', 'Salt Lake City'), ('2016000335356-1151403', 'student__age10_15', 'Saratoga Springs'), ('2016001332990-7311804', 'student__age10_15', 'Park City'), ('2018HU0443742-5519503', 'student__age10_15', 'Vernal'), ('2017001042895-7241704', 'student__age10_15', 'St. George'), ('2016000301347-804806', 'student__age10_15', 'Logan')]
SET_4_AGE05_09 = [('2015000003167-7273305', 'student__age05_09', 'Park City'), ('2015000955325-1994507', 'student__age05_09', 'Saratoga Springs'), ('2019HU0847758-1043505', 'student__age05_09', 'Salt Lake City'), ('2017000642754-5277604', 'student__age10_15', 'Vernal'), ('2019HU0011450-1864306', 'student__age_under05', 'St. George'), ('2015001201196-913804', 'student__age05_09', 'Logan')]
SET_3_UNDER05 =[('2015000900652-50703', 'student__age_under05', 'Salt Lake City'), ('2018HU0054699-2951405', 'student__age05_09', 'Saratoga Springs'), ('2015001461562-1686308', 'student__age05_09', 'St. George'), ('2015000630709-1438903', 'childcare', 'Logan'), ('2016001204913-7907103', 'childcare', 'Park City'), ('2017000085011-5063803', 'childcare', 'Vernal')]
SET_2_UNEMP = [('2015000081183-102202', 'unemp__seeking_work', 'Salt Lake City'), ('2017000550295-1538702', 'homemaker', 'Saratoga Springs'), ('2017000536404-7323101', 'retired', 'Park City'), ('2019HU1347287-5105102', 'homemaker', 'Vernal'), ('2018HU0695231-2408603', 'homemaker', 'St. George'), ('2017001191454-2634501', 'unemp__seeking_work', 'Logan')]
WRK_ONLY = [ ('2015000088229-47001', 'wrk_only', 'Salt Lake City'), ('2017000541401-2935001', 'wrk_only', 'Saratoga Springs'), ('2018HU0229669-7435401', 'wrk_only', 'Park City'), ('2019HU0191154-6898702', 'wrk_only', 'St. George'), ('2018HU0412093-3298302', 'wrk_only','Logan'), ('2016001473171-4766501', 'wrk_only', 'Vernal') ]

# Define this globally
ACTIVITIES = [
    "home", "work_emp", "work_home", "work_related",
    "meals", "school",
    "retail", "errands",
    "leisure", "exercise",
    "childcare", "adult_care",
    "services", "dropoff_pickup",
    "volunteer", "visit_friends_relatives", "religious_community", "medical",
    "travel", "change_transp", "other",
    "unknown"
]

AGENT_TYPES = ["wrk__student", "wrk_only", "unemp__seeking_work",
               "student__age_under05", "student__age05_09", "student__age10_15", "student__lf_elig",
               "youth__age_under05", "youth__age05_09", "youth__age10_15",
               "childcare", "homemaker", "retired", "other"
               ]

# Create a color paletter
# base_colors = sns.color_palette("tab20")  # Get the default 20 colors from tab20
# extra_colors = [(75/255, 0, 130/255), 
#                 (240/255, 128/255, 128/255)]  # Light Coral
# GLOBAL_PALETTE = base_colors + extra_colors # Combine

base_colors = sns.color_palette("tab20")
light_coral = (220/255, 20/255, 60/255)
indigo = (75/255, 0, 130/255)
custom_colors = [indigo] + base_colors[:6] + [light_coral] + base_colors[6:]
# Now move custom_colors[7:9] (2 colors) to position 2
to_move = custom_colors[7:10]  # The slice you want to move
del custom_colors[7:10]        # Remove them from their original spot
custom_colors = custom_colors[:1] + to_move + custom_colors[1:]
to_move = custom_colors[16:18]  # The slice you want to move
del custom_colors[16:18]        # Remove them from their original spot
custom_colors = custom_colors + to_move 


GLOBAL_PALETTE = custom_colors # Combine
PALETTE_DICT = dict(zip(ACTIVITIES, GLOBAL_PALETTE))

# -------------------------------
# Load the agent exposure CSV
# -------------------------------
def load_agent_data(agent_id, agent_type):
    path = f'Output/{agent_type}/{agent_id}_hourly_exposure.csv'
    df = pd.read_csv(path)

    # Ensure day is ordered
    day_order = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
    df["day"] = pd.Categorical(df["day"], categories=day_order, ordered=True)

    # Extract numeric hour from hour string (e.g., "00-01" -> 0)
    df["hour_num"] = df["hour"].str.slice(0, 2).astype(int)
    return df

# -------------------------------
# Plot exposure by day and hour
# -------------------------------
def plot_hourly_exposure(df, agent_id, agent_type, agent_place, current_set):
    fig, axes = plt.subplots(3, 3, figsize=(15, 8), sharey=True)
    axes = axes.flatten()

    for i, day in enumerate(df["day"].cat.categories):
        ax = axes[i]
        day_data = df[df["day"] == day]

        # Only plot bars for nonzero exposure
        nonzero_data = day_data[day_data["pm2.5"] >= 0]

        sns.barplot(
            data=nonzero_data,
            x="hour_num",
            y="pm2.5",
            hue="activity",
            hue_order=ACTIVITIES,
            dodge=False,
            ax=ax,
            palette=PALETTE_DICT
        )

        ax.set_title(day.capitalize())
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("PM2.5")
        ax.set_xticks(range(0, 27, 3))
        ax.set_xticklabels([f"{h:2d}" for h in range(0, 27, 3)])
        ax.set_ylim(0, 40)
        ax.legend_.remove()

    # Remove any unused subplot if necessary
    if len(axes) > len(df["day"].cat.categories):
        for j in range(len(df["day"].cat.categories), len(axes)):
            fig.delaxes(axes[j])

    # Add a single unified legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Activity", loc="lower right", ncol=5, bbox_to_anchor=(.96, 0.05))
    fig.suptitle(f"{agent_type} Agent from {agent_place} - Hourly PM2.5 Exposure by Day and Activity", fontsize=16, weight='bold')

    plt.tight_layout()
    save_path = Path(f"Visualizations/{current_set}/Agent Exposure Plots/{agent_id}_{agent_type}.png")
    save_path.parent.mkdir(parents=True, exist_ok=True) # create the parent directory if it doesn't exist
    plt.savefig(save_path, dpi=300, bbox_inches="tight")

def plot_activity_schedule(df, agent_id, agent_type, agent_place, current_set):
    day_order = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
    hour_order = list(range(24))  # 0 to 23

    # Ensure correct ordering
    df = df.copy()
    df["day"] = pd.Categorical(df["day"], categories=day_order, ordered=True)
    df = df.sort_values(["day", "hour_num"])

    # Plot setup
    fig, ax = plt.subplots(figsize=(15, 5))
    cell_width = 1
    cell_height = 1

    # Draw one rectangle per hour per day
    for _, row in df.iterrows():
        day = row["day"]
        hour = row["hour_num"]
        activity = row["activity"]
        color = PALETTE_DICT.get(activity, (0.8, 0.8, 0.8))
        rect = patches.Rectangle((hour, day_order.index(day)), cell_width, cell_height,
                                 facecolor=color, edgecolor="gray", linewidth=0.5)
        ax.add_patch(rect)

    # Axes formatting
    ax.set_xlim(0, 24)
    ax.set_ylim(0, len(day_order))
    ax.set_yticks([i + 0.5 for i in range(len(day_order))])
    ax.set_yticklabels([d.capitalize() for d in day_order])
    ax.set_xticks(range(0, 25, 3))
    ax.set_xticklabels([f"{h:02d}" for h in range(0, 25, 3)])
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Day")
    ax.set_title(f"{agent_type} Agent from {agent_place} - Weekly Activity Schedule", fontsize=14)
    ax.invert_yaxis() # Reverse the order of the days (Monday on top)

    handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE_DICT[act]) for act in ACTIVITIES]
    labels = ACTIVITIES
    fig.legend(handles, labels, title="Activity", loc="lower center", ncol=11, fontsize='medium', bbox_to_anchor=(0.5, -0.15))

    # Save figure
    save_path = Path(f"Visualizations/{current_set}/Agent Activity Tables/{agent_id}_{agent_type}.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_custom_monday_activity_grid(all_agents_dfs, current_set):
    cell_width = 1
    cell_height = 1

    fig_height = len(all_agents_dfs) * cell_height + 1
    fig, ax = plt.subplots(figsize=(15, 5))

    # Draw grid of colored rectangles
    for row_idx, (agent_id, agent_type, agent_place, df) in enumerate(all_agents_dfs):
        mon_df = df[df["day"] == "mon"].copy()
        label = f"{agent_place} ({agent_type})"

        for _, row in mon_df.iterrows():
            hour = int(row["hour_num"])
            activity = row["activity"]
            color = PALETTE_DICT.get(activity, (0.8, 0.8, 0.8))  # fallback to gray
            rect = patches.Rectangle((hour, row_idx), cell_width, cell_height, facecolor=color, edgecolor="gray", linewidth=0.5)
            ax.add_patch(rect)

        # Add y-axis label for the agent
        ax.text(-1, row_idx + 0.5, label, va='center', ha='right', fontsize=10)

    # Format axes
    ax.set_xlim(0, 24)
    ax.set_ylim(0, len(all_agents_dfs))
    ax.set_yticks([])  # We use text instead
    ax.set_xticks(range(0, 25, 3))
    ax.set_xticklabels([f"{h:02d}" for h in range(0, 25, 3)])
    ax.set_xlabel("Hour of Day")
    ax.set_title("Monday Activity Schedules Across Agents", fontsize=14, weight="bold")

    # Add legend
    handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE_DICT[act]) for act in ACTIVITIES]
    labels = ACTIVITIES
    fig.legend(handles, labels, title="Activity", loc="lower center", ncol=11, fontsize='medium', bbox_to_anchor=(.55, -0.15))

    # Save
    save_path = Path(f"Visualizations/{current_set}/monday_activity_grid.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_average_exposures(agents_df, current_set):
    # Create DataFrame with average exposures
    summary_df = pd.DataFrame(agents_df, columns=["agent_id", "agent_type", "agent_place", "avg_pm25"])
    summary_df.sort_values("avg_pm25", inplace=True, ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=summary_df,
        x="agent_place",
        y="avg_pm25",
        hue="agent_type",
        dodge=False,
        palette="tab10",
        ax=ax
    )
    ax.set_ylabel("Average PM2.5 Exposure")
    ax.set_xlabel("Agent Location")
    ax.set_title("Average Weekly PM2.5 Exposure by Agent", fontsize=14, weight='bold')
    ax.set_ylim(0, 30)
    for tick in ax.get_xticklabels():
        tick.set_rotation(45)

    plt.tight_layout()
    save_path = Path(f"Visualizations/{current_set}/average_pm25_exposure_histogram.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def main():
    current_set = 'set_4_age05_09'
    agents_summary = []
    all_agents_dfs = []

    for agent_id, agent_type, agent_place in SET_4_AGE05_09:
        df = load_agent_data(agent_id, agent_type)
        plot_hourly_exposure(df, agent_id, agent_type, agent_place, current_set)
        plot_activity_schedule(df, agent_id, agent_type, agent_place, current_set)

        avg_pm25 = df["pm2.5"].mean()
        agents_summary.append((agent_id, agent_type, agent_place, avg_pm25))
        all_agents_dfs.append((agent_id, agent_type, agent_place, df))

    plot_average_exposures(agents_summary, current_set)
    plot_custom_monday_activity_grid(all_agents_dfs, current_set)

if __name__ == "__main__":
    main()
