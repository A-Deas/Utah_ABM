import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import to_rgb
from colorsys import rgb_to_hls, hls_to_rgb

# Define this globally
ACTIVITIES = [
    "home", "school", "meals",
    "work_emp", "work_home", "work_related",
    "retail", "errands", "services",
    "childcare", "dropoff_pickup", "adult_care",
    "leisure", "exercise", "volunteer",
    "visit_friends_relatives", "religious_community", "medical",
    "travel", "change_transp", "other",
    "unknown"
]


# Create a color paletter
base_colors = sns.color_palette("tab20")  # Get the default 20 colors from tab20
extra_colors = [(75/255, 0, 130/255), (0, 0, 0)]  # Add 2 extra custom colors manually (indigo and black)
GLOBAL_PALETTE = base_colors + extra_colors # Combine
PALETTE_DICT = dict(zip(ACTIVITIES, GLOBAL_PALETTE))

# -------------------------------
# Load the agent exposure CSV
# -------------------------------
def load_agent_data(agent_id):
    path = f'Output/wrk_only/{agent_id}_hourly_exposure.csv'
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
def plot_hourly_exposure(df, agent_id):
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
        ax.set_ylim(0, 20)
        ax.legend_.remove()

    # Remove any unused subplot if necessary
    if len(axes) > len(df["day"].cat.categories):
        for j in range(len(df["day"].cat.categories), len(axes)):
            fig.delaxes(axes[j])

    # Add a single unified legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Activity", loc="lower right", ncol=4, bbox_to_anchor=(.96, 0.05))
    agent_type = df["agent_type"].iloc[0]
    fig.suptitle(f"Agent Type: {agent_type} - Hourly PM2.5 Exposure by Day and Activity", fontsize=16, weight='bold')

    plt.tight_layout()
    plt.savefig(f"Visualizations/Agent Exposure Plots/wrk_only/{agent_id}.png", dpi=300, bbox_inches="tight")

# def overlay_hourly_exposures(agent_files):
#     plt.figure(figsize=(14, 6))

#     for file in agent_files:
#         df = pd.read_csv(file)
#         agent_id = df['agent_type'].iloc[0]  # or 'urban_pop_id' if available
#         pm_values = df['pm2.5'].values
#         plt.plot(range(len(pm_values)), pm_values, label=agent_id, alpha=0.7)

#     plt.xlabel("Hour (0–167)")
#     plt.ylabel("PM2.5")
#     plt.title("Hourly PM2.5 Exposure Overlay Across Agents")
#     plt.legend()
#     plt.tight_layout()
    # plt.show()

# -------------------------------
# Main execution
# -------------------------------
def main():
    for agent_id in ['2016000219640-2679302', '2016000219640-2679402', '2016000219640-2679502', '2016000219640-2679602', '2016000219640-2679702']:
        df = load_agent_data(agent_id)
        plot_hourly_exposure(df, agent_id)

if __name__ == "__main__":
    main()
