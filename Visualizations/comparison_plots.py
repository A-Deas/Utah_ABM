import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------
# Load and label multiple agent files
# -------------------------------
def load_multiple_agents(agent_files):
    dfs = []
    for file in agent_files:
        df = pd.read_csv(file)

        # Extract a more descriptive label from agent_type
        agent_type = df["agent_type"].iloc[0]
        df["agent_label"] = agent_type

        # Prepare day and hour
        day_order = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
        df["day"] = pd.Categorical(df["day"], categories=day_order, ordered=True)
        df["hour_num"] = df["hour"].str.slice(0, 2).astype(int)
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)

# -------------------------------
# Plot overlaid exposure bars
# -------------------------------
def plot_overlayed_hourly_exposure(df):
    fig, axes = plt.subplots(3, 3, figsize=(15, 8), sharey=True)
    axes = axes.flatten()

    agent_labels = df["agent_label"].unique()
    colors = sns.color_palette("colorblind", n_colors=len(agent_labels))
    color_dict = dict(zip(agent_labels, colors))

    for i, day in enumerate(df["day"].cat.categories):
        ax = axes[i]
        ax.set_title(day.capitalize())
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("PM2.5")
        ax.set_xticks(range(0, 27, 3))
        ax.set_xticklabels([f"{h:02d}" for h in range(0, 27, 3)])
        ax.set_ylim(0, 7)

        day_data = df[(df["day"] == day) & (df["pm2.5"] > 0)]

        for label in agent_labels:
            agent_data = day_data[day_data["agent_label"] == label]
            ax.bar(agent_data["hour_num"],
                   agent_data["pm2.5"],
                   color=color_dict[label],
                   label=label,
                   alpha=0.5,  # transparency for overlay
                   width=0.8)

    # Remove any unused subplot
    for j in range(len(df["day"].cat.categories), len(axes)):
        fig.delaxes(axes[j])

    # Move legend up to a better position
    handles = [plt.Rectangle((0, 0), 1, 1, color=color_dict[label], alpha=0.5) for label in agent_labels]
    fig.legend(handles, agent_labels, title="Agent Type", loc="lower right",bbox_to_anchor=(.96, 0.05), ncol=len(agent_labels))

    fig.suptitle("Agent Hourly PM2.5 Exposure Comparison", fontsize=16, weight='bold')
    plt.tight_layout()
    plt.savefig("/Users/p5d/Desktop/Temp Images/comparison.png", dpi=300, bbox_inches="tight")
    plt.show()

# -------------------------------
# Main execution
# -------------------------------
def main():
    agent_files = [
        "/Users/p5d/Documents/Python/ABM Practice/Utah/Output/Hourly/2019HU0299678-1464101_hourly_exposure.csv",
        "/Users/p5d/Documents/Python/ABM Practice/Utah/Output/Hourly/2016000242943-5606604_hourly_exposure.csv"
    ]
    df = load_multiple_agents(agent_files)
    plot_overlayed_hourly_exposure(df)

if __name__ == "__main__":
    main()