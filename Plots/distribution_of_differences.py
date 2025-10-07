import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

def load_agent_metrics():
    file = 'Difference Metrics/agent_difference_metrics.parquet'
    agent_df = pd.read_parquet(file)
    print(len(agent_df))
    return agent_df

def plot_mpd_distribution(agent_df):
    num_nans = agent_df["agent_mpe"].isna().sum()
    data = agent_df["agent_mpe"].dropna().values

    # Compute summary stats
    min_val = np.min(data)
    q1 = np.percentile(data, 25)
    q2 = np.percentile(data, 50)
    q3 = np.percentile(data, 75)
    p98 = np.percentile(data, 98)
    max_val = np.max(data)
    iqr = q3 - q1

    print(f"\n--- MPD ---")
    print(f"Min: {min_val:.3f}")
    print(f"Q1 (25th percentile): {q1:.3f}")
    print(f"Median (Q2): {q2:.3f}")
    print(f"Q3 (75th percentile): {q3:.3f}")
    print(f"Max: {max_val:.3f}")
    print(f"IQR: {iqr:.3f}")
    print(f"The number of NaN values is: {num_nans}")

    # Plot histogram
    plt.figure(figsize=(10, 6))
    plt.hist(data, bins=100, color='skyblue', edgecolor='black', alpha=0.6, density=False)

    # Add summary lines with value labels
    plt.axvline(min_val, color='green', linestyle='--', label=f"Min = {min_val:.2f}")
    plt.axvline(q1, color='blue', linestyle='--', label=f"Q1 = {q1:.2f}")
    plt.axvline(q2, color='salmon', linestyle='--', label=f"Median = 0.00")
    plt.axvline(q3, color='orange', linestyle='--', label=f"Q3 = {q3:.2f}")
    plt.axvline(max_val, color='darkred', linestyle='--', label=f"Max = {max_val:.2f}")

    plt.axvspan(q1, min_val, color='blue', alpha=0.1, label='Overestimations')
    plt.axvspan(q3, max_val, color='darkorange', alpha=0.1, label='Underestimations')

    # Labeling
    plt.title(f"Distribution of MPD", fontsize=16, weight='bold')
    plt.xlabel("Mean percentage difference (μg/m³)")
    plt.ylabel("Number of agents (measured in millions)")
    plt.legend(loc='upper right', bbox_to_anchor=(0.95, 1.0))
    plt.tight_layout()

    # Save
    plt.savefig(f"Plots/Difference Metric Distributions/mpe_histogram.png", dpi=300, bbox_inches="tight")
    plt.show()

def plot_mapd_distribution(agent_df):
    num_nans = agent_df["agent_mape"].isna().sum()
    data = agent_df["agent_mape"].dropna().values

    # Compute summary stats
    min_val = np.min(data)
    q1 = np.percentile(data, 25)
    q2 = np.percentile(data, 50)
    q3 = np.percentile(data, 75)
    p98 = np.percentile(data, 98)
    max_val = np.max(data)
    iqr = q3 - q1

    print(f"\n--- MAPD ---")
    print(f"Min: {min_val:.3f}")
    print(f"Q1 (25th percentile): {q1:.3f}")
    print(f"Median (Q2): {q2:.3f}")
    print(f"Q3 (75th percentile): {q3:.3f}")
    print(f"Max: {max_val:.3f}")
    print(f"IQR: {iqr:.3f}")
    print(f"The 98th percentile is: {p98:.2f}")
    print(f"The number of NaN values is: {num_nans}")

    # Plot histogram
    plt.figure(figsize=(10, 6))
    plt.hist(data, bins=100, color='skyblue', edgecolor='black', alpha=0.6, density=True)

    # Add summary lines with value labels
    plt.axvline(min_val, color='green', linestyle='--', label=f"Min = {min_val:.2f}")
    plt.axvline(q1, color='blue', linestyle='--', label=f"Q1 = {q1:.2f}")
    plt.axvline(q2, color='salmon', linestyle='--', label=f"Median = {q2:.2f}")
    plt.axvline(q3, color='orange', linestyle='--', label=f"Q3 = {q3:.2f}")
    plt.axvline(p98, color='red', linestyle='--', label=f"P98 = {p98:.2f}")
    plt.axvline(max_val, color='darkred', linestyle='--', label=f"Max = {max_val:.2f}")

    # Gently shade the range from 98th percentile to max
    plt.axvspan(p98, max_val, color='red', alpha=0.1, label='High misestimations')

    # Labeling
    # plt.title(f"Distribution of MAPD", fontsize=16, weight='bold')
    plt.xlabel("Mean absolute percentage difference (μg/m³)")
    plt.ylabel("Number of agents (measured in millions)")
    plt.legend(loc='upper right', bbox_to_anchor=(0.95, 1.0))
    plt.tight_layout()

    # Place one more tick at the top of the yaxis
    ax = plt.gca()
    ax.set_ylim(top=.25)

    # Save
    plt.savefig(f"Plots/Difference Metric Distributions/mapd_histogram.png", dpi=300, bbox_inches="tight")
    plt.show()

def main():
    agent_df = load_agent_metrics()
    
    plot_mpd_distribution(agent_df)
    plot_mapd_distribution(agent_df)

if __name__ == "__main__":
    main()
