import pandas as pd
import statsmodels.api as sm
import patsy
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

AGENT_TYPE_MAP = {
    "wrk_only": "Worker",
    "wrk__student": "Working student",
    "student__age_under05": "Student (aged under 5)",
    "student__age05_09": "Student (aged 5 to 9)",
    "student__age10_15": "Student (aged 10 to 15)",
    "student__lf_elig": "Student (aged 16+)",
    "childcare": "Childcare attendee",
    "youth__age_under05": "Youth (aged under 5)",
    "youth__age05_09": "Youth (aged 5 to 9)",
    "youth__age10_15": "Youth (aged 10 to 15)",
    "unemp__seeking_work": "Unemployed",
    "retired": "Retired",
    "homemaker": "Homemaker",
    "other": "Other"
}

def load_agent_metrics():
    file = 'Difference Metrics/agent_difference_metrics.parquet'
    agent_df = pd.read_parquet(file)

    # Create high_error label
    mape_cutoff = agent_df["agent_mape"].quantile(0.98)
    agent_df["high_error"] = (agent_df["agent_mape"] >= mape_cutoff).astype(int)

    # Reorder to have baseline first for Patsy
    agent_df['agent_type'] = pd.Categorical(agent_df['agent_type'],
                                            categories=["student__age_under05",  # baseline
                                                        "wrk__student", "wrk_only", "unemp__seeking_work",
                                                        "childcare", "student__age05_09", "student__age10_15", "student__lf_elig",
                                                        "youth__age_under05", "youth__age05_09", "youth__age10_15",
                                                        "homemaker", "retired", "other"],
                                            ordered=False)
    return agent_df

def logistic_regression(agent_df, include_mobility):
    formula = 'high_error ~ C(agent_type)' # y = dependant variable, ~ = separates target from predictors (R-style syntax), + = add variables, C(...) = treat variables as categorical
    if include_mobility:
        formula += ' + non_home_hours'

    y, X = patsy.dmatrices(formula, data=agent_df, return_type='dataframe') # converts data into matrices for regression (X is the design matrix of predictors, one-hot encoded for agent_type)
    model = sm.Logit(y, X).fit() # fit a logistic regression model using statsmodels (sm)
    print(model.summary())

    params = model.params # get the estimated coefficients (in log-odds form), these are the parameters of a logistic regression model
    results = model.conf_int() # get the 95% CIs for each coefficient (still in log-odds form)
    results.columns = ['2.5%', '97.5%']

    # Convert everything to odds ratios
    odds_ratios = np.exp(params)
    results['OR'] = odds_ratios
    results['2.5%'] = np.exp(results['2.5%'])
    results['97.5%'] = np.exp(results['97.5%'])
    return results[['OR', '2.5%', '97.5%']]

def clean_and_align_results_df(results_df):
    results = results_df.copy()
    results = results.drop(index='Intercept', errors='ignore') # Drop the intercept row (the baseline probability)
    results = results[results.index.str.startswith('C(agent_type)[T.')] # Keep only rows that correspond to agent_type dummy variables. Patsy encodes them like: C(agent_type)[T.wrk__student], etc
    results.index = results.index.str.extract(r'C\(agent_type\)\[T\.(.*?)\]', expand=False) # Strip away the Patsy formatting to leave just the raw agent_type names
    return results

def plot_side_by_side_odds_ratios_bars(results_a, results_b):
    # Clean and align
    results_a_clean = clean_and_align_results_df(results_a).rename(columns={'OR': 'OR_A', '2.5%': 'A_2.5%', '97.5%': 'A_97.5%'}) # results for LR using only agent types
    results_b_clean = clean_and_align_results_df(results_b).rename(columns={'OR': 'OR_B', '2.5%': 'B_2.5%', '97.5%': 'B_97.5%'}) # results for LR including mobility
    merged = pd.merge(results_a_clean, results_b_clean, left_index=True, right_index=True)

    # Use nice names where possible
    merged.index = merged.index.map(lambda x: AGENT_TYPE_MAP.get(x, x)) # Replace the raw agent_type names with their nice names. AGENT_TYPE_MAP.get(x, x) means: if x is in the map, use the mapped nice name. Otherwise, just keep x.

    merged = merged.sort_values("OR_A", ascending=False) # Sort by results using only agent type

    agent_types = merged.index.tolist() # Convert the index (which is now the nice names) into a list so you can use it for plotting (y-axis labels)
    y_pos = np.arange(len(agent_types))
    bar_height = 0.35

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.set_theme(style="whitegrid")

    # Bars centered on x=1
    ax.barh(
        y=y_pos - bar_height/2,
        width=merged['OR_A'] - 1,
        left=1,
        xerr=[merged['OR_A'] - merged['A_2.5%'], merged['A_97.5%'] - merged['OR_A']],
        capsize=4,
        color='skyblue',
        height=bar_height,
        label='Without Mobility'
    )

    ax.barh(
        y=y_pos + bar_height/2,
        width=merged['OR_B'] - 1,
        left=1,
        xerr=[merged['OR_B'] - merged['B_2.5%'], merged['B_97.5%'] - merged['OR_B']],
        capsize=4,
        color='salmon',
        height=bar_height,
        label='With Mobility'
    )

    # Reference line
    ax.axvline(x=1, color='black', linestyle='--')

    # Y-axis
    ax.set_yticks(y_pos)
    ax.set_yticklabels(agent_types)
    ax.invert_yaxis()

    # Labels
    ax.set_xlabel('Odds Ratio')
    # ax.set_title('Odds Ratios by Agent Type\n(With and Without Mobility)', fontsize=16, weight='bold')
    ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    plt.savefig(f"Plots/Logistic Regression/odds_ratios.png", dpi=300, bbox_inches="tight")
    plt.show()

def main():
    agent_df = load_agent_metrics()
    results_a = logistic_regression(agent_df, include_mobility=False)
    results_b = logistic_regression(agent_df, include_mobility=True)
    plot_side_by_side_odds_ratios_bars(results_a, results_b)

if __name__ == "__main__":
    main()