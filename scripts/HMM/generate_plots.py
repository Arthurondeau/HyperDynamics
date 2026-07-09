from src.utils.statsbomb.plot_utils import collect_config_results, plot_test_metric_across_configs
import pandas as pd
import matplotlib.pyplot as plt

if __name__ == "__main__":
    root = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM"
 
    config_ids   = [36,38,39,40,41,42]
    #config_ids = [36,35,34,27,37]
    param_name   = "Hyperedge Overlap"
    param_values = [1,0,2,5,4,3]
    #param_values = [6,10,4,3,2]
    seed         = 66
    #seed = 65
 
    df = collect_config_results(
        experiments_root=root,
        config_ids=config_ids,
        param_name=param_name,
        param_values=param_values,
        seed=seed,
    )
    print(df[["config_id", param_name, "K", "Mean_Diff", "Std_Diff"]])
 
    plot_test_metric_across_configs(
        df,
        param_name=param_name,
        metric_col="Mean_Diff",
        std_col="Std_Diff",
        n_folds=10,
        log_x=False,
        categorical_x=True,
        title=f"",
        save_path=f"/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/plots/overlap_sweep/lambda_vs_{param_name}.png",
        csv_path=f"/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/plots/overlap_sweep/lambda_vs_{param_name}.csv",

    )



"""
# 1. Load and combine the datasets
try:
    df1 = pd.read_csv('/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_config39_test_HMM_K_sweep_homogeneous/NMC/66/report_statistics.csv')
    df2 = pd.read_csv('/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_config39_test_HMM_K_sweep_homogeneous_1_19/NMC/66/report_statistics.csv')
except FileNotFoundError:
    print("Ensure the CSV files are in the exact same directory as this script.")
    exit()

# Concatenate and ensure data is sorted by K
df = pd.concat([df1, df2]).sort_values(by='K').reset_index(drop=True)

# 2. Set up the plotting environment
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Model Selection Metrics vs. Number of States (K)', fontsize=14, fontweight='bold')

# --- Subplot 1: Cross-Validated Log-Likelihood ---
ax1.errorbar(df['K'], df['Mean_LL_HMM'], yerr=df['Std_LL_HMM'], 
             label='HMM', marker='o', capsize=4, color='blue')
ax1.errorbar(df['K'], df['Mean_LL_SB'], yerr=df['Std_LL_SB'], 
             label='SB', marker='s', capsize=4, color='red', linestyle='--')

ax1.set_title('Cross-Validated Log-Likelihood')
ax1.set_xlabel('Number of States (K)')
ax1.set_ylabel('Mean Log-Likelihood')
ax1.set_xticks(df['K'])
ax1.grid(True, linestyle=':', alpha=0.7)
ax1.legend()

# --- Subplot 2: Bayesian Information Criterion (BIC) ---
ax2.errorbar(df['K'], df['Mean_BIC_HMM'], yerr=df['Std_BIC_HMM'], 
             label='HMM', marker='o', capsize=4, color='blue')
ax2.errorbar(df['K'], df['Mean_BIC_SB'], yerr=df['Std_BIC_SB'], 
             label='SB', marker='s', capsize=4, color='red', linestyle='--')

ax2.set_title('Bayesian Information Criterion (BIC)')
ax2.set_xlabel('Number of States (K)')
ax2.set_ylabel('Mean BIC')
ax2.set_xticks(df['K'])
ax2.grid(True, linestyle=':', alpha=0.7)
ax2.legend()

# 3. Finalize and display
plt.tight_layout()
plt.subplots_adjust(top=0.9)
plt.savefig('/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_config39_test_HMM_K_sweep_homogeneous/NMC/66/complete_report_figure.png', dpi=300)
plt.show()
"""