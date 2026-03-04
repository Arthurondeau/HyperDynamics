import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set a nice style for the plot
sns.set_theme(style="whitegrid")

datasets = [
    "synthetic_heterogeneous_watts_strogatz_hypergraph_config24_lratio_0.6",
    "synthetic_heterogeneous_watts_strogatz_hypergraph_config24_lratio_3.6",
    "synthetic_heterogeneous_watts_strogatz_hypergraph_config24_lratio_5.6",
    #"synthetic_heterogeneous_watts_strogatz_hypergraph_config24_l1",
    #"synthetic_heterogeneous_watts_strogatz_hypergraph_config24_l2",
    "synthetic_heterogeneous_watts_strogatz_hypergraph_config24_l3",
    "synthetic_heterogeneous_watts_strogatz_hypergraph_config24_l4",
    "synthetic_heterogeneous_watts_strogatz_hypergraph_config24"
]

plt.figure(figsize=(12, 7))

# Base path to avoid repetition and errors
base_path = "/Users/arthurrondeau/Documents/Academic/Workspace/PhD Research/Hyper-Dynamics/experiments/hypergraph_overview"

for dataset in datasets:
    # 1. Construct the path correctly using f-string
    file_path = f"{base_path}/{dataset}/trial_000/split_19/structural_evolution_metrics.csv"
    
    # 2. Check if file exists to prevent crashing
    if not os.path.exists(file_path):
        print(f"CRITICAL: File not found for {dataset}")
        continue
        
    try:
        df = pd.read_csv(file_path)
        
        # 3. Clean the label for the legend (remove the long prefix)
        clean_label = dataset.replace("synthetic_heterogeneous_watts_strogatz_hypergraph_config24", "")
        clean_label = clean_label.strip("_") if clean_label else "Baseline"
        
        # 4. Plot using KDE (smoother and easier to compare than histograms)
        # If you strictly want histograms, replace sns.kdeplot with:
        # plt.hist(df['jaccard_mean'], alpha=0.3, bins=30, label=clean_label, density=True)
        sns.kdeplot(df['jaccard_mean'], label=clean_label, fill=True, alpha=0.15)
        
    except Exception as e:
        print(f"Error processing {dataset}: {e}")

# Formatting
plt.title("Distribution of Jaccard Mean across Topologies", fontsize=16)
plt.xlabel("Jaccard Mean", fontsize=12)
plt.ylabel("Density", fontsize=12)
plt.legend(title="Configuration", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()