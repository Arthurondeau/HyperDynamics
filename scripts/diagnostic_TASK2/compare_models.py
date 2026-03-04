import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import combinations

def extract_model_name(dir_name):
    """
    Extracts model name assuming format '..._Kmax100_<model_name>'.
    Modified to search deeper in the path for the Kmax100 anchor.
    """
    parts = dir_name.split(os.sep)
    for part in parts:
        if "Kmax100_" in part:
            return part.split("Kmax100_")[1]
    return os.path.basename(os.path.normpath(dir_name))

def compare_models(directories, num_splits=50):
    models = {extract_model_name(d): d for d in directories}
    model_names = list(models.keys())
    
    # Storage: results[model][split] = {'mean_f1': float, 'hits': {edge_id: int}}
    results = {m: {} for m in model_names}
    
    # 1. Parse Data
    print(f"Processing {len(model_names)} models across {num_splits} splits...")
    for split in range(num_splits):
        for model, dir_path in models.items():
            filename = f"summary_run_0_split_{split}_2_inf.json"
            filepath = os.path.join(dir_path, filename)
            
            if not os.path.exists(filepath):
                continue
                
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            per_edge = data.get("per_edge", [])
            if not per_edge:
                continue
                
            f1_scores = [e["H_f1"] for e in per_edge]
            # Use string representation of edge list as unique key for 1:1 matching
            hits_map = {str(e["edge"]): e["H_hits"] for e in per_edge}
            
            results[model][split] = {
                'mean_f1': np.mean(f1_scores),
                'hits': hits_map
            }

    # 2. Setup Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(model_names)))

    # Plot 1: Absolute Performance (Mean H_f1 per Split)
    for i, model in enumerate(model_names):
        f1_trend = [results[model].get(s, {}).get('mean_f1', np.nan) for s in range(num_splits)]
        ax1.plot(range(num_splits), f1_trend, label=model, marker='.', color=colors[i], alpha=0.8)
    
    ax1.set_title('Absolute Performance: Mean $H_{f1}$ per Split', fontsize=12)
    ax1.set_xlabel('Split Index')
    ax1.set_ylabel('Mean F1 Score')
    ax1.legend(fontsize='small', loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.5)

    # Plot 2: Relative Performance (Win Rate per Split)
    # Win Rate = (Count of samples where H_hits_Mi > H_hits_Mj) / Total Samples in Split
    if len(model_names) >= 2:
        for m1, m2 in combinations(model_names, 2):
            win_rates_m2 = [] # P(H_hits[m2] > H_hits[m1])
            
            for s in range(num_splits):
                if s not in results[m1] or s not in results[m2]:
                    win_rates_m2.append(np.nan)
                    continue
                
                h1 = results[m1][s]['hits']
                h2 = results[m2][s]['hits']
                
                # Match samples exactly by edge ID
                common_edges = set(h1.keys()).intersection(set(h2.keys()))
                if not common_edges:
                    win_rates_m2.append(0)
                    continue
                
                # Calculate Wins: strictly higher
                m2_wins = sum(1 for eid in common_edges if h2[eid] > h1[eid])
                win_rates_m2.append(m2_wins / len(common_edges))
            
            ax2.plot(range(num_splits), win_rates_m2, label=f'Win Rate: {m2} > {m1}', marker='x')
        
        ax2.axhline(y=0.5, color='black', linestyle='--', alpha=0.3, label='0.5 Tie-line')
        ax2.set_title('Relative Performance: Pairwise Win Rate ($H_{hits}$)', fontsize=12)
        ax2.set_xlabel('Split Index')
        ax2.set_ylabel('Win Rate (Ratio of Samples)')
        ax2.set_ylim(-0.05, 1.05)
        ax2.legend(fontsize='small')
        ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig('model_comparison_results.png')
    print("Comparison complete. Plot saved as 'model_comparison_results.png'.")

# Your Paths
directories = [
     "/Users/arthurrondeau/Documents/Academic/Workspace/PhD Research/Hyper-Dynamics/results/TASK_2_Diagnostic/synthetic_heterogeneous_watts_strogatz_hypergraph_config34_Kmax100/no_hubs_removed/deterministic_beaming",
     "/Users/arthurrondeau/Documents/Academic/Workspace/PhD Research/Hyper-Dynamics/results/TASK_2_Diagnostic/synthetic_heterogeneous_watts_strogatz_hypergraph_config34_Kmax100_MC/no_hubs_removed/deterministic_beaming"
]

compare_models(directories)