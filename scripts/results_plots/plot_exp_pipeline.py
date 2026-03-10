import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def process_msm_timescales_and_gaps(
    input_csv_path, 
    fig_path_gap,
    fig_path_specific,
    fig_path_split_vs_gap,  
    splits_map=None,
    converged_csv_out="converged_timescales.csv", 
    specific_splits_csv_out="specific_splits_timescales.csv",
    window_size=10, 
    cv_threshold=0.02
):
    """
    Computes MSM convergence for the hypergraph, calculates the strict relaxation time
    for the clique expansion, and generates three diagnostic plots including Gap vs Split Index.
    """
    print(f"Loading spectral data from {input_csv_path}...")
    #df = pd.read_csv(input_csv_path)
    # Load the pickle file (it preserves data types!)
    df = pd.read_pickle(input_csv_path.replace('.csv', '.pkl')) # adjust path as needed

    # --- 1. Extract Eigenvalues ---
    # No string parsing needed. The data is already arrays, so we just grab index [1].
    # We include a small safety check just in case a row is empty or NaN.
    df['prop_lambda_2'] = df['propagator_eigenvalues'].apply(
        lambda x: x[1] if isinstance(x, (list, np.ndarray)) and len(x) > 1 else np.nan
    )
    
    df['clique_lambda_2'] = df['clique_eigenvalues'].apply(
        lambda x: x[1] if isinstance(x, (list, np.ndarray)) and len(x) > 1 else np.nan
    )
    
    # --- 2. Compute Physical Timescales ---
    prop_valid = (df['prop_lambda_2'] > 0) & (df['prop_lambda_2'] < 1.0)
    df['t_2_hyper'] = np.nan
    df.loc[prop_valid, 't_2_hyper'] = -df.loc[prop_valid, 'lag_time'] / np.log(df.loc[prop_valid, 'prop_lambda_2'])
    
    clique_valid = (df['clique_lambda_2'] > 0) & (df['clique_lambda_2'] < 1.0)
    df['t_clique'] = np.nan
    df.loc[clique_valid, 't_clique'] = -1.0 / np.log(df.loc[clique_valid, 'clique_lambda_2'])
    
    # --- 3. Compute Convergence for Hypergraph ---
    print(f"Hunting for convergence plateaus (Window: {window_size} steps, Max Var: {cv_threshold*100}%)...")
    results = []
    
    for (trial, split_idx), group in df.groupby(['trial', 'split_idx']):
        group = group.sort_values('lag_time')
        t2_vals = group['t_2_hyper'].values
        print(f"Processing Trial {trial} | Split {split_idx} | T2_hyper Times: t2_vals={t2_vals}")
        lag_times = group['lag_time'].values
        
        t_clique_val = group['t_clique'].dropna().iloc[0] if not group['t_clique'].dropna().empty else np.nan
        
        converged_tau = np.nan
        converged_t2 = np.nan
        
        for i in range(len(t2_vals) - window_size + 1):
            window_t2 = t2_vals[i:i+window_size]
            window_tau = lag_times[i:i+window_size]
            

                
            max_t2 = np.max(window_t2)
            min_t2 = np.min(window_t2)
            mean_t2 = np.mean(window_t2)
            if (max_t2 - min_t2) < cv_threshold:
                converged_tau = window_tau[0]
                converged_t2 = mean_t2
                break
                
        results.append({
            'trial': trial,
            'split_idx': split_idx,
            'converged_lag_time': converged_tau,
            't_2_hyper': converged_t2,
            't_clique': t_clique_val
        })
        
    res_df = pd.DataFrame(results)
    
    # --- 4. Calculate Gap and Save ---
    res_df['gap_hyper_vs_clique'] = res_df['t_2_hyper'] - res_df['t_clique']
    res_df.to_csv(converged_csv_out, index=False)
    print(f"--> [SUCCESS] Saved converged timescales with gaps to: {converged_csv_out}")
    
    # --- 5. Plot 1: Gap vs Clique Relaxation Time ---
    plt.figure(figsize=(8, 6))
    plt.scatter(res_df['t_clique'], res_df['gap_hyper_vs_clique'], c='red', alpha=0.7, edgecolors='k')
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    
    plt.xlabel('Clique Relaxation Time ($t_{clique}$)')
    plt.ylabel('Kinetic Gap ($t_{hyper} - t_{clique}$)')
    plt.title('Hypergraph Convergence vs. Clique Relaxation Gap')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(fig_path_gap) or '.', exist_ok=True)
    plt.savefig(fig_path_gap, dpi=300)
    plt.close()
    print(f"--> [SUCCESS] Saved Gap Figure to: {fig_path_gap}")

# --- 6. Plot 2: Extract and Plot Specific Splits ---
    if splits_map is not None :
        split_ids = list(splits_map.keys())
        specific_df = df[df['split_idx'].isin(split_ids)].copy()
        
        specific_df['split_label'] = specific_df['split_idx'].map(splits_map)
        
        # Save specific data
        out_cols = ['trial', 'split_idx', 'split_label', 'lag_time', 'prop_lambda_2', 't_2_hyper', 'clique_lambda_2', 't_clique']
        specific_df = specific_df[out_cols]
        specific_df.to_csv(specific_splits_csv_out, index=False)
        print(f"--> [SUCCESS] Saved specific splits full curves to: {specific_splits_csv_out}")
        
        # Initialize professional plot
        plt.figure(figsize=(10, 6))
        ax = plt.gca()
        
        # High-contrast, professional academic color palette (No greens/oranges)
        # Deep Navy, Crimson Red, Dark Slate Purple, Black, Steel Blue
        prof_colors = ['#08306b', '#990000', '#3f007d', '#000000', '#045a8d']
        
        for i, (split_idx, label) in enumerate(splits_map.items()):
            subset = specific_df[specific_df['split_idx'] == split_idx].sort_values('lag_time')
            if not subset.empty:
                color = prof_colors[i % len(prof_colors)]
                # Notice we ONLY use 'label' here, completely hiding the split_idx
                plt.plot(subset['lag_time'], subset['t_2_hyper'], 
                         marker='o', markersize=5, linewidth=2, 
                         color=color, label=label)
        
        # Explicitly plot the lagtime = lagtime curve (resolution limit)
        max_lag = specific_df['lag_time'].max()
        if pd.notna(max_lag):
            x_vals = np.linspace(0, max_lag, 200)
            plt.plot(x_vals, x_vals, color='black', linestyle='--', linewidth=1.5, label=r'Limit: $\tau = t_{hyper}$')
            plt.fill_between(x_vals, 0, x_vals, color='#cccccc', alpha=0.3)
            
        # Professional Typography and Labels
        plt.xlabel('Lag Time ($\\tau$)', fontsize=12, fontweight='bold')
        plt.ylabel('Implied Timescale ($t_{hyper}$)', fontsize=12, fontweight='bold')
        plt.title('Implied Timescales for Selected Structural Regions', fontsize=14)
        
        # Log scale and clean grid
        plt.yscale('log')
        plt.grid(True, which="major", ls="-", alpha=0.4, color='grey')
        plt.grid(True, which="minor", ls=":", alpha=0.2, color='grey')
        
        # Remove top and right spines for a clean, modern aesthetic
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Crisp legend formatting, pushed outside the plot bounds
        plt.legend(frameon=True, edgecolor='black', fancybox=False, 
                   loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=11)
        
        plt.tight_layout()
        
        os.makedirs(os.path.dirname(fig_path_specific) or '.', exist_ok=True)
        # bbox_inches='tight' ensures the legend isn't cut off when saving
        plt.savefig(fig_path_specific, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"--> [SUCCESS] Saved Specific Splits Figure to: {fig_path_specific}")

    # --- 7. Plot 3: Gap vs Split Index (With Explicit Failure Regions) ---
    plt.figure(figsize=(14, 6)) # Slightly wider to accommodate a legend
    
    # Separate the valid models from the failed models
    valid_mask = res_df['gap_hyper_vs_clique'].notna()
    failed_splits = res_df.loc[~valid_mask, 'split_idx']
    
    # 1. Plot the valid kinetic gaps
    plt.bar(
        res_df.loc[valid_mask, 'split_idx'], 
        res_df.loc[valid_mask, 'gap_hyper_vs_clique'], 
        color='indigo', 
        alpha=0.8, 
        edgecolor='black',
        label='Kinetic Gap ($t_{hyper} - t_{clique}$)'
    )
    
    # 2. Explicitly hatch the regions where the model failed
    added_hatch_label = False
    for split in failed_splits:
        # Draw a vertical hatched rectangle centered on the failed split index
        plt.axvspan(
            split - 0.45, split + 0.45, 
            color='darkgrey', 
            alpha=0.4, 
            hatch='////', 
            edgecolor='red', # Adds a subtle red warning tint to the hatch
            label='Markovianity Does Not Hold' if not added_hatch_label else ""
        )
        added_hatch_label = True # Ensure the legend only gets one entry
    
    # Draw a strict baseline
    plt.axhline(0, color='black', linestyle='-', linewidth=1.5)
    
    plt.xlabel('Split Index')
    plt.ylabel('Kinetic Gap ($t_{hyper} - t_{clique}$)')
    plt.title('Kinetic Gap Across Structural Splits (Highlighting Model Failures)')
    
    # Clean up the grid and legend
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)
    
    # Place the legend outside the plot area so it doesn't cover your bars
    plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(fig_path_split_vs_gap) or '.', exist_ok=True)
    plt.savefig(fig_path_split_vs_gap, dpi=300)
    plt.close()
    print(f"--> [SUCCESS] Saved Gap vs Split Index Figure to: {fig_path_split_vs_gap}")