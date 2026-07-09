import numpy as np
from src.utils.utils import (
    generate_connected_Em_Eo_split_from_H_list,
    random_walk_P_from_hyperedges,
    compute_EDVW_Hyper_P,
    compute_clique_P,
    )
from src.utils.MC_utils import compute_stationary_distribution, min_steps_to_convergence
import xgi 
from typing import List, Optional
from src.utils.edvw_canon import build_maps, canonicalize_edge_list
from collections import Counter
from tqdm import tqdm
import traceback
import  os
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pandas as pd

def inspect_cut_off(H, 
    edge_role_mapping, 
    cfg,
    num_folds,
    ratio_split,
    seeds: Optional[List[int]] = None
    ):
    """
    Determine the minimal number of steps for the random walk on hypergraph and graph to converge toward the stationnary distribution.

    Args:
        H (xgi.Hypergraph): The hypergraph to check.
        edge_role_mapping (dict): Mapping of hyperedges to their roles.
        edge_ID_mapping (dict): Mapping of hyperedges to their IDs.
        cfg (DictConfig): Configuration object containing parameters.
        alpha_value (float): Parameter for generating negative samples.

    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    splits = generate_connected_Em_Eo_split_from_H_list(H, num_folds=num_folds, ratio=ratio_split,seeds=seeds,cfg=cfg)
    
    # RESET per-bin trials
    min_steps_list = []
    size_range = None

    experiment_type = cfg['experiments']['experiment_type']
    output_dir = cfg['experiments'][experiment_type]['output_dir'] #access it before sending to workers to avoid interpolation config problems

    with ProcessPoolExecutor() as executor:
        futures = [
            executor.submit(
                single_trial_cut_off_splits, split,
                edge_role_mapping, cfg,
                size_range,           
                trial=trial,
                output_dir=output_dir,           
            )
            for trial, split in enumerate(splits)
        ]
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as e:
                print(f"[WARN] A trial failed: {e}")
                tqdm.write("".join(traceback.format_exc()))
                continue
            if result is not None:
                min_steps_list.append(result)




def single_trial_cut_off_splits(split_list, edge_role_mapping, cfg, size_range, trial, output_dir):
    dataset_name = cfg['networks']['dataset_name']
    experiment_type = cfg.experiments.experiment_type
    save_dir = os.path.join(output_dir, f'trial_00{trial}')
    os.makedirs(save_dir, exist_ok=True)

    # Dictionaries to store d(t) per split 
    dt_history_hyper = {}
    dt_history_clique = {}
    
    # Dictionaries to store absolute convergence time per split 
    ct_history_hyper = {}
    ct_history_clique = { }

    max_t = cfg['experiments'][experiment_type]['params'].get('max_mixing_steps', 50)
    tol = cfg['experiments'][experiment_type]['params'].get('tol', 1e-9)

    for split_idx, split in enumerate(split_list):
        print(f"\n=== Processing Trial {trial} | Split {split_idx} ===")
        Eo, Em = split

        ##### Sanity checks ##### 
        Heo = xgi.Hypergraph()
        Heo.add_edges_from(Eo)

        ## Check connectivity of Eo
        components = list(xgi.connected_components(Heo))
        if len(components) > 1:
            raise ValueError(
                f"Hypergraph Eo is not connected. Number of components: {len(components)}"
            )
        ## Check connectivity of nodes in Em
        Hem = xgi.Hypergraph()
        Hem.add_edges_from(Em)
        components_Em = list(xgi.connected_components(Hem))
        print(f"Number of components in Hem: {len(components_Em)}")

        ## Check for duplicate edges in Eo
        all_edges = [list(Heo.edges.members(e)) for e in Heo.edges]
        duplicates = [item for item, count in Counter(map(frozenset, all_edges)).items() if count > 1]
        if duplicates:
            raise ValueError(
                f"Hypergraph Eo contains duplicate hyperedges: {duplicates}. "
                "This is not allowed."
            )
        ## Check that non edge is empty
        if any(len(e) == 0 for e in all_edges):
            raise ValueError("Eo_raw contains empty hyperedges. This is not allowed.")
        
        Eo = canonicalize_edge_list(Eo)    
        edge_map, node_map = build_maps(Eo)
        
        # Compute Transition Matrices
        _, R, W  = random_walk_P_from_hyperedges(Eo, edge_role_mapping, node_map, edge_map, cfg)
        P_hyper = compute_EDVW_Hyper_P(R, W)
        P_clique = compute_clique_P(R, W)

        # 1. Compute Stationary Distribution pi for both
        pi_hyper, _ = compute_stationary_distribution(P_hyper, tol=tol)
        pi_clique, _ = compute_stationary_distribution(P_clique, tol=tol)
        
        # 2. Compute d(t) over time
        print(f"Tracking d(t) for Split {split_idx} (Hyper vs Clique)...")
        dt_values_hyper = []
        dt_values_clique = []
        
        # Initial P^0 is Identity
        P_t_hyper = np.eye(P_hyper.shape[0])
        P_t_clique = np.eye(P_clique.shape[0])
        
        for t in range(max_t):
            # --- Hyper ---
            tv_dist_hyper = 0.5 * np.sum(np.abs(P_t_hyper - pi_hyper), axis=1)
            d_t_hyper = np.max(tv_dist_hyper)
            dt_values_hyper.append(d_t_hyper)

            # --- Clique ---
            tv_dist_clique = 0.5 * np.sum(np.abs(P_t_clique - pi_clique), axis=1)
            d_t_clique = np.max(tv_dist_clique)
            dt_values_clique.append(d_t_clique)
            
            # Step forward
            P_t_hyper = P_t_hyper @ P_hyper
            P_t_clique = P_t_clique @ P_clique
            
            # Optimization: break if BOTH are mixed
            if d_t_hyper < 1e-10 and d_t_clique < 1e-10:
                remaining = max_t - len(dt_values_hyper)
                dt_values_hyper.extend([0.0] * remaining)
                dt_values_clique.extend([0.0] * remaining)
                break
        
        # Safety pad
        if len(dt_values_hyper) < max_t:
            remaining = max_t - len(dt_values_hyper)
            dt_values_hyper.extend([0.0] * remaining)
            dt_values_clique.extend([0.0] * remaining)
        
        dt_history_hyper[split_idx] = dt_values_hyper
        dt_history_clique[split_idx] = dt_values_clique

        ## Add absolute convergence time 
        
        # Check Convergence of the Markov Chain
        print('Checking convergence for EDVW Clique MC')
        MC_Clique_min_step = min_steps_to_convergence(P_hyper, pi_hyper, tolerance=cfg['experiments'][experiment_type]['params']['tol'])
        print('Checking convergence for EDVW Hypergraph MC')
        MC_Hyper_min_step = min_steps_to_convergence(P_clique, pi_clique, tolerance=cfg['experiments'][experiment_type]['params']['tol'])


        ct_history_hyper[split_idx] = MC_Hyper_min_step
        ct_history_clique[split_idx] = MC_Clique_min_step

    # Plot the full history curves (Hyper=Solid, Clique=Dashed)
    plt.figure(figsize=(12, 7))
    colors = cm.viridis(np.linspace(0, 1, len(dt_history_hyper)))

    for i, split_idx in enumerate(dt_history_hyper.keys()):
        plt.plot(range(max_t), dt_history_hyper[split_idx], 
                 color=colors[i], alpha=0.8, lw=1.5, linestyle='-')
        plt.plot(range(max_t), dt_history_clique[split_idx], 
                 color=colors[i], alpha=0.8, lw=1.5, linestyle='--')

    sm = plt.cm.ScalarMappable(cmap=cm.viridis, norm=plt.Normalize(vmin=0, vmax=len(dt_history_hyper)-1))
    sm.set_array([])
    cbar = plt.colorbar(sm, pad=0.02)
    cbar.set_label('Split Index', rotation=270, labelpad=15)

    plt.axhline(y=0.25, color='red', linestyle=':', alpha=0.6, label='Threshold (1/4)')
    plt.yscale('log')
    plt.xlabel('Time Step (t)')
    plt.ylabel('d(t)')
    plt.title(f'Mixing Convergence - Trial {trial}\n(Solid=Hyper, Dashed=Clique)')
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'mixing_convergence_trial_{trial}_comparison.png'), dpi=300)
    plt.show()

    # Call the updated summary plotter
    plot_tmix_over_splits(dt_history_hyper, dt_history_clique, ct_history_hyper, ct_history_clique, trial, save_dir, threshold=0.25)
    
    return dt_history_hyper, dt_history_clique


def plot_tmix_over_splits(dt_history_hyper, dt_history_clique, ct_history_hyper, ct_history_clique, trial, save_dir, threshold=0.25):
    """
    Plots t_mix (time to reach threshold) for each split, comparing Hyper vs Clique.
    """
    splits = []
    tmix_hyper_vals = []
    tmix_clique_vals = []
    time_cv_hyper_vals = []
    time_cv_clique_vals = []

    # Assuming keys are the same for both
    for split_idx in dt_history_hyper.keys():
        # Get d(t) arrays
        vals_hyper = dt_history_hyper[split_idx]
        vals_clique = dt_history_clique[split_idx]
        
        cv_vals_hyper = ct_history_hyper[split_idx]
        cv_vals_clique = ct_history_clique[split_idx]

        # Find first t where d(t) < threshold
        tmix_h = next((t for t, val in enumerate(vals_hyper) if val < threshold), len(vals_hyper))
        tmix_c = next((t for t, val in enumerate(vals_clique) if val < threshold), len(vals_clique))
        
        splits.append(split_idx)
        tmix_hyper_vals.append(tmix_h)
        tmix_clique_vals.append(tmix_c)
        time_cv_hyper_vals.append(cv_vals_hyper)
        time_cv_clique_vals.append(cv_vals_clique)

    plt.figure(figsize=(10, 6))
    
    # Plot Hyper
    plt.plot(splits, tmix_hyper_vals, 'bo-', label='EDVW Hyper', alpha=0.8)
    
    # Plot Clique
    plt.plot(splits, tmix_clique_vals, 'rs--', label='EDVW Clique', alpha=0.8)
    
    plt.title(f"Mixing Time $t_{{mix}}$ per Split (Threshold={threshold}) - Trial {trial}")
    plt.xlabel("Split Index (Increasing Hyperedge Order)")
    plt.ylabel("Mixing Time ($t$ steps)")
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()

    # Optional: Calculate Trendlines if more than 1 point
    if len(splits) > 1:
        # Hyper Trend
        z_h = np.polyfit(splits, tmix_hyper_vals, 1)
        p_h = np.poly1d(z_h)
        plt.plot(splits, p_h(splits), "b:", alpha=0.5)
        
        # Clique Trend
        z_c = np.polyfit(splits, tmix_clique_vals, 1)
        p_c = np.poly1d(z_c)
        plt.plot(splits, p_c(splits), "r:", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'tmix_scaling_trial_{trial}.png'))
    plt.show()

    ## Saving values to CSV
    df_tmix = pd.DataFrame({
        'split_idx': splits,
        'tmix_hyper': tmix_hyper_vals,
        'tmix_clique': tmix_clique_vals,
        'time_cv_hyper': time_cv_hyper_vals,
        'time_cv_clique': time_cv_clique_vals,
    })
    df_tmix.to_csv(os.path.join(save_dir, f'tmix_scaling_trial_{trial}.csv'), index=False)
    print(f"Saved t_mix comparison data to {save_dir}")


def single_trial_cut_off_splits_old(split_list, edge_role_mapping, cfg, size_range, trial):
    dataset_name = cfg['networks']['dataset_name']
    experiment_type = cfg.experiments.experiment_type
    save_dir = os.path.join(cfg['experiments'][experiment_type]['output_dir'], f'trial_00{trial}')
    os.makedirs(save_dir, exist_ok=True)

    # Dictionary to store d(t) arrays for plotting
    dt_history_all_splits = {}
    max_t = cfg['experiments'][experiment_type]['params'].get('max_mixing_steps', 50)

    for split_idx, split in enumerate(split_list):
        print(f"\n=== Processing Trial {trial} | Split {split_idx} ===")
        Eo, Em = split

        ##### Sanity checks ##### 
        Heo = xgi.Hypergraph()
        Heo.add_edges_from(Eo)

        ## Check connectivity of Eo
        components = list(xgi.connected_components(Heo))
        if len(components) > 1:
            raise ValueError(
                f"Hypergraph Eo is not connected. Number of components: {len(components)}"
            )
        ## Check connectivity of nodes in Em
        Hem = xgi.Hypergraph()
        Hem.add_edges_from(Em)
        components_Em = list(xgi.connected_components(Hem))
        print(f"Number of components in Hem: {len(components_Em)}")

        ## Check for duplicate edges in Eo
        all_edges = [list(Heo.edges.members(e)) for e in Heo.edges]
        duplicates = [item for item, count in Counter(map(frozenset, all_edges)).items() if count > 1]
        if duplicates:
            raise ValueError(
                f"Hypergraph Eo contains duplicate hyperedges: {duplicates}. "
                "This is not allowed."
            )
        ## Check that non edge is empty
        if any(len(e) == 0 for e in all_edges):
            raise ValueError("Eo_raw contains empty hyperedges. This is not allowed.")
        
        
        Eo = canonicalize_edge_list(Eo)    
        edge_map, node_map = build_maps(Eo)
        
        _ , R, W  = random_walk_P_from_hyperedges(Eo, edge_role_mapping, node_map, edge_map, cfg)
        P_hyper = compute_EDVW_Hyper_P(R, W)
        P_EDVW_clique = compute_clique_P(R,W)

        # 1. Compute Stationary Distribution pi
        pi_hyper, _ = compute_stationary_distribution(P_hyper, tol=cfg['experiments'][experiment_type]['params']['tol'])
        
        # 2. Compute d(t) over time
        print(f"Tracking d(t) for Split {split_idx}...")
        dt_values = []
        
        # Initial P^0 is Identity
        P_t = np.eye(P_hyper.shape[0])
        
        for t in range(max_t):
            # Compute TV distance for each starting node x
            # ||P^t(x, .) - pi||_TV = 0.5 * sum|P^t[x, :] - pi|
            tv_distances = 0.5 * np.sum(np.abs(P_t - pi_hyper), axis=1)
            d_t = np.max(tv_distances)
            dt_values.append(d_t)
            
            # Step forward: P^(t+1) = P^t * P
            P_t = P_t @ P_hyper
            
            # Optimization: break if we are perfectly mixed
            if d_t < 1e-10:
                # Pad remaining steps with 0 for consistent array lengths if plotting
                dt_values.extend([0.0] * (max_t - len(dt_values)))
                break
        
        dt_history_all_splits[split_idx] = dt_values

    plt.figure(figsize=(12, 7))

    # 1. Create a colormap
    colors = cm.viridis(np.linspace(0, 1, len(dt_history_all_splits)))

    # 2. Plot each line with a specific color from the gradient
    for i, (split_idx, dt_vals) in enumerate(dt_history_all_splits.items()):
        plt.plot(range(max_t), dt_vals, color=colors[i], alpha=0.8, lw=1.5)

    # 3. Add a colorbar to indicate which color corresponds to which Split
    sm = plt.cm.ScalarMappable(cmap=cm.viridis, norm=plt.Normalize(vmin=0, vmax=len(dt_history_all_splits)-1))
    sm.set_array([])
    cbar = plt.colorbar(sm, pad=0.02)
    cbar.set_label('Split Index (Increasing Upper Order)', rotation=270, labelpad=15)

    # 4. Standard formatting
    plt.axhline(y=0.25, color='red', linestyle='--', alpha=0.6, label='Mixing Threshold (1/4)')
    plt.yscale('log')
    plt.xlabel('Time Step (t)', fontsize=12)
    plt.ylabel('Distance to Stationary d(t)', fontsize=12)
    plt.title(f'Mixing Convergence d(t) - Trial {trial}\nDataset: {dataset_name}', fontsize=14)
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.legend(loc='upper right')

    plt.tight_layout()
    plot_path = os.path.join(save_dir, f'mixing_convergence_trial_{trial}_colored.png')
    plt.savefig(plot_path, dpi=300)
    plt.show()
    print(f"Saved mixing plot to {plot_path}")

    # 


    plot_tmix_over_splits(dt_history_all_splits, trial, save_dir, threshold=0.25)
    
    return dt_history_all_splits

def plot_tmix_over_splits_old(dt_history_all_splits, trial, save_dir, threshold=0.25):
    """
    Plots t_mix (time to reach threshold) for each split.
    """
    splits = []
    tmix_values = []

    for split_idx, dt_vals in dt_history_all_splits.items():
        # Find the first index where d(t) drops below the threshold
        # We use next() with a default of max_t if it never mixes
        tmix = next((t for t, val in enumerate(dt_vals) if val < threshold), len(dt_vals))
        
        splits.append(split_idx)
        tmix_values.append(tmix)

    plt.figure(figsize=(10, 5))
    
    # Use a bar plot or a stem plot for discrete indices
    plt.stem(splits, tmix_values, basefmt=" ", markerfmt='bo', linefmt='b-')
    
    plt.title(f"Mixing Time $t_{{mix}}$ per Split (Threshold={threshold}) - Trial {trial}")
    plt.xlabel("Split Index (Increasing Hyperedge Order)")
    plt.ylabel("Mixing Time ($t$ steps)")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Adding a trendline to see the relationship
    if len(splits) > 1:
        z = np.polyfit(splits, tmix_values, 1)
        p = np.poly1d(z)
        plt.plot(splits, p(splits), "r--", alpha=0.8, label=f"Trend (slope={z[0]:.2f})")
        plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'tmix_scaling_trial_{trial}.png'))
    plt.show()

    ## saving values
    df_tmix_values = pd.DataFrame(tmix_values)
    df_tmix_values.to_csv(os.path.join(save_dir, f'tmix_scaling_trial_{trial}.csv'))
    print(f"Saved t_mix data to {save_dir}")
    return None