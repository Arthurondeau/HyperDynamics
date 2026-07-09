# Full implementation of the corrected and complete EDVW-based random walk prediction pipeline
# Includes strict connectivity-preserving Em sampling and Ef validity checks

from concurrent.futures import ProcessPoolExecutor
from src.utils.utils import (
    generate_connected_Em_Eo_split_from_H_list,
    random_walk_P_from_hyperedges,
    analyze_structural_distributions,
    plot_eigenvalue_evolution,
    analyze_transition_matrix_spectral_gap,
)
from src.utils.edvw_canon import build_maps, canonicalize_edge_list
from typing import List, Tuple, Optional
from omegaconf import OmegaConf
import pandas as pd
from src.utils.hypergraph_utils import plot_ws_clustering_across_splits
from scripts.generate_transition_matrix_pipeline import generate_P_steps
import os

def run_overview(
    H, 
    edge_role_mapping, 
    cfg,
    num_folds,
    ratio_split,
    seeds: Optional[List[int]] = None
    ):
    ### Generate Eo and Em splits for each trial ###
    splits = generate_connected_Em_Eo_split_from_H_list(H, num_folds=num_folds, ratio=ratio_split,seeds=seeds,cfg=cfg)


    experiment_type = cfg['experiments']['experiment_type']
    output_dir = cfg['experiments'][experiment_type]['output_dir'] #access it before sending to workers to avoid interpolation config problems
    dataset = cfg['networks']['network_name']

    all_results = []
    with ProcessPoolExecutor() as executor:
        futures = [
            executor.submit(
                single_trial_overview_splits, split,
                edge_role_mapping, cfg,
                trial=trial,
                output_dir= output_dir,        
            )
            for trial, split in enumerate(splits)
        ]
        for future in futures:
            try:
                result = future.result() 
                all_results.append(result)
            except Exception as e:
                print(f"Process failed with error: {e}")

    master_spectral_df = pd.concat(all_results)
    output_dir = os.path.join(output_dir, dataset)
    plot_eigenvalue_evolution(master_spectral_df, output_dir)

def single_trial_overview_splits(split_list, edge_role_mapping, cfg, trial, output_dir):
    """
    Runs prediction for a LIST of splits.
    Each split is a tuple (Eo, Em).
    """
    import os
    import xgi
    from collections import Counter

    # Setup experiment scoring parameters
    experiment_type = cfg['experiments']['experiment_type']
    dataset_name = cfg['networks']['dataset_name']
    trial_spectral_data = []

    ##PLOT CLUSTERING COEFFICIENT ACROSS SPLITS 
    plot_ws_clustering_across_splits(split_list,output_path=os.path.join(output_dir,dataset_name))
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
        if any(len(e) == 1 for e in all_edges):
            raise ValueError("Eo_raw contains singleton hyperedges. This is not allowed.")
        
        ### Build the edge map and node map #### 
        Eo = canonicalize_edge_list(Eo)    
        edge_map, node_map = build_maps(Eo)
        Em = canonicalize_edge_list(Em)


        print("Generating Random Walk Matrices R and W")
        _ , R, W  = random_walk_P_from_hyperedges(Eo, edge_role_mapping, node_map, edge_map, cfg)

        
        print("Computing  Hypergraph Features")

        Heo = xgi.Hypergraph()
        Heo.add_edges_from(Eo)

        """
        print("Computing Spectral Metrics")
        spectral_results = analyze_transition_matrix_spectral_gap(
        R, W, trial, split_idx,
        node_map=node_map,
        cfg=cfg,
        check_func=generate_P_steps 
        )
        trial_spectral_data.append(spectral_results)
        """
        print("Computing Topological Metrics")
        results_analysis = analyze_structural_distributions(Heo=Heo, W=W, Em_list=Em, alpha=cfg['experiments'][experiment_type]['params']['alpha'], 
                                            node_map=node_map,
                                             MAX_COMBOS_PER_EM=cfg['experiments'][experiment_type]['params']['MAX_COMBOS_PER_EM'],trial=trial,split_idx=split_idx)

        # Save directly to CSV
        # Create a specific path for this split
        split_save_path = os.path.join(output_dir, dataset_name, f"trial_00{trial}", f"split_{split_idx}")
        
        os.makedirs(split_save_path, exist_ok=True)
        
        csv_filename = os.path.join(split_save_path, "structural_evolution_metrics.csv")
        results_analysis.to_csv(csv_filename, index=False)
        
        print(f"Saved: {csv_filename}")
        """
        # Save spectral results
        spectral_csv = os.path.join(split_save_path, "transition_spectral_metrics.csv")
        spectral_results.to_csv(spectral_csv, index=False)
        
        print(f"Saved: {spectral_csv}")
        """
    # Return the concatenated spectral results for this trial
    return pd.concat(trial_spectral_data, ignore_index=True)
