# Full implementation of the corrected and complete EDVW-based random walk prediction pipeline
# Includes strict connectivity-preserving Em sampling and Ef validity checks

from concurrent.futures import ProcessPoolExecutor
from src.utils.utils import (
    generate_connected_Em_Eo_split_from_H_list,
    random_walk_P_from_hyperedges,
    analyze_structural_distributions,
    plot_eigenvalue_evolution,
    analyze_transition_matrix_spectral_lag_time,
    plot_slowest_implied_timescale,
)
from src.utils.MSM import (
    generate_analytical_ck_plot,
    analyze_markov_model_lag_time,
    full_markovian_validation_pipeline,
    spectral_comparison,
    plot_eigenvalue_spectrum,
)
from src.utils.edvw_canon import build_maps, canonicalize_edge_list
from src.utils.NMC_utils import generate_P_steps_fast, generate_trajectories_fast, generate_P_steps_fast_window
from typing import List, Tuple, Optional
from omegaconf import OmegaConf
import pandas as pd
from src.utils.hypergraph_utils import plot_ws_clustering_across_splits
from scripts.generate_transition_matrix_pipeline import generate_P_steps
from pathlib import Path

def run_MSM(
    H, 
    edge_role_mapping, 
    cfg,
    num_folds,
    ratio_split,
    walk_type: str,
    experiment_type: str, 
    seeds: Optional[List[int]] = None
    ):
    ### Generate Eo and Em splits for each trial ###
    splits = generate_connected_Em_Eo_split_from_H_list(H, num_folds=num_folds, ratio=ratio_split,seeds=seeds,cfg=cfg)


    experiment_type = cfg['experiments']['experiment_type']
    output_path = cfg['experiments'][experiment_type]['output_path'] #access it before sending to workers to avoid interpolation config problems
    dataset = cfg['networks']['network_name']



    ### PARAMETERS

    K = cfg.experiments[experiment_type]['params']['walk_length']
    N_walks = cfg.experiments[experiment_type]['params']['N_walks']
    lagtime = cfg.experiments[experiment_type]['params']['lagtime']
    max_n = cfg.experiments[experiment_type]['params']['max_n']
    save_path = cfg.experiments[experiment_type]['output_path']



    all_results = []
    with ProcessPoolExecutor() as executor:
        futures = [
            executor.submit(
                single_trial_MSM_splits, split,
                edge_role_mapping, cfg,
                trial=trial,
                output_path=output_path,
                walk_type=walk_type,
                experiment_type = experiment_type,
                K = K,
                N_walks = N_walks,
                lagtime = lagtime,
                max_n=max_n,
                save_path = save_path,
            )
            for trial, split in enumerate(splits)
        ]
        for future in futures:
            try:
                result = future.result() 
                all_results.append(result)
            except Exception as e:
                print(f"Process failed with error: {e}")

    """
    master_spectral_df = pd.concat(all_results)
    # create output directory if it doesn't exist
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    #master_spectral_df.to_csv(output_path,index=False)
    master_spectral_df.to_pickle(f"{output_dir}/MSM_lagtime_analysis.pkl")
    """


def single_trial_MSM_splits(split_list, edge_role_mapping, cfg, trial,output_path, walk_type, experiment_type, K, N_walks, lagtime, max_n, save_path):
    """
    Run a standard Markov Models pipeline to identify the lag times for a list of 
    Non-Markovian processes on hypergraph configuration
    """
    import os
    import xgi
    from collections import Counter

    # Setup experiment scoring parameters
    trial_spectral_data = []
    output_dir = Path(output_path).parent

    for split_idx, split in enumerate(split_list):
        if split_idx == 20:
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



            ## GENERATE NON MARKOVIAN TRAJECTORIES 
            raw_traj = generate_trajectories_fast(W=W, R=R, N_walks=N_walks, K=K, node_map=node_map, cfg=cfg, walk_type=walk_type)    


            ## RUN MARKOVIAN VALIDATION PIPELINE 


            is_markovian, lagtime, PNMC_steps = full_markovian_validation_pipeline(raw_traj=raw_traj,N=len(node_map),K_max=K,max_n=max_n,save_path=save_path, cfg=cfg, chosen_tau=lagtime, split=split_idx, node_map=node_map, W=W, R=R)




            spectral_results = spectral_comparison(
            R, W, K, PNMC_steps, lagtime,
            trial,split_idx
            )

            """
            analyze_markov_model_lag_time(
            R, W, trial, split_idx,
            node_map=node_map,
            walk_type = walk_type,
            cfg=cfg,
            check_func=generate_trajectories_fast
            )
            trial_spectral_data.append(spectral_results)
            """

            """
            print("Computing CK Test")
            generate_analytical_ck_plot(W,R,trial, split_idx, node_map,walk_type='L',cfg=cfg, check_func=generate_P_steps_fast_window, save_path="/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/CK_test.png")

            print("Computing Spectral Metrics")
            spectral_results = analyze_transition_matrix_spectral_lag_time(
            R, W, trial, split_idx,
            node_map=node_map,
            walk_type = walk_type,
            cfg=cfg,
            check_func=generate_P_steps_fast_window
            )
            trial_spectral_data.append(spectral_results)
            
            plot_slowest_implied_timescale(spectral_results, trial, split_idx, save_dir=output_dir)
            """
        # Return the concatenated spectral results for this trial
    return pd.concat(trial_spectral_data, ignore_index=True)
