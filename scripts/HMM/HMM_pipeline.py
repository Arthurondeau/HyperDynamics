# Full implementation of the corrected and complete EDVW-based random walk prediction pipeline
# Includes strict connectivity-preserving Em sampling and Ef validity checks

from concurrent.futures import ProcessPoolExecutor
from src.utils.utils import (
    generate_connected_Em_Eo_split_from_H_list,
)
from src.utils.NMC_utils import generate_P_steps_fast_window
from src.utils.edvw_canon import build_maps, canonicalize_edge_list
from src.utils.HMM.condition_likehood_comparison import evaluate_trajectories, evaluate_temporal_emp_trajectories, run_hmm_pipeline
from src.utils.socio_patterns.sp_utils import structural_hmm_impossibility, load_contacts_window, load_contacts, check_edge_multiplicity, extract_sociopatterns_trajectories, run_ck_test, check_hyperedge_persistence_sociopatterns_cohesion, extract_maximal_empirical_trajectories, build_temporal_hypergraph, get_transition_matrix, plot_temporal_edge_distribution, run_methodological_autopsy, build_temporal_hypergraph_truncated, extract_cohort_trajectories_by_index, extract_focal_person_trajectories, run_hmm_test
from src.utils.messaging.m_utils import run_coauthorship_hmm_test, check_hyperedge_persistence_email_cohesion, check_hyperedge_persistence_email, extract_email_cohort_trajectories, load_benson_simplices, test_group_memory_new_emails, run_tags_hmm_test
from src.utils.HMM.empirical_MLE import learn_transition_table, evaluate_with_learned_T, diagnose_hyperedge_routing_rule, run_sociopatterns_hmm_test, learn_T_from_trajectories, evaluate_sociopatterns_trajectories, run_coauthorship_hmm_test_causal
from src.utils.transport_networks.london_tube import load_local_london_tube_data, build_tube_hypergraph, extract_train_trajectories
from src.utils.biology.biology_utils import run_kegg_hmm_test
from src.utils.cables.cables import generate_causal_trajectories_from_cables, convert_traj
#from src.utils.statsbomb.statsbomb_utils import run_full_pipeline, load_match, extracting_passes_trajectories, create_node_maps_from_trajectories, build_empirical_transition_matrices_per_team, extract_strict_trajectories, enforce_global_core_set, run_hyperedge_hmm_cv, run_full_cv_analysis, sanity_check
from src.utils.statsbomb.statsbomb_faster_HMM_SB import plot_dual_compositions, train_and_visualize_hmm, test_episodic_memory, run_meta_analysis_full_pipeline, concatenate_matches, get_team_events_from_json, run_full_pipeline, load_and_concatenate_matches, load_match, extracting_passes_trajectories, create_node_maps_from_trajectories, build_raw_traj, extract_strict_trajectories, enforce_global_core_set, get_team_trajectories
from src.utils.statsbomb.plot_utils import plot_dual_half_with_hmm_flow, export_matrices_for_latex
from src.utils.MSM import generate_trajectories_fast, compute_clique_P
from src.utils.utils import random_walk_P_from_hyperedges
from src.utils.MSM import execute_vamp_ck_test, plot_and_label_ck_test, compute_vamp_timescales_analysis, compute_and_plot_implied_timescales, full_markovian_validation_pipeline
from typing import List, Optional
import numpy as np
from pathlib import Path
import pandas as pd
from collections import Counter
import xgi
import json
from omegaconf import OmegaConf

def run_HMM_MLE(H, edge_role_mapping, cfg, experiment_type, seeds=None):
    """
    Orchestrates the parallel execution of HMM trials.
    Unpacks the configuration here to prevent pickling complex DictConfigs.
    """

    """
    star_edge_list = [
        [0, 1, 2, 3, 4],
        [0, 5, 6, 7, 8],
        [0, 9, 10, 11, 12],
        [0, 13, 14, 15, 16],
        [0, 17, 18, 19, 20],
        [0, 21, 22, 23, 24],
        [0, 25, 26, 27, 28],
        [0, 29, 30, 31, 32],
        [0, 33, 34, 35, 36],
        [0, 37, 38, 39, 40],
        [0, 41, 42, 43, 44]
    ]
    
    

    # Instantiate directly
    H = xgi.Hypergraph(star_edge_list)
    H = [H]
    
    print('DONE')
    """
    raw_params = cfg.experiments[experiment_type]['params']
    params = OmegaConf.to_container(raw_params, resolve=True)
    
    K_states   = params.get('K')
    K_range    = params.get('K_range')
    K_step     = params.get('K_step')
    n_iter_hmm = params.get('n_iter_hmm')
    n_iter_sb  = params.get('n_iter_sb')
    lr_T       = params.get('lr_T')
    lr_S       = params.get('lr_S')
    lam_S      = params.get('lam_S')
    lam_T      = params.get('lam_T')
    walk_len   = params.get('walk_length')
    walk_type  = params.get('walk_type')
    p_stay     = params.get('p_stay')
    N_walks    = params['N_walks']
    val_ratio  = params.get('val_ratio')
    test_ratio = params.get('test_ratio')
    n_folds    = params.get('n_folds')
    hmm_eval_every = params.get('hmm_eval_every')
    hmm_patience = params.get('hmm_patience')
    hmm_val_tol = params.get('hmm_val_tol')
    sb_eval_every = params.get('sb_eval_every')
    sb_patience = params.get('sb_patience')
    sb_val_tol = params.get('sb_val_tol')


    raw_save_path = Path(cfg.experiments[experiment_type]['output_path'])
    if raw_save_path.name.isdigit():
        base_save_path = raw_save_path.parent
    else:
        base_save_path = raw_save_path

    all_results = []
    
    # 3. Expanded loop to handle file saving
    with ProcessPoolExecutor() as executor:
        futures = []
        for seed in seeds:
            # Define the exact path for this specific seed
            seed_save_path = base_save_path / str(seed)
            
            # Ensure the directory exists BEFORE writing the file or submitting the job
            seed_save_path.mkdir(parents=True, exist_ok=True)
            
            # Bundle the parameters into a dictionary
            trial_params = {
                "seed": seed,
                "K_states": K_states,
                "K_range": K_range,
                "K_step": K_step,
                "n_iter_hmm": n_iter_hmm,
                "n_iter_sb": n_iter_sb,
                "lr_T": lr_T,
                "lr_S": lr_S,
                "lam_S": lam_S,
                "lam_T": lam_T,
                "val_ratio": val_ratio,
                "test_ratio": test_ratio,
                "n_folds": n_folds,
                "walk_type": walk_type,
                "p_stay": p_stay,
                "walk_length": walk_len,
                "N_walks": N_walks,
                "hmm_eval_every": hmm_eval_every,
                "hmm_patience": hmm_patience,
                "hmm_val_tol": hmm_val_tol,
                "sb_eval_every": sb_eval_every,
                "sb_patience": sb_patience,
                "sb_val_tol": sb_val_tol,


            }

            # --- SAVE THE FILE ---
            # Save as JSON (Recommended for easy parsing later)
            param_file_path = seed_save_path / "experiment_parameters.json"
            with open(param_file_path, "w") as f:
                json.dump(trial_params, f, indent=4)
            
            # Optional: If you strictly want a raw .txt file instead of .json, use this:
            # text_file_path = seed_save_path / "experiment_parameters.txt"
            # with open(text_file_path, "w") as f:
            #     for key, value in trial_params.items():
            #         f.write(f"{key}: {value}\n")
            # ---------------------

            # Submit the job to the worker
            future = executor.submit(
                single_trial_HMM_MLE__splits, 
                H=H,
                edge_role_mapping=edge_role_mapping, 
                seed=seed, 
                K=K_states,
                K_range=K_range,
                K_step=K_step,
                n_iter_hmm=n_iter_hmm,
                n_iter_sb=n_iter_sb,
                lr_T=lr_T,
                lr_S=lr_S,
                lam_S=lam_S,
                lam_T=lam_T,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                n_folds=n_folds,
                walk_type=walk_type,
                p_stay=p_stay,
                walk_length=walk_len,
                N_walks=N_walks,
                hmm_eval_every=hmm_eval_every,
                hmm_patience=hmm_patience,
                hmm_val_tol=hmm_val_tol,
                sb_eval_every=sb_eval_every,
                sb_patience=sb_patience,
                sb_val_tol=sb_val_tol,
                save_path=str(seed_save_path),
                cfg=cfg,
            )
            futures.append(future)
        
        # Collect results
        for future in futures:
            try:
                result = future.result() 
                all_results.append(result)
            except Exception as e:
                print(f"Process failed with error: {e}")


def run_HMM_MLE_Emp(cfg, experiment_type, seeds=None):
    """
    Orchestrates the parallel execution of HMM trials.
    Unpacks the configuration here to prevent pickling complex DictConfigs.
    """


    raw_params = cfg.experiments[experiment_type]['params']
    params = OmegaConf.to_container(raw_params, resolve=True)
    min_length = params.get('min_length')
    max_length = params.get('max_length')
    K_states   = params.get('K')
    K_range    = params.get('K_range')
    K_step     = params.get('K_step')
    n_iter_hmm = params.get('n_iter_hmm')
    n_iter_sb  = params.get('n_iter_sb')
    lr_T       = params.get('lr_T')
    lr_S       = params.get('lr_S')
    lam_S      = params.get('lam_S')
    lam_T      = params.get('lam_T')
    val_ratio  = params.get('val_ratio')
    test_ratio = params.get('test_ratio')
    n_folds    = params.get('n_folds')
    hmm_eval_every = params.get('hmm_eval_every')
    hmm_patience = params.get('hmm_patience')
    hmm_val_tol = params.get('hmm_val_tol')
    sb_eval_every = params.get('sb_eval_every')
    sb_patience = params.get('sb_patience')
    sb_val_tol = params.get('sb_val_tol')
    target_formation = params.get('target_formation')
    use_roles = params.get('use_roles')
    max_matches = params.get('max_matches')
    target_team_name = params.get('target_team_name')
    events_folder_path = params.get('events_folder_path')



    raw_save_path = Path(cfg.experiments[experiment_type]['output_path'])
    if raw_save_path.name.isdigit():
        base_save_path = raw_save_path.parent
    else:
        base_save_path = raw_save_path

    all_results = []
    
    # 3. Expanded loop to handle file saving
    with ProcessPoolExecutor() as executor:
        futures = []
        for seed in seeds:
            # Define the exact path for this specific seed
            seed_save_path = base_save_path / str(seed)
            
            # Ensure the directory exists BEFORE writing the file or submitting the job
            seed_save_path.mkdir(parents=True, exist_ok=True)
            
            # Bundle the parameters into a dictionary
            trial_params = {
                "seed": seed,
                "K_states": K_states,
                "K_range": K_range,
                "K_step": K_step,
                "n_iter_hmm": n_iter_hmm,
                "n_iter_sb": n_iter_sb,
                "lr_T": lr_T,
                "lr_S": lr_S,
                "lam_S": lam_S,
                "lam_T": lam_T,
                "val_ratio": val_ratio,
                "test_ratio": test_ratio,
                "n_folds": n_folds,
                "hmm_eval_every": hmm_eval_every,
                "hmm_patience": hmm_patience,
                "hmm_val_tol": hmm_val_tol,
                "sb_eval_every": sb_eval_every,
                "sb_patience": sb_patience,
                "sb_val_tol": sb_val_tol,
                "min_length": min_length,
                "max_length": max_length,
                "target_formation": target_formation,
                "use_roles": use_roles,
                "max_matches": max_matches,
                "target_team_name": target_team_name,
                "events_folder_path": events_folder_path,






            }

            # --- SAVE THE FILE ---
            # Save as JSON (Recommended for easy parsing later)
            param_file_path = seed_save_path / "experiment_parameters.json"
            with open(param_file_path, "w") as f:
                json.dump(trial_params, f, indent=4)
            
            # Optional: If you strictly want a raw .txt file instead of .json, use this:
            # text_file_path = seed_save_path / "experiment_parameters.txt"
            # with open(text_file_path, "w") as f:
            #     for key, value in trial_params.items():
            #         f.write(f"{key}: {value}\n")
            # ---------------------

            # Submit the job to the worker
            future = executor.submit(
                run_football_HMM, 
                seed=seed,
                K=K_states,
                K_range=K_range,
                K_step=K_step,
                n_iter_hmm=n_iter_hmm,
                n_iter_sb=n_iter_sb,
                lr_T=lr_T,
                lr_S=lr_S,
                lam_S=lam_S,
                lam_T=lam_T,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                n_folds=n_folds,
                hmm_eval_every=hmm_eval_every,
                hmm_patience=hmm_patience,
                hmm_val_tol=hmm_val_tol,
                sb_eval_every=sb_eval_every,
                sb_patience=sb_patience,
                sb_val_tol=sb_val_tol,
                min_length=min_length,
                max_length=max_length,
                target_formation=target_formation,
                use_roles=use_roles,
                max_matches=max_matches,
                target_team_name=target_team_name,
                events_folder_path=events_folder_path,
                save_path=str(seed_save_path),
            )
            futures.append(future)
        
        # Collect results
        for future in futures:
            try:
                result = future.result() 
                all_results.append(result)
            except Exception as e:
                print(f"Process failed with error: {e}")



def run_Emp_HMM_MLE(
    cfg,
    experiment_type: str, 
    ):


    ### Parameters

    experiment_type = cfg['experiments']['experiment_type']
    dataset_name = cfg['networks']['network_name']
    output_path = cfg['experiments'][experiment_type]['output_path'] #access it before sending to workers to avoid interpolation config problems

    data_path = cfg.networks['input_dir']
    beam_width = cfg['experiments'][experiment_type]['traj']['beam_width']
    start_index = cfg['experiments'][experiment_type]['traj']['start_index']
    min_length = cfg['experiments'][experiment_type]['traj']['min_length']
    max_length = cfg['experiments'][experiment_type]['traj']['max_length']
    seed = cfg['experiments'][experiment_type]['traj']['seed']




    #structural_hmm_impossibility(path_folder=data_path, dataset_name=dataset_name)

    run_coauthorship_hmm_test_causal(path_nverts="/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/coauth-DBLP-full/coauth-DBLP-full-nverts.txt",
                                     path_simplices="/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/coauth-DBLP-full/coauth-DBLP-full-simplices.txt",
                                     path_times="/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/coauth-DBLP-full/coauth-DBLP-full-times.txt")
    # 1-minute aggregation (sweet spot from structural analysis)
    result = run_hmm_pipeline(
        path_folder  = data_path,
        dataset_name = dataset_name,
        delta_t      = 0,
        n_walkers    = 200,
        seed         = 42,
    )
    #run_sociopatterns_hmm_test(path_folder=data_path, dataset_name=dataset_name, delta_t=20)

    """
    traj, start_time, max_t_encountered = extract_focal_person_trajectories(
        data_path, dataset_name, min_length=min_length, start_index=start_index
    )


    temporal_data, node_map, max_edge_size = build_temporal_hypergraph_truncated(
        data_path, dataset_name, max_t_encountered, start_time, delta_t=0
    )
    deltas = run_hmm_test(data_path, dataset_name, delta_t=0, min_contacts=10)
    # TRAIN on 70% of persons
    persons = list(traj.keys())
    train_persons = persons[:int(0.7 * len(persons))]
    test_persons  = persons[int(0.7 * len(persons)):]

    train_trajs = {p: traj[p] for p in train_persons}
    test_trajs  = {p: traj[p] for p in test_persons}

    # Learn T from training trajectories
    T_learned = learn_transition_table(
        train_trajs, temporal_data, node_map,
        k_max=20, n_iter=30
    )

    # Evaluate on held-out persons
    evaluate_with_learned_T(
        test_trajs, temporal_data, node_map, T_learned
    )

    # Unit test: does EDVW recover T[k,k,k] ≈ (k-2)/k ?
    k_vals = np.arange(2, 21)
    learned_stay = [T_learned[k, k, k] for k in k_vals]
    true_stay    = [max(0, (k-2)/k)    for k in k_vals]

    """

    ## STEP I. Extract Trajectories
    traj, start_time, max_t_encountered = extract_cohort_trajectories_by_index(path_folder=data_path, dataset_name=dataset_name, max_length=max_length, start_index=start_index, beam_width=beam_width,seed=seed)

    print("Trajectories extraction completed.")
    print(f"{len(traj)} Trajectories extracted")
    ## STEP II. Build Temporal Hypergraph  
    temporal_quantities, node_map, max_k = build_temporal_hypergraph_truncated(path_folder=data_path, dataset_name=dataset_name, max_t_encountered=max_t_encountered, start_time=start_time)

    ### DIAGNOSTIC ### 

    diagnose_hyperedge_routing_rule(trajectories=traj,temporal_data=temporal_quantities)


    Hs = {t: data['H_t'] for t, data in temporal_quantities.items()}
    print(f"{len(Hs)} Temporal Hypergraphs Built with {len(node_map)} nodes and hyperedges ranging from {2} to {max_k}")

    ## STEP III. Estimate Transition Rules Between Hidden States
    Te = get_transition_matrix(Hs, max_k = max_k, normed=True)
    print('Transition Matrix Computed with shape', np.shape(Te))
    print('Te',Te)

    ## DIAGNOSTIC 

    run_methodological_autopsy(Te=Te, trajectories=traj, temporal_data=temporal_quantities)
    ## STEP IV. MLE Comparison 
    evaluate_temporal_emp_trajectories(trajectories=traj,temporal_data=temporal_quantities,Te=Te, node_map=node_map)
    
    

def single_trial_HMM_MLE__splits(
    H, edge_role_mapping, seed,
    K, K_range, K_step, n_iter_hmm, n_iter_sb, lr_T, lr_S, lam_S, lam_T, 
    val_ratio, test_ratio, n_folds, sb_eval_every, sb_patience,
    sb_val_tol, hmm_eval_every, hmm_patience, hmm_val_tol,
    walk_type, p_stay, walk_length, N_walks, save_path, cfg,
):
    """
    Worker function executed in parallel for each seed.
    Receives only explicit, primitive parameters.
    """
    import os
    import xgi
    from pathlib import Path
    
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    for split_idx, H_split in enumerate(H):
        if split_idx == 0:
            print(f"\n=== Processing Split {split_idx} | Seed {seed} ===")

            Eo = H_split.edges.members()
            print("Eo",Eo)
            ##### Sanity checks ##### 
            Heo = xgi.Hypergraph()
            Heo.add_edges_from(Eo)
            N = len(Heo.nodes)
            
            components = list(xgi.connected_components(Heo))
            if len(components) > 1:
                raise ValueError(f"Hypergraph Eo is not connected. Components: {len(components)}")

            all_edges = [list(Heo.edges.members(e)) for e in Heo.edges]
            duplicates = [item for item, count in Counter(map(frozenset, all_edges)).items() if count > 1]
            if duplicates:
                raise ValueError(f"Eo contains duplicate hyperedges: {duplicates}.")
            if any(len(e) == 0 for e in all_edges):
                raise ValueError("Eo contains empty hyperedges.")
            if any(len(e) == 1 for e in all_edges):
                raise ValueError("Eo contains singleton hyperedges.")
            
            ### Build the edge map and node map #### 
            Eo = canonicalize_edge_list(Eo)    
            edge_map, node_map = build_maps(Eo)

            print("Generating Random Walk Matrices R and W...")
            # Assuming cfg was only used to pass ratio_split or similar inside this function previously.
            # If random_walk_P_from_hyperedges requires a cfg, you must refactor it to accept primitives too.
            _ , R, W  = random_walk_P_from_hyperedges(Eo, edge_role_mapping, node_map, edge_map, cfg)

            np.save("/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/synthetic_heterogeneous_watts_strogatz_hypergraph_config39_test_HMM_K_sweep_heterogeneous/NMC/66/R.npy",R)
            ## GENERATE NON MARKOVIAN TRAJECTORIES 
            # Note: Passed walk_length here explicitly
            raw_traj = generate_trajectories_fast(W=W, R=R, N_walks=N_walks, K=walk_length, node_map=node_map, walk_type=walk_type, p_stay=p_stay, cfg=cfg, seed=seed)    

            print('Generated Propagators')
            # Same here: ensure generate_P_steps_fast_window accepts the primitives
            P = generate_P_steps_fast_window(W=W, R=R, K=walk_length, node_map=node_map, walk_type=walk_type, raw_traj=raw_traj, cfg=cfg)


            print('Markovian Clique Transition Matrix Generated')

            print('Performing CK-Test')
            print('raw_traj',raw_traj)
            full_markovian_validation_pipeline(raw_traj=raw_traj,N=N,K_max=walk_length, max_n=30,save_path=save_path,chosen_tau=[1,2,3])
            print("Observed Trajectories computed")
            
            """
            # 1. Execute Visualization using the explicitly passed parameters
            train_and_visualize_hmm(
                R=R, 
                trajectories=raw_traj,
                node_map=node_map, 
                val_ratio=val_ratio,
                n_folds=n_folds,  
                n_iter_hmm=n_iter_hmm,
                n_iter_sb=n_iter_sb, 
                lr_T=lr_T,
                lr_S=lr_S,
                lam_S=lam_S, 
                lam_T=lam_T,
                K=np.arange(K_range[0],K_range[1],K_step), 
                seed=seed, 
                save_path=str(save_path),
                sb_eval_every=sb_eval_every,
                sb_patience=sb_patience,
                sb_val_tol=sb_val_tol,
                hmm_eval_every=hmm_eval_every,
                hmm_patience=hmm_patience,
                hmm_val_tol=hmm_val_tol,

            )
            """
            
            # 2. Execute Pipeline using the explicitly passed parameters
            run_full_pipeline(
                R=R, 
                trajectories=raw_traj,
                node_map=node_map, 
                val_ratio=val_ratio,
                n_folds=n_folds,  
                n_iter_hmm=n_iter_hmm,
                n_iter_sb=n_iter_sb, 
                lr_T=lr_T,
                lr_S=lr_S,
                lam_S=lam_S, 
                lam_T=lam_T,
                K=K, 
                seed=seed, 
                save_path=str(save_path),
                sb_eval_every=sb_eval_every,
                sb_patience=sb_patience,
                sb_val_tol=sb_val_tol,
                hmm_eval_every=hmm_eval_every,
                hmm_patience=hmm_patience,
                hmm_val_tol=hmm_val_tol,
                n_vertices=len(node_map), 
                K_range=np.arange(K_range[0],K_range[1]), 
                test_ratio=test_ratio, 


            )
            
    return {"seed": seed, "status": "completed"}





##### EMPIRICAL Pipeline with Temporal OD-HMM #####



def single_trial_Emp_HMM_MLE__splits(split_list, edge_role_mapping, cfg, trial,output_path, walk_type, experiment_type, K, N, N_walks, lagtime, max_n, ratio_traj,  save_path):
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
            N = len(Heo.nodes)
            ## Check connectivity of Eo
            components = list(xgi.connected_components(Heo))
            if len(components) > 1:
                raise ValueError(
                    f"Hypergraph Eo is not connected. Number of components: {len(components)}"
                )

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

            



            ## GENERATE NON MARKOVIAN TRAJECTORIES 
            raw_traj = generate_trajectories_fast(W=W, R=R, N_walks=N_walks, K=K, node_map=node_map, cfg=cfg, walk_type=walk_type)    
            print("Observed Trajectories computed")



            print(max(node_map.values()))

            P_clique = compute_clique_P(R=R, W=W)
            P_hyper = compute_NMC_operators(raw_traj=raw_traj,N=N, K_max=K)
            evaluate_trajectories(trajectories = raw_traj, R=R, W=W, P_clique=P_clique, save_path=save_path)
        # Return the concatenated spectral results for this trial
    return pd.concat(trial_spectral_data, ignore_index=True)











def run_Emp_Messaging_HMM_MLE(
    cfg,
    experiment_type: str, 
    ):


    ### Parameters

    experiment_type = cfg['experiments']['experiment_type']
    dataset_name = cfg['networks']['network_name']
    output_path = cfg['experiments'][experiment_type]['output_path'] #access it before sending to workers to avoid interpolation config problems

    data_path = cfg.networks['input_dir']
    beam_width = cfg['experiments'][experiment_type]['traj']['beam_width']
    start_index = cfg['experiments'][experiment_type]['traj']['start_index']
    min_length = cfg['experiments'][experiment_type]['traj']['min_length']
    max_length = cfg['experiments'][experiment_type]['traj']['max_length']
    seed = cfg['experiments'][experiment_type]['traj']['seed']



    ### TEST MESSAGING DATASET 

    # 1. Load the data
    """
    events = load_benson_simplices(
        '/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/email-eu/email-Eu-full-nverts.txt', 
        '/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/email-eu/email-Eu-full-simplices.txt', 
        '/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/email-eu/email-Eu-full-times.txt'
    )

    real, null = test_group_memory_new_emails(
        path_nverts    = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/email-eu/email-Eu-full-nverts.txt",
        path_simplices = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/email-eu/email-Eu-full-simplices.txt",
        path_times     = "/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/email-eu/email-Eu-full-times.txt",
        time_window    = 86400,   # try 3600 (1hr), 86400 (1day), 604800 (1week)
    )
    """
    check_hyperedge_persistence_email_cohesion()
    check_hyperedge_persistence_email()
    ## STEP I. Extract Trajectories

    # 2. Extract the trajectories
    traj, start_time, max_t_encountered = extract_email_cohort_trajectories(
        events=events,
        max_length=max_length,
        start_index=start_index,  # Jump to the 1000th active timestamp in the dataset
        beam_width=beam_width,
    )
    print("Trajectories extraction completed.")
    print(f"{len(traj)} Trajectories extracted")
    ## STEP II. Build Temporal Hypergraph  
    temporal_quantities, node_map, max_k = build_temporal_hypergraph_truncated(path_folder=data_path, dataset_name=dataset_name, max_t_encountered=max_t_encountered, start_time=start_time)


    Hs = {t: data['H_t'] for t, data in temporal_quantities.items()}
    print(f"{len(Hs)} Temporal Hypergraphs Built with {len(node_map)} nodes and hyperedges ranging from {2} to {max_k}")

    ## STEP III. Estimate Transition Rules Between Hidden States
    Te = get_transition_matrix(Hs, max_k = max_k, normed=True)
    print('Transition Matrix Computed with shape', np.shape(Te))
    print('Te',Te)

    ## DIAGNOSTIC 

    #run_methodological_autopsy(Te=Te, trajectories=traj, temporal_data=temporal_quantities)
    ## STEP IV. MLE Comparison 
    evaluate_temporal_emp_trajectories(trajectories=traj,temporal_data=temporal_quantities,Te=Te, node_map=node_map)



def HMM_KEGG(    cfg,
    experiment_type: str, 
    ):

    run_kegg_hmm_test()











def run_HOI_diagnostic(
    cfg,
    experiment_type: str, 
    ):

    """The goal of this function is to perform the full pipeline on detecting the higher order interactions from observed realization of a process
    """

    


def run_football_HMM(
    seed: int,
    K: int,
    K_range: list,         # Or int/tuple depending on your specific implementation
    K_step: int,
    n_iter_hmm: int,
    n_iter_sb: int,
    lr_T: float,
    lr_S: float,
    lam_S: float,
    lam_T: float,
    val_ratio: float,
    test_ratio: float,
    n_folds: int,
    hmm_eval_every: int,
    hmm_patience: int,
    hmm_val_tol: float,
    sb_eval_every: int,
    sb_patience: int,
    sb_val_tol: float,
    min_length: int,
    max_length: int,
    target_team_name: None,
    events_folder_path: str,
    use_roles: bool,
    target_formation: int,
    max_matches: int,
    save_path: str,
    ):


    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    passes_trajectories, node_map, rev_map = get_team_trajectories(
        target_team_name=target_team_name,
        events_folder_path=events_folder_path,
        use_roles=use_roles,
        target_formation=target_formation,
        max_matches=max_matches,
        min_length=min_length,
        max_length=max_length
    )
    N = len(node_map)
    print(f"Total unique players found: {len(node_map)}")
    # Extract unique formations and convert to a standard Python list
    unique_formations = passes_trajectories['formation'].unique().tolist()

    print("Unique formations scraped:", unique_formations)
    for i, trajectory in enumerate(passes_trajectories['player_trajectory'].head(5)):
        print(f"Trajectory {i+1}:")
        print(trajectory)
        print("-" * 40)

    # 1. Generate the raw count tensors (propagators) up to lag K=5
    raw_traj, K_max  = build_raw_traj(
        trajectory_df=passes_trajectories,
        node_map=node_map,
        target_team=target_team_name
    )
    
    
    print('K_max',K_max)
    full_markovian_validation_pipeline(raw_traj=raw_traj,N=N,K_max=K_max, max_n=15,save_path=save_path,chosen_tau=[1])
    print("Observed Trajectories computed")
    
    
    print("saving node map dictionnary")

    with open(str(save_path) + "node_map.json", "w") as file:
        # Use json.dump() to write the dictionary to the file
        json.dump(node_map, file, indent=4)
    
    K = np.sort(np.append(np.arange(K_range[0],K_range[1],K_step),4))
    #K = np.sort(np.arange(K_range[0],K_range[1],K_step))
    # 1. Execute Visualization using the explicitly passed parameters
    train_and_visualize_hmm(
        R=None, 
        trajectories=raw_traj,
        node_map=node_map, 
        val_ratio=val_ratio,
        n_folds=n_folds,  
        n_iter_hmm=n_iter_hmm,
        n_iter_sb=n_iter_sb, 
        lr_T=lr_T,
        lr_S=lr_S,
        lam_S=lam_S, 
        lam_T=lam_T,
        #K=np.arange(K_range[0],K_range[1],K_step),
        #K=K,
        K=[4],
        seed=seed, 
        save_path=str(save_path),
        sb_eval_every=sb_eval_every,
        sb_patience=sb_patience,
        sb_val_tol=sb_val_tol,
        hmm_eval_every=hmm_eval_every,
        hmm_patience=hmm_patience,
        hmm_val_tol=hmm_val_tol,

    )
    
    

def run_cables_HMM(
    cfg,
    experiment_type: str, 
    ):


    all_trajectories, active_paths, node_map = generate_causal_trajectories_from_cables(
        cfg.networks.input_dir, cfg.networks.dataset_name, cfg, max_traj=50000, min_length=10
    )
    print('all traj',all_trajectories)
    n_vertices = len(node_map)
    print(f"Total unique embassies/consulates found: {len(node_map)}")
    for i, trajectory in enumerate(all_trajectories[:5]):
        print(f"Trajectory {i+1}:")
        print(trajectory)
        print("-" * 40)

    all_traj = convert_traj(all_trajectories, node_map)

    print('all traj', all_traj[:5])
    #run_synthetic_positive_control()
    #test_episodic_memory(trajectories=trajs,n_vertices=n_vertices, n_iter_hmm=5000,n_iter_sb=2000, lr_T=1e-2,lr_S=None,lam_S=1e-3, lam_T=1e-2, K=5,save_path="/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/HMM/Emp/matches")
    train_and_visualize_hmm(trajectories=all_traj,node_map=node_map, n_iter_hmm=6000,n_iter_sb=6000, lr_T=5e-3,lr_S=None,lam_S=0, lam_T=0, K=6,seed=72)
    run_full_pipeline(trajectories=all_traj,n_vertices=n_vertices, test_ratio=0.20, n_iter_hmm=6000,n_iter_sb=6000,n_folds=10, lr_T=5e-3,lr_S=5e-3,lam_S=1e-1, lam_T=1e-1, K_range=np.arange(1,24),seed=72)
