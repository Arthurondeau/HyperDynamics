# Full implementation of the corrected and complete EDVW-based random walk prediction pipeline
# Includes strict connectivity-preserving Em sampling and Ef validity checks

from concurrent.futures import ProcessPoolExecutor
from src.utils.utils import (
    generate_connected_Em_Eo_split_from_H_list,
)
from src.utils.edvw_canon import build_maps, canonicalize_edge_list
from src.utils.HMM.condition_likehood_comparison import evaluate_trajectories, evaluate_temporal_emp_trajectories, run_hmm_pipeline
from src.utils.socio_patterns.sp_utils import structural_hmm_impossibility, load_contacts_window, load_contacts, check_edge_multiplicity, extract_sociopatterns_trajectories, run_ck_test, check_hyperedge_persistence_sociopatterns_cohesion, extract_maximal_empirical_trajectories, build_temporal_hypergraph, get_transition_matrix, plot_temporal_edge_distribution, run_methodological_autopsy, build_temporal_hypergraph_truncated, extract_cohort_trajectories_by_index, extract_focal_person_trajectories, run_hmm_test
from src.utils.messaging.m_utils import run_coauthorship_hmm_test, check_hyperedge_persistence_email_cohesion, check_hyperedge_persistence_email, extract_email_cohort_trajectories, load_benson_simplices, test_group_memory_new_emails, run_tags_hmm_test
from src.utils.HMM.empirical_MLE import learn_transition_table, evaluate_with_learned_T, diagnose_hyperedge_routing_rule, run_sociopatterns_hmm_test, learn_T_from_trajectories, evaluate_sociopatterns_trajectories, run_coauthorship_hmm_test_causal
from src.utils.transport_networks.london_tube import load_local_london_tube_data, build_tube_hypergraph, extract_train_trajectories
from src.utils.biology.biology_utils import run_kegg_hmm_test
#from src.utils.statsbomb.statsbomb_utils import run_full_pipeline, load_match, extracting_passes_trajectories, create_node_maps_from_trajectories, build_empirical_transition_matrices_per_team, extract_strict_trajectories, enforce_global_core_set, run_hyperedge_hmm_cv, run_full_cv_analysis, sanity_check
from src.utils.statsbomb.statsbomb_faster import run_full_pipeline,run_synthetic_positive_control, load_match, extracting_passes_trajectories, create_node_maps_from_trajectories, build_empirical_transition_matrices_per_team, extract_strict_trajectories, enforce_global_core_set
from src.utils.MSM import generate_trajectories_fast, compute_clique_P
from src.utils.utils import random_walk_P_from_hyperedges
from src.utils.MSM import execute_vamp_ck_test, plot_and_label_ck_test, compute_vamp_timescales_analysis, compute_and_plot_implied_timescales
from typing import List, Optional
import numpy as np
from pathlib import Path
import pandas as pd


def run_HMM_MLE(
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
    print('DONE')

    experiment_type = cfg['experiments']['experiment_type']
    output_path = cfg['experiments'][experiment_type]['output_path'] #access it before sending to workers to avoid interpolation config problems



    ### PARAMETERS

    K = cfg.experiments[experiment_type]['params']['walk_length']
    #N = cfg['networks'][dataset]['n']
    N = len(H[0].nodes)
    N_walks = cfg.experiments[experiment_type]['params']['N_walks']
    lagtime = cfg.experiments[experiment_type]['params']['lagtime']
    max_n = cfg.experiments[experiment_type]['params']['max_n']
    ratio_traj = cfg.experiments[experiment_type]['params']['ratio_traj']
    save_path = cfg.experiments[experiment_type]['output_path']



    all_results = []
    with ProcessPoolExecutor() as executor:
        futures = [
            executor.submit(
                single_trial_HMM_MLE__splits, split,
                edge_role_mapping, cfg,
                trial=trial,
                output_path=output_path,
                walk_type=walk_type,
                experiment_type = experiment_type,
                K = K,
                N = N,
                N_walks = N_walks,
                lagtime = lagtime,
                max_n=max_n,
                ratio_traj=ratio_traj,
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
    
    


def single_trial_HMM_MLE__splits(split_list, edge_role_mapping, cfg, trial,output_path, walk_type, experiment_type, K, N, N_walks, lagtime, max_n, ratio_traj,  save_path):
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
        if split_idx == 10:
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

            P_clique = compute_clique_P(R=R, W=W)




            ## GENERATE NON MARKOVIAN TRAJECTORIES 
            raw_traj = generate_trajectories_fast(W=W, R=R, N_walks=N_walks, K=K, node_map=node_map, cfg=cfg, walk_type=walk_type)    
            print("Observed Trajectories computed")
            run_full_pipeline(trajectories=raw_traj,n_vertices=len(node_map),null_mode='both',n_folds=2, K_range=np.arange(25,26),n_iter=400,save_path="/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/statsbomb/watts_strogatz/")


            """
            print(max(node_map.values()))

            P_clique = compute_clique_P(R=R, W=W)
            P_hyper = compute_NMC_operators(raw_traj=raw_traj,N=N, K_max=K)
            evaluate_trajectories(trajectories = raw_traj, R=R, W=W, P_clique=P_clique, save_path=save_path)
            """
        # Return the concatenated spectral results for this trial
    return pd.concat(trial_spectral_data, ignore_index=True)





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
    cfg,
    experiment_type: str, 
    ):

    event_df = load_match(data_path="/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/datasets/statsbomb/15946.json")


    passes_trajectories = extract_strict_trajectories(event_df) ## OK 

    node_map, reverse_node_map = create_node_maps_from_trajectories(passes_trajectories) ## OK

    print(f"Total unique players found: {len(node_map)}")


    # 1. Generate the raw count tensors (propagators) up to lag K=5
    propagators, team_masks, team_raw_traj = build_empirical_transition_matrices_per_team(passes_trajectories, node_map, K=15) ## OK 


    # 2. ENFORCE THE GLOBAL CORE SET (The crucial new step)
    core_propagators, core_player_ids = enforce_global_core_set(propagators['Barcelona']) ## OK

    # 3. Now pass the restricted, mathematically stable tensor to your VAMP analysis
    # Note: The C_tensor is now MxM instead of NxN, guaranteeing no singular covariances.
    compute_and_plot_implied_timescales( ## OK 
        C_tensor=core_propagators,
        save_path="/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/statsbomb/CK-test",
        split=0
    )


    #### HMM PIPELINE
    """
    results = sanity_check(
        n_vertices=14,        # same as Barcelona
        K_fit=3,              # your best K
        n_trajectories=300,
        n_iter=500,
    )
    

    result = run_hyperedge_hmm_cv(
        passes_trajectories,
        node_map['Barcelona'],
        K_range=[2, 3, 4, 5, 6, 7],
        n_folds=7,
        n_iter=500,
        lr_H=0.05,

    )

    run_full_cv_analysis(
        result,
        reverse_node_map=reverse_node_map['Barcelona'],
        save_path="/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/statsbomb/"
    )

    """
    #run_synthetic_positive_control()

    run_full_pipeline(trajectories=team_raw_traj['Barcelona'],n_vertices=len(node_map['Barcelona']),null_mode='both',K_range=np.arange(1,10),n_folds=10, n_iter=500,save_path="/home/rondeaua/PhD_AR/STAGE_1/HyperDynamics/experiments/statsbomb/", lam=0.01, verbose=True)
